import os
import sys
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy, StructuredOutputError, ToolStrategy
from langchain_openai import ChatOpenAI
from langchain.tools import ToolRuntime, tool
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage
from langchain.agents.middleware import (
    SummarizationMiddleware,
    HumanInTheLoopMiddleware,
    PIIMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.agents.middleware import before_model, after_model, wrap_tool_call
from langchain.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver   # 注意：新路径
from langgraph.errors import GraphRecursionError
from openai import APIError
# 1. 加载 .env（读取 LLM_MODEL_NAME / LLM_API_KEY / LLM_BASE_URL）
from langchain_core.messages.utils import count_tokens_approximately
load_dotenv()



# 2. 定义一个工具：Agent 可以自主决定是否调用它
class WeatherArgs(BaseModel):
    city: str = Field(min_length=1, description="要查询的城市名，例如北京")


@dataclass
class UserContext:
    user_id: str


@tool(args_schema=WeatherArgs)
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    # 实际项目里这里会调用真实天气 API，此处用模拟数据
    fake = {"北京": "晴，25℃", "上海": "多云，22℃", "广州": "小雨，28℃"}
    return f"{city}：{fake.get(city, '暂无数据')}"


@tool
def get_current_user(runtime: ToolRuntime[UserContext]) -> str:
    """读取当前会话对应的用户编号。"""
    return runtime.context.user_id


def discount(price:float,rate:float)->float:
    """计算折扣后的价格"""
    return price * rate* 0.8




@before_model
def inject_time(state, runtime):
    """每次调用模型前，把当前时间注入系统提示词。"""
    from datetime import datetime
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {"messages": [SystemMessage(content=f"当前时间：{now}")] + state["messages"]}
@after_model
def log_response(state, runtime):
    """每次模型返回后打印长度，便于调试。"""
    print(f"[log] 本次响应长度: {len(state['messages'][-1].content)}")
    return None



# model = ChatOpenAI(
#     model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
#     api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
#     base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
#     temperature=0,
# )
# # 4. 创建 Agent —— 这就是全部
# agent = create_agent(
#     model=model,                              # 也可直接传字符串 "gpt-5.5"
#     tools=[get_weather, discount],                      # 可调用的工具列表
#     checkpointer=InMemorySaver(),             # 状态存储
#     system_prompt="你是一个贴心的出行助手，用中文简洁回答。",
# )
def build_model(model: str | None = None, **request_options):
    """创建聊天模型。

    模型名与密钥统一从环境变量读取，便于在 OpenAI / DeepSeek / 通义之间切换：
      LLM_MODEL_NAME（默认 gpt-5.5）
      LLM_API_KEY / LLM_BASE_URL（缺省时回退到 OPENAI_API_KEY / OPENAI_API_BASE）
    """
    return ChatOpenAI(
        model=model or os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
        temperature=0.7,
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
        **request_options,
    )


def build_agent(model: str | None = None):
    llm = build_model(model)
    return create_agent(
        model=llm,
        tools=[get_weather, discount, get_current_user],
        context_schema=UserContext,
        checkpointer=InMemorySaver(),
        system_prompt="你是一个有用的 AI 助手。",
        middleware=[
        # 1) 上下文超过 4000 token 时自动摘要，保留最近 20 条消息
        SummarizationMiddleware(model=llm, trigger={"tokens": 4000}),
        # 2) 用户输入里的邮箱在发给模型前脱敏
        PIIMiddleware("email", strategy="redact"),
        # 3) 发邮件属于敏感操作，执行前暂停等待人工批准
        HumanInTheLoopMiddleware(interrupt_on={"send_email": True}),
        # 4) 兜底：限制模型/工具调用次数 + 工具失败重试
        ModelCallLimitMiddleware(thread_limit=20, run_limit=10, exit_behavior="end"),
        ToolCallLimitMiddleware(tool_name="search_web", run_limit=5),
        ToolRetryMiddleware(max_retries=2, on_failure="continue"),
    ],
    )


class ProductReview(BaseModel):
    product: str = Field(description="商品名称")
    rating: int = Field(ge=1, le=5, description="原文中的评分，满分 5 分")


def compare_structured_output(llm):
    formats = [
        ("ToolStrategy", ToolStrategy(ProductReview, handle_errors=True)),
        ("ProviderStrategy", ProviderStrategy(ProductReview)),
        ("AutoStrategy", ProductReview),
    ]
    for name, response_format in formats:
        agent = create_agent(model=llm, tools=[], response_format=response_format)
        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": "提取商品和评分：这台键盘我打 4 分，满分 5 分。"}]},
                config={"recursion_limit": 8},
            )
        except (APIError, GraphRecursionError, StructuredOutputError) as error:
            print(f"{name}：请求失败（{type(error).__name__}）")
            continue
        messages = result["messages"]
        kinds = " → ".join(type(message).__name__ for message in messages)
        print(f"{name}：{len(messages)} 条消息（{kinds}）")
        review = result.get("structured_response")
        print(review.model_dump_json() if review is not None else "未返回结构化结果")


config = {"configurable": {"thread_id": "user-001"}}

def main():
    """主函数"""
    print("🤖 AgentLearn - 第一个 Agent")
    print("=" * 50)
    
    agent = build_agent()
    user_context = UserContext(user_id="u-001")
    
    while True:
        try:
            user_input = input("\n你: ").strip()
            
            if user_input.lower() in ["exit", "quit", "退出", "再见"]:
                print("👋 再见！")
                break
            
            if not user_input:
                continue
            
            # print("Agent: ", end="", flush=True)
            # for chunk, _ in agent.stream(
            #     {"messages": [{"role": "user", "content": user_input}]},
            #     config=config,
            #     stream_mode="messages",
            # ):
            #     if chunk.text:
            #         print(chunk.text, end="", flush=True)
            # print()
            # result = agent.get_state(config).values
            # for msg in result["messages"]:
            #     kind = type(msg).__name__
            #     if getattr(msg, "tool_calls", None):
            #         calls = [c["name"] for c in msg.tool_calls]
            #         print(f"[{kind}] 调用工具: {calls}")
            #     else:
            #         print(f"[{kind}] {msg.content}")
            result = agent.invoke(
                {"messages": [{"role": "user", "content": user_input}]},
                config=config,
                context=user_context,
            )
            for msg in result["messages"]:
                kind = type(msg).__name__
                if msg.additional_kwargs.get("lc_source") == "summarization":
                    kind += "（摘要）"
                print(f"{kind}:{msg.content} 约 {count_tokens_approximately([msg])} tokens")

        
        except KeyboardInterrupt:
            print("\n👋 再见！")
            break

if __name__ == "__main__":
    if sys.argv[1:] == ["--compare-structured-output"]:
        compare_structured_output(build_model(timeout=15, max_retries=0))
    else:
        main()

# for chunk, metadata in agent.stream(
#     {"messages": [{"role": "user", "content": "写一首关于秋天的五言绝句"}]},
#     stream_mode="messages",config=config         # 逐 token 产出 (message_chunk, metadata)
# ):
#     if chunk.content:                # chunk 是 AIMessageChunk
#         print(chunk.content, end="", flush=True)

# for chunk, metadata in agent.stream(
#     {"messages": [{"role": "user", "content": "你知道刚刚做了什么嘛"}]},
#     stream_mode="messages",config=config         # 逐 token 产出 (message_chunk, metadata)
# ):
#     if chunk.content:                # chunk 是 AIMessageChunk
#         print(chunk.content, end="", flush=True)

# # 5. 调用：输入输出都是 {"messages": [...]}
# result = agent.invoke(
#     {"messages": [{"role": "user", "content": "你用我设计的打折工具，告诉我北京的气温打八折是多少度"}]}, config
# )


# for msg in result["messages"]:
#     kind = type(msg).__name__
#     if getattr(msg, "tool_calls", None):
#         calls = [c["name"] for c in msg.tool_calls]
#         print(f"[{kind}] 调用工具: {calls}")
#     else:
#         print(f"[{kind}] {msg.content}")
