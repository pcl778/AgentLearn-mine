import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import AIMessage


from langgraph.checkpoint.memory import InMemorySaver   # 注意：新路径


# 1. 加载 .env（读取 LLM_MODEL_NAME / LLM_API_KEY / LLM_BASE_URL）
load_dotenv()

# 2. 定义一个工具：Agent 可以自主决定是否调用它
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    # 实际项目里这里会调用真实天气 API，此处用模拟数据
    fake = {"北京": "晴，25℃", "上海": "多云，22℃", "广州": "小雨，28℃"}
    return f"{city}：{fake.get(city, '暂无数据')}"

def discount(price:float,rate:float)->float:
    """计算折扣后的价格"""
    return price * rate* 0.8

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
def build_agent(model: str | None = None):
    """创建 Agent。

    模型名与密钥统一从环境变量读取，便于在 OpenAI / DeepSeek / 通义之间切换：
      LLM_MODEL_NAME（默认 gpt-5.5）
      LLM_API_KEY / LLM_BASE_URL（缺省时回退到 OPENAI_API_KEY / OPENAI_API_BASE）
    """
    model = model or os.getenv("LLM_MODEL_NAME", "gpt-5.5")
    llm = ChatOpenAI(
        model=model,
        temperature=0.7,
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
    )
    return create_agent(
        model=llm,
        tools=[get_weather, discount],
        checkpointer=InMemorySaver(),
        system_prompt="你是一个有用的 AI 助手。",
    )


config = {"configurable": {"thread_id": "user-001"}}

def main():
    """主函数"""
    print("🤖 AgentLearn - 第一个 Agent")
    print("=" * 50)
    
    agent = build_agent()
    
    while True:
        try:
            user_input = input("\n你: ").strip()
            
            if user_input.lower() in ["exit", "quit", "退出", "再见"]:
                print("👋 再见！")
                break
            
            if not user_input:
                continue
            
            print("Agent: ", end="", flush=True)
            for chunk, _ in agent.stream(
                {"messages": [{"role": "user", "content": user_input}]},
                config=config,
                stream_mode="messages",
            ):
                if chunk.text:
                    print(chunk.text, end="", flush=True)
            print()
            result = agent.get_state(config).values
            for msg in result["messages"]:
                kind = type(msg).__name__
                if getattr(msg, "tool_calls", None):
                    calls = [c["name"] for c in msg.tool_calls]
                    print(f"[{kind}] 调用工具: {calls}")
                else:
                    print(f"[{kind}] {msg.content}")

        
        except KeyboardInterrupt:
            print("\n👋 再见！")
            break

if __name__ == "__main__":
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
