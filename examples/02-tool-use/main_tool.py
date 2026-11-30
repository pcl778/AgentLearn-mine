"""
工具调用示例 - Tool Use

使用 LangChain 1.x 最新 Tool Calling API
"""

import ast
import operator
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, hook_config
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

# 加载环境变量
load_dotenv()


# 定义工具
@tool
def search_web(query: str) -> str:
    """模拟搜索互联网信息，仅用于演示。"""
    return f"搜索结果（模拟）：关于 '{query}' 的相关信息..."


_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def evaluate_arithmetic(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        return _ARITHMETIC[type(node.op)](
            evaluate_arithmetic(node.left), evaluate_arithmetic(node.right)
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = evaluate_arithmetic(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    raise ValueError("只支持数字、括号和四则运算")


@tool
def calculate(expression: str) -> str:
    """计算包含数字、括号以及 +、-、*、/ 的算式。"""
    if len(expression) > 200:
        return "计算错误: 算式太长"
    try:
        result = evaluate_arithmetic(ast.parse(expression.strip(), mode="eval").body)
        return f"计算结果: {result}"
    except (SyntaxError, ValueError, ArithmeticError) as e:
        return f"计算错误: {e}"


class StepGuardMiddleware(ModelCallLimitMiddleware):
    """限制单次任务调用模型的次数。"""

    def __init__(self, max_steps: int = 3):
        super().__init__(run_limit=max_steps, exit_behavior="end")

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        update = super().before_model(state, runtime)
        if update is not None:
            update["messages"] = [
                AIMessage(content=f"已达到 {self.run_limit} 步上限，任务中止。", name=self.name)
            ]
        return update


def create_agent_with_tools(model=None, *, max_steps: int = 3):
    """创建带工具的 Agent"""
    if model is None:
        model = ChatOpenAI(
            model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
            temperature=0,
            api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
        )
    return create_agent(
        model=model,
        tools=[search_web, calculate],
        middleware=[StepGuardMiddleware(max_steps)],
        system_prompt="你可以使用工具回答问题。搜索工具只返回模拟结果，请如实说明。",
    )


def run_agent(agent, user_message: str):
    """运行 Agent"""
    return agent.invoke({"messages": [HumanMessage(content=user_message)]})


def print_messages(messages):
    step = 0
    for msg in messages:
        kind = type(msg).__name__
        if isinstance(msg, AIMessage) and msg.name == StepGuardMiddleware.__name__:
            print(f"[Stop] {msg.content}")
        elif isinstance(msg, AIMessage):
            step += 1
            if msg.tool_calls:
                names = ", ".join(call["name"] for call in msg.tool_calls)
                thought = msg.text or f"请求使用 {names} 获取结果。"
                print(f"[第 {step} 轮] [{kind}] [Thought（可见摘要）] {thought}")
                for call in msg.tool_calls:
                    print(f"  [Action] {call['name']} 参数={call['args']}")
            else:
                print(f"[第 {step} 轮] [{kind}] [Final] {msg.content}")
        elif isinstance(msg, ToolMessage):
            print(f"  [{kind}] [Observation] {msg.name}: {msg.content}")
        else:
            print(f"[{kind}] {msg.content}")


def main():
    """主函数"""
    print("🤖 AgentLearn - 工具调用示例")
    print("=" * 50)
    
    agent = create_agent_with_tools()
    test_messages = [
        "请调用计算工具算出 1234 * 5678。",
        "请调用搜索工具查找人工智能的发展历史。",
    ]

    for question in test_messages:
        print()
        result = run_agent(agent, question)
        print_messages(result["messages"])


def verify_step_guard():
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    class DemoModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    question = "先算 2+3，再把结果乘以 4，最后减去 6。每次只调用一次计算工具，执行完后给出答案。"
    responses = [
        AIMessage(
            content="",
            tool_calls=[{"name": "calculate", "args": {"expression": expression}, "id": f"calc-{i}"}],
        )
        for i, expression in enumerate(("2+3", "5*4", "20-6"), start=1)
    ]
    final = AIMessage(content="最终结果是 14。")
    responses.append(final)

    control = run_agent(create_agent_with_tools(DemoModel(responses=responses), max_steps=4), question)
    assert control["messages"][-1].content == final.content

    model = DemoModel(responses=responses)
    limited = run_agent(create_agent_with_tools(model), question)
    assert model.i == 3
    assert [msg.content for msg in limited["messages"] if isinstance(msg, ToolMessage)] == [
        "计算结果: 5", "计算结果: 20", "计算结果: 14",
    ]
    assert limited["messages"][-1].name == StepGuardMiddleware.__name__
    print_messages(limited["messages"])
    print("验证通过：允许 4 步时能生成最终回答，限制 3 步时，第 4 次模型调用被拦截。")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-step-guard"]:
        verify_step_guard()
    else:
        main()
