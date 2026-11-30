import os

from dotenv import load_dotenv

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver   # 注意：新路径
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(
    model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
    api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
    temperature=0,
)

agent = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个友好的助手。",
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "user-001"}}

agent.invoke({"messages": [{"role": "user", "content": "我叫小明"}]}, config)
agent.invoke({"messages": [{"role": "user", "content": "我叫小明"}]}, config)

result = agent.invoke({"messages": [{"role": "user", "content": "我叫什么？"}]}, config)
print(result["messages"][-1].content)   # → 你叫小明
for msg in result["messages"]:
    kind = type(msg).__name__
    if getattr(msg, "tool_calls", None):
        calls = [c["name"] for c in msg.tool_calls]
        print(f"[{kind}] 调用工具: {calls}")
    else:
        print(f"[{kind}] {msg.content}")
