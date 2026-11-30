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
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore


# 加载环境变量
load_dotenv()

llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
        temperature=0,
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
    )


store = InMemoryStore()

# 直接写入 / 读取（namespace 用于隔离不同用户）
store.put(("users", "u-001"), "profile", {"name": "小明", "city": "北京"})
item = store.get(("users", "u-001"), "profile")
print(item.value)   # {'name': '小明', 'city': '北京'}

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="你是一个友好的 AI 助手，记住用户说过的重要信息。",
    store=store,
)


# 定义工具
@tool
def search_web(query: str) -> str:
    """模拟搜索互联网信息，仅用于演示。"""
    return f"搜索结果（模拟）：关于 '{query}' 的相关信息..."



checkpointer = InMemorySaver()

# agent = create_agent(
#     model=llm,
#     tools=[],
#     system_prompt="你是一个友好的 AI 助手，记住用户说过的重要信息。",
#     checkpointer=checkpointer,
# )



def chat(session_id: str, text: str) -> str:
    config = {"configurable": {"thread_id": session_id}}
    profile = store.get(("users", "u-001"), "profile")
    message = HumanMessage(content=f"用户资料：{profile.value}\n用户问题：{text}")
    result = agent.invoke({"messages": [message]}, config)
    return result["messages"][-1].content


# print(chat("s1", "你好，我叫小明"))          # → 你好，小明！
# print(chat("s1", "我喜欢喝美式咖啡"))        # → 记住了
# print(chat("s1", "我是哪里人"))  # → 你叫小明，喜欢美式咖啡
# print(chat("s2", "我叫什么？"))              # → 新会话，不知道
print(chat("s1", "我是哪里人"))  # → 你叫小明，喜欢美式咖啡







