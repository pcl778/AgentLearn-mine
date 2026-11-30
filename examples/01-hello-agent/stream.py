import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(
    model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
    api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
)
agent = create_agent(model=model, tools=[], system_prompt="你是一个中文写作助手。")
print("🤖 ", end="")
for chunk, metadata in agent.stream(
    {"messages": [{"role": "user", "content": "写一首关于秋天的五言绝句"}]},
    stream_mode="messages",          # 逐 token 产出 (message_chunk, metadata)
):
    if chunk.content:                # chunk 是 AIMessageChunk
        print(chunk.content, end="", flush=True)
print()