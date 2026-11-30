import os

from langchain_core.prompts import ChatPromptTemplate


from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
        temperature=0,
    )
# llm = ChatOpenAI(model="gpt-5.5", temperature=0)
prompt = ChatPromptTemplate.from_template("用一句话解释：{topic}")
chain = prompt | llm | StrOutputParser()

print(chain.invoke({"topic": "什么是 LCEL"}))                 # 单次
print(chain.batch([{"topic": "苹果"}, {"topic": "banana"}]))         # 批量
for chunk in chain.stream({"topic": "流式输出"}):             # 流式
    print(chunk, end="", flush=True)
