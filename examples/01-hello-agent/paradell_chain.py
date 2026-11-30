import os

from langchain_core.prompts import ChatPromptTemplate


from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()

llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
        temperature=0,
    )
# llm = ChatOpenAI(model="gpt-5.5", temperature=0)

parser = StrOutputParser()

translate_chain = (
    ChatPromptTemplate.from_template("把以下英文文字翻译成中文：\n{text}")
    | llm | parser
)
summurize_chain = (
    ChatPromptTemplate.from_template("根据下面的文字做3点总结：\n\n{text}")
    | llm | parser
)
novel_chain = (
    ChatPromptTemplate.from_template("根据下面的文字写一篇具有浪漫主义的中文短小说,字数大概在100字左右：\n\n{text}")
    | llm | parser
)
parallel = RunnableParallel(
    original=RunnablePassthrough(),
    analysis=translate_chain,
    summary=summurize_chain,
    novel=novel_chain,
)
# 组合成顺序 Chain：outline_chain 的输出直接喂给 article_chain
full_chain = translate_chain | summurize_chain
# print(full_chain.invoke({"theme": "为什么 AI Agent 是未来趋势"}))
for chunk in parallel.stream({"text": "Why is AI Agent the future trend?"}):             # 流式
    print(chunk, end="", flush=True)


# prompt = ChatPromptTemplate.from_template("用一句话解释：{topic}")
# chain = prompt | llm | StrOutputParser()

# print(chain.invoke({"topic": "什么是 LCEL"}))                 # 单次
# print(chain.batch([{"topic": "苹果"}, {"topic": "banana"}]))         # 批量
# for chunk in chain.stream({"topic": "流式输出"}):             # 流式
#     print(chunk, end="", flush=True)
