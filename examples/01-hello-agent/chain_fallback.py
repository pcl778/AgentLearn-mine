import os

from langchain_core.prompts import ChatPromptTemplate


from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableBranch, RunnableLambda


load_dotenv()

primary = ChatOpenAI(
        model="gpt-5.5",
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
        temperature=0,
    )
backup = ChatOpenAI(
        model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
        temperature=0,
    )
 
# llm = ChatOpenAI(model="gpt-5.5", temperature=0)
parser = StrOutputParser()


def make_chain(role: str):
    prompt = (ChatPromptTemplate.from_template(f"你是{role}，请回应：{{input}}"))
    return    (prompt 
            | primary.with_retry(stop_after_attempt=2) 
            | parser).with_fallbacks([prompt | backup | parser]) 
    

complaint_chain = make_chain("投诉处理专员")
inquiry_chain = make_chain("售前咨询顾问")
default_chain = make_chain("通用客服")

branch = RunnableBranch(
    (lambda x: "投诉" in x["input"], complaint_chain),
    (lambda x: "咨询" in x["input"], inquiry_chain),
    default_chain,          # 兜底：以上都不匹配时走这里
)

print(branch.invoke({"input": "我要投诉你们的物流"}))
print(branch.invoke({"input": "我最近有点伤心"}))
# translate_chain = (
#     ChatPromptTemplate.from_template("把以下英文文字翻译成中文：\n{text}")
#     | llm | parser
# )
# summurize_chain = (
#     ChatPromptTemplate.from_template("根据下面的文字做3点总结：\n\n{outline}")
#     | llm | parser
# )

# # 组合成顺序 Chain：outline_chain 的输出直接喂给 article_chain
# full_chain = translate_chain | summurize_chain
# print(full_chain.invoke({"theme": "为什么 AI Agent 是未来趋势"}))
# for chunk in full_chain.stream({"text": "Why is AI Agent the future trend?"}):             # 流式
#     print(chunk, end="", flush=True)


# prompt = ChatPromptTemplate.from_template("用一句话解释：{topic}")
# chain = prompt | llm | StrOutputParser()

# print(chain.invoke({"topic": "什么是 LCEL"}))                 # 单次
# print(chain.batch([{"topic": "苹果"}, {"topic": "banana"}]))         # 批量
# for chunk in chain.stream({"topic": "流式输出"}):             # 流式
#     print(chunk, end="", flush=True)
