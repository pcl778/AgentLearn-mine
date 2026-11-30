import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
        temperature=0,
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
    )
model = ChatOpenAI(
    model=llm,
    temperature=0,
    max_retries=0
)

SYSTEM_PROMPT = """
你是一名科研助手。

准确记住用户提供的实验信息。
对于普通的记录请求，只回复“已记录”。
对于其他普通问题，简短回答。

如果用户询问历史信息，只根据可用上下文回答。
不知道的信息回答“未知”，不要编造。
"""

def filler(n):
    return [
        f"请简要解释第{i}个实验日志："
        + "模型训练需要关注数据质量、收敛情况和泛化能力。" * 12
        for i in range(n)
    ]

TURNS = [
    "我的科研项目名称是SonarLab，随机种子是7319。",

    *filler(10),

    "记录：初始学习率设置为1e-4。",

    *filler(10),

    "经过实验验证，将当前学习率从1e-4修改为1e-5。",

    *filler(10),

    "记录：当前Batch Size为16。"
]

FINAL_QUESTION = """
请回答以下五个问题：

1. 我的项目名称是什么？
2. 随机种子是多少？
3. 初始学习率是多少？
4. 当前学习率是多少？
5. Batch Size是多少？

不知道的字段填写“未知”。
"""