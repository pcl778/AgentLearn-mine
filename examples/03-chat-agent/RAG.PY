import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
load_dotenv()


# # 1) 准备文档
# documents = [
#     Document(
#         page_content="AI Agent 是一种能够自主感知环境、理解意图、做出决策并采取行动的智能软件系统。",
#         metadata={"source": "agent_intro", "page": 1},
#     ),
#     Document(
#         page_content="LangChain 是一个用于构建 LLM 应用的开发框架，提供模型调用、链式组合、Agent 等能力。",
#         metadata={"source": "langchain_intro", "page": 2},
#     ),
#     Document(
#         page_content="向量数据库将文本转换为向量进行存储，支持基于语义相似度的检索。",
#         metadata={"source": "vector_db", "page": 3},
#     ),
# ]

# 2) 初始化 Embedding 模型
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


embeddings = OpenAIEmbeddings(
    model=os.getenv("SILICONFLOW_MODEL_NAME", "BAAI/bge-large-zh-v1.5"),
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
    check_embedding_ctx_length=False

)
llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    temperature=0,
)
# ✅ 下次启动直接从磁盘加载已有集合
vectorstore = Chroma(
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# ✅ 增量写入（同样自动落盘）
vectorstore.add_documents([
    Document(page_content="RAG 是检索增强生成。", metadata={"source": "rag_intro", "page": 3},)
])

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
def format_docs(docs) -> str:
    """把检索结果拼成带来源标注的上下文。"""
    return "\n\n".join(
        f"[来源: {d.metadata.get('source', '未知')}]\n{d.page_content}" for d in docs
    )
# 3) 组装 RAG 链
prompt = ChatPromptTemplate.from_template(
    "基于以下参考信息回答问题；若参考信息不足，请直接说“未找到相关信息”。\n\n"
    "参考信息：\n{context}\n\n问题：{question}"
)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
answer = rag_chain.invoke("AI Agent 有哪些核心能力？")
print(answer)

# # 3) 创建向量存储（自动计算向量并索引；指定 persist_directory 即持久化）
# vectorstore = Chroma.from_documents(
#     documents=documents,
#     embedding=embeddings,
#     persist_directory="./chroma_db",
# )


# 3.1) 查看向量维度 & 前几位数值（从 Chroma collection 里取出已入库的真实向量）
stored = vectorstore.get(include=["embeddings", "documents"])
vectors = stored["embeddings"]
print(f"向量总数: {len(vectors)}")
print(f"向量维度: {len(vectors[0])}")
print(f"第 1 条向量前 5 位: {vectors[0][:5]}")


# 4) 检索
results = vectorstore.similarity_search("什么是 RAG？", k=2)
for i, doc in enumerate(results, 1):
    page = doc.metadata.get("page", "无页码")
    source = doc.metadata.get("source", "未知来源")
    print(f"结果 {i}:[{page}] {doc.page_content[:40]}... | 来源: {source}")
