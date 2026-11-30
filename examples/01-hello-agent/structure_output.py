from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_openai import ChatOpenAI

import os
from dotenv import load_dotenv
# 1. 加载 .env（读取 LLM_MODEL_NAME / LLM_API_KEY / LLM_BASE_URL）
load_dotenv()

model = ChatOpenAI(
    model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
    api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
    temperature=0,
)

class ProductReview(BaseModel):
    """产品分析结果"""
    name: str = Field(description="产品名")
    category: str = Field(description="类别")
    pros: list[str] = Field(description="优点列表")
    cons: list[str] = Field(description="缺点列表")
    rating: int = Field(description="评分，1-10")


agent = create_agent(
    model=model,
    tools=[],
    response_format=ToolStrategy(ProductReview),   # v1 推荐：结构化输出策略
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "分析一下 小明"}]}
)

# structured_response 是已校验的 Pydantic 对象
review = result["structured_response"]
print(review.name, review.rating, review.pros, review.cons, review.category)
