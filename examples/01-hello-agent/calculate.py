import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class ResumeInfo(BaseModel):
    """从简历里提取的信息。"""

    name: str | None = Field(default=None, description="姓名，未提到时填 null")
    skills: list[str] = Field(
        description="逐项提取原文明确提到的技能，包括“熟悉”“擅长”“会使用”后面的技能名。原文未提到任何技能时才填空列表。"
    )
    years: float | None = Field(default=None, ge=0, description="工作年限，未提到时填 null")


def main():
    resume_text = input("请粘贴一段简历：").strip()
    if not resume_text:
        raise SystemExit("简历内容为空。")

    load_dotenv()
    model = ChatOpenAI(
        model=os.getenv("LLM_MODEL_NAME", "gpt-5.5"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE"),
        temperature=0,
    )
    agent = create_agent(
        model=model,
        response_format=ToolStrategy(ResumeInfo),
        system_prompt="从用户提供的简历提取信息。只填写原文明确给出的内容。缺少姓名或工作年限时填 null，缺少技能时填空列表。",
    )

    result = agent.invoke({"messages": [{"role": "user", "content": resume_text}]})
    resume = result.get("structured_response")
    if resume is None:
        raise SystemExit("模型没有返回结构化结果。")
    print(resume.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
