from common import model, SYSTEM_PROMPT
from common import TURNS, FINAL_QUESTION

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

history = [
    SystemMessage(content=SYSTEM_PROMPT)
]

def chat(question):

    history.append(
        HumanMessage(content=question)
    )

    # 每次传入完整历史
    response = model.invoke(history)

    history.append(response)

    return response


for question in TURNS:
    chat(question)

response = chat(FINAL_QUESTION)

print(response.content)
print(response.usage_metadata)