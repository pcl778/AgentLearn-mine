from langchain_openai import OpenAIEmbeddings

embedding = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vector = embedding.embed_query("用户来自北京")

print(type(vector))
print(len(vector))
print(vector[:5])