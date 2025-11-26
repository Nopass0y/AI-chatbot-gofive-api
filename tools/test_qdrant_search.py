import os
from qdrant_client import QdrantClient
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
qdrant_client = QdrantClient(path="data/qdrant_db")
print(dir(qdrant_client))
COLLECTION_NAME = "knowledge_base"

def test_search(query):
    print(f"Query: {query}")
    response = openai_client.embeddings.create(
        input=query,
        model="text-embedding-3-small"
    )
    query_vector = response.data[0].embedding
    
    search_result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=3
    ).points
    
    for hit in search_result:
        print(f"Score: {hit.score:.4f} | Text: {hit.payload.get('text', '')[:100]}...")

if __name__ == "__main__":
    test_search("What is the company mascot?")
    print("-" * 20)
    test_search("ขั้นตอนการจับคู่เวลาเข้าออกงาน")
