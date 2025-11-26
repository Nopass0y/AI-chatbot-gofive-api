import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from openai import OpenAI
from dotenv import load_dotenv
import uuid

# Load environment variables
load_dotenv()

# Initialize clients
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
qdrant_client = QdrantClient(path="data/qdrant_db")

COLLECTION_NAME = "knowledge_base"

def get_embedding(text):
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

def migrate():
    print("Starting migration...")
    
    # Re-create collection
    if qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.delete_collection(COLLECTION_NAME)
    
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
    )
    
    # Read existing knowledge
    if not os.path.exists("data/knowledge.txt"):
        print("No knowledge.txt found.")
        return

    with open("data/knowledge.txt", "r") as f:
        content = f.read()
    
    # Split content (simple split by double newline for now, can be improved)
    chunks = content.split("\n\n")
    
    points = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
            
        print(f"Processing chunk: {chunk[:50]}...")
        embedding = get_embedding(chunk)
        
        points.append(PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={"text": chunk}
        ))
    
    # Upload to Qdrant
    if points:
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        print(f"Successfully migrated {len(points)} chunks to Qdrant.")
    else:
        print("No valid chunks found to migrate.")

if __name__ == "__main__":
    migrate()
