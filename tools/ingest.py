import sys
import requests
from bs4 import BeautifulSoup
import os
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams
from openai import OpenAI
from dotenv import load_dotenv
import uuid
import json
from datetime import datetime

# Load environment variables
load_dotenv()

# Initialize clients
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
qdrant_client = QdrantClient(path="data/qdrant_db")
COLLECTION_NAME = "knowledge_base"
SOURCES_FILE = "data/knowledge_sources.json"

def get_embedding(text):
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

def update_sources_file(url, chunks_count):
    """Update the sources tracking file with new ingestion"""
    # Load existing sources
    if os.path.exists(SOURCES_FILE):
        with open(SOURCES_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = {"sources": []}
    
    # Check if URL already exists
    existing = next((s for s in data["sources"] if s["url"] == url), None)
    
    if existing:
        # Update existing entry
        existing["ingested_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        existing["chunks"] = chunks_count
        existing["note"] = "Re-ingested with article metadata"
        print(f"Updated existing source entry for: {url}")
    else:
        # Add new entry
        data["sources"].append({
            "url": url,
            "ingested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "chunks": chunks_count,
            "note": "Ingested with article metadata"
        })
        print(f"Added new source entry for: {url}")
    
    # Save back to file
    os.makedirs(os.path.dirname(SOURCES_FILE), exist_ok=True)
    with open(SOURCES_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def find_article_metadata(url):
    """Try to find article metadata from Articles.json"""
    articles_file = "data/Articles.json"
    if os.path.exists(articles_file):
        with open(articles_file, 'r', encoding='utf-8') as f:
            articles = json.load(f)
            for article in articles:
                if article.get("url") == url:
                    return {
                        "name": article.get("name", ""),
                        "description": article.get("description") or ""
                    }
    return None

def ingest_url(url):
    print(f"Fetching content from: {url}")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract text
        text_content = []
        if soup.title:
            text_content.append(f"Title: {soup.title.string}")
        
        for element in soup.find_all(['p', 'h1', 'h2', 'h3', 'li']):
            text = element.get_text(strip=True)
            if text:
                text_content.append(text)
        
        if not text_content:
            print("No text content found.")
            return

        full_text = "\n".join(text_content)
        article_id = str(uuid.uuid4())  # Unique ID for this article
        
        # Get metadata from Articles.json if available
        metadata = find_article_metadata(url)
        
        points = []
        
        # STRATEGY 1: Store article metadata as searchable entry
        if metadata and (metadata["name"] or metadata["description"]):
            metadata_text = f"Article: {metadata['name']}\n"
            if metadata["description"]:
                metadata_text += f"Description: {metadata['description']}\n"
            metadata_text += f"Source: {url}"
            
            metadata_embedding = get_embedding(metadata_text)
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=metadata_embedding,
                payload={
                    "text": metadata_text,
                    "source": url,
                    "article_id": article_id,
                    "type": "metadata",  # Mark as metadata
                    "full_content": full_text  # Store full article content
                }
            ))
            print(f"Added metadata entry: {metadata['name']}")
        
        # STRATEGY 2: Chunk content into smaller pieces
        chunk_size = 800  # Smaller chunks for better granularity
        overlap = 150
        chunks = []
        
        for i in range(0, len(full_text), chunk_size - overlap):
            chunk = full_text[i:i + chunk_size]
            if len(chunk) > 50:
                chunks.append(chunk)
        
        print(f"Split into {len(chunks)} content chunks.")
        
        # Add content chunks
        for chunk in chunks:
            embedding = get_embedding(chunk)
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={
                    "text": chunk,
                    "source": url,
                    "article_id": article_id,
                    "type": "content",  # Mark as content chunk
                    "full_content": full_text  # Store reference to full article
                }
            ))
            
        if points:
            qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            print(f"Successfully ingested {len(points)} points (metadata + chunks) into Qdrant.")
            
            # Update sources tracking file
            update_sources_file(url, len(points))
        else:
            print("No valid chunks to ingest.")
            
    except Exception as e:
        print(f"Error ingesting URL: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/ingest.py <url>")
        sys.exit(1)
    
    url = sys.argv[1]
    ingest_url(url)

