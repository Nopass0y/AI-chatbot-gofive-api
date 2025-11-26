import sys
import pandas as pd
import os
import uuid
import json
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from openai import OpenAI
from datetime import datetime

# Load environment variables
load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_PATH = "data/qdrant_db"
COLLECTION_NAME = "knowledge_base"
SOURCES_FILE = "data/knowledge_sources.json"

# Initialize Clients
openai_client = OpenAI(api_key=OPENAI_API_KEY)
qdrant_client = QdrantClient(path=QDRANT_PATH)

def get_embedding(text):
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

def update_sources_file(filename, chunks_count, issue_count):
    """Update the sources tracking file"""
    if os.path.exists(SOURCES_FILE):
        with open(SOURCES_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = {"sources": []}
    
    url = f"file://{filename}"
    existing = next((s for s in data["sources"] if s["url"] == url), None)
    
    entry = {
        "url": url,
        "ingested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "chunks": chunks_count,
        "note": f"CSV Import: {issue_count} issues from {filename}"
    }

    if existing:
        existing.update(entry)
        print(f"Updated source entry for: {url}")
    else:
        data["sources"].append(entry)
        print(f"Added new source entry for: {url}")
    
    os.makedirs(os.path.dirname(SOURCES_FILE), exist_ok=True)
    with open(SOURCES_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def ingest_csv(file_path):
    print(f"Reading CSV from: {file_path}")
    try:
        df = pd.read_csv(file_path)
        print(f"Found {len(df)} rows.")
        
        total_points = 0
        
        for index, row in df.iterrows():
            key = row.get('Issue key', '')
            summary = row.get('Summary', '')
            description = str(row.get('Description', ''))
            
            if pd.isna(description) or description.lower() == 'nan':
                description = "No description provided."
            
            # Basic cleaning of Jira markup (optional, can be improved)
            description = description.replace("{quote}", "").replace("{noformat}", "")

            title = f"{key}: {summary}"
            full_content = f"""Jira Issue: {key}
Title: {summary}
Reporter: {row.get('Reporter', 'Unknown')}
Created: {row.get('Created', 'Unknown')}
Resolved: {row.get('Resolved', 'Unknown')}

Description:
{description}
"""
            
            print(f"Processing {key}...")
            
            article_id = str(uuid.uuid4())
            points = []

            # 1. Metadata Point
            metadata_text = f"Issue: {key} - {summary}\nDescription: {description[:200]}..."
            metadata_embedding = get_embedding(metadata_text)
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=metadata_embedding,
                payload={
                    "text": metadata_text,
                    "source": f"csv:{key}",
                    "article_id": article_id,
                    "type": "metadata",
                    "full_content": full_content
                }
            ))

            # 2. Content Chunks
            chunk_size = 800
            overlap = 150
            
            for i in range(0, len(full_content), chunk_size - overlap):
                chunk = full_content[i:i + chunk_size]
                if len(chunk) > 50:
                    embedding = get_embedding(chunk)
                    points.append(PointStruct(
                        id=str(uuid.uuid4()),
                        vector=embedding,
                        payload={
                            "text": chunk,
                            "source": f"csv:{key}",
                            "article_id": article_id,
                            "type": "content",
                            "full_content": full_content
                        }
                    ))

            # Upsert per issue to avoid massive batches
            if points:
                qdrant_client.upsert(
                    collection_name=COLLECTION_NAME,
                    points=points
                )
                total_points += len(points)
        
        update_sources_file(os.path.basename(file_path), total_points, len(df))
        print(f"✅ Successfully ingested {len(df)} issues ({total_points} points) from CSV.")

    except Exception as e:
        print(f"❌ Error ingesting CSV: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/ingest_csv.py <path_to_csv>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    ingest_csv(file_path)
