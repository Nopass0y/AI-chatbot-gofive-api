import os
import requests
import json
import uuid
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from openai import OpenAI
from datetime import datetime
import sys

# Load environment variables
load_dotenv()

# Configuration
JIRA_BASE_URL = os.getenv("JIRA_BASE_URL")
JIRA_EMAIL = os.getenv("JIRA_EMAIL")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN")
JIRA_PROJECT_KEY = os.getenv("JIRA_PROJECT_KEY", "DEV")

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

def extract_description_text(doc):
    """
    Extract text from Atlassian Document Format (ADF) JSON.
    """
    if not doc or 'content' not in doc:
        return None

    full_text = ""

    def recurse_nodes(nodes):
        if not nodes:
            return ""
        text_content = ""
        for node in nodes:
            if node.get('type') == 'text' and 'text' in node:
                text_content += node['text']
            if 'content' in node:
                text_content += recurse_nodes(node['content'])
        return text_content

    for node in doc['content']:
        if node.get('type') == 'paragraph':
            full_text += recurse_nodes(node.get('content', [])) + "\n"
        else:
            full_text += recurse_nodes([node])
    
    return full_text.strip() or None

def fetch_jira_issues():
    """
    Fetch issues from Jira using JQL.
    """
    if not JIRA_BASE_URL or not JIRA_EMAIL or not JIRA_API_TOKEN:
        print("❌ Error: Missing Jira credentials. Please set JIRA_BASE_URL, JIRA_EMAIL, and JIRA_API_TOKEN in .env")
        return []

    url = f"{JIRA_BASE_URL}/rest/api/3/search"
    jql = f'project = {JIRA_PROJECT_KEY} AND type = Story AND status NOT IN ("DONE") ORDER BY created DESC'
    fields = 'id,key,summary,description,project,issuetype,customfield_10020' # customfield_10020 is often Sprint

    print(f"Fetching Jira issues from {JIRA_BASE_URL} for project {JIRA_PROJECT_KEY}...")
    
    try:
        response = requests.get(
            url,
            params={'jql': jql, 'fields': fields},
            auth=(JIRA_EMAIL, JIRA_API_TOKEN),
            headers={"Accept": "application/json"}
        )
        response.raise_for_status()
        data = response.json()
        print(f"✅ Found {len(data.get('issues', []))} issues.")
        return data.get('issues', [])
    except Exception as e:
        print(f"❌ Error fetching Jira data: {e}")
        return []

def update_sources_file(url, chunks_count, title):
    """Update the sources tracking file"""
    if os.path.exists(SOURCES_FILE):
        with open(SOURCES_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = {"sources": []}
    
    existing = next((s for s in data["sources"] if s["url"] == url), None)
    
    entry = {
        "url": url,
        "ingested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "chunks": chunks_count,
        "note": f"Jira Issue: {title}"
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

def ingest_issues():
    issues = fetch_jira_issues()
    if not issues:
        return

    for issue in issues:
        key = issue['key']
        fields = issue['fields']
        summary = fields.get('summary', '')
        description_adf = fields.get('description')
        description_text = extract_description_text(description_adf) or "No description provided."
        
        # Sprint handling
        sprints = fields.get('customfield_10020')
        sprint_name = "None"
        if isinstance(sprints, list) and len(sprints) > 0:
            sprint_name = ", ".join([s.get('name', '') for s in sprints])
        elif isinstance(sprints, dict):
            sprint_name = sprints.get('name', '')

        # Construct Content
        issue_url = f"{JIRA_BASE_URL}/browse/{key}"
        title = f"{key}: {summary}"
        
        full_content = f"""Jira Issue: {key}
Title: {summary}
Project: {fields.get('project', {}).get('name')}
Type: {fields.get('issuetype', {}).get('name')}
Sprint: {sprint_name}
URL: {issue_url}

Description:
{description_text}
"""
        
        print(f"Processing {key}...")
        
        article_id = str(uuid.uuid4())
        points = []

        # 1. Metadata Point
        metadata_text = f"Jira Issue: {key} - {summary}\nDescription: {description_text[:200]}..."
        metadata_embedding = get_embedding(metadata_text)
        points.append(PointStruct(
            id=str(uuid.uuid4()),
            vector=metadata_embedding,
            payload={
                "text": metadata_text,
                "source": issue_url,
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
                        "source": issue_url,
                        "article_id": article_id,
                        "type": "content",
                        "full_content": full_content
                    }
                ))

        # Upsert
        if points:
            qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            update_sources_file(issue_url, len(points), title)
            print(f"✅ Ingested {key} ({len(points)} points)")

if __name__ == "__main__":
    ingest_issues()
