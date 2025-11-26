import json
import os

SOURCES_FILE = "data/knowledge_sources.json"

def list_sources():
    """Display all knowledge sources"""
    if not os.path.exists(SOURCES_FILE):
        print("No sources file found. Please ingest some URLs first.")
        return
    
    with open(SOURCES_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    sources = data.get("sources", [])
    
    if not sources:
        print("No sources ingested yet.")
        return
    
    print(f"\n{'='*80}")
    print(f"GONGON Knowledge Base Sources ({len(sources)} total)")
    print(f"{'='*80}\n")
    
    for i, source in enumerate(sources, 1):
        print(f"{i}. {source['url']}")
        print(f"   Ingested: {source['ingested_at']}")
        print(f"   Chunks: {source['chunks']}")
        if source.get('note'):
            print(f"   Note: {source['note']}")
        print()

if __name__ == "__main__":
    list_sources()
