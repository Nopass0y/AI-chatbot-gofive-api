import json
import sys
import os
from ingest import ingest_url

def batch_ingest_from_json(json_file):
    """
    อ่าน Articles.json และ ingest ทุก URL เข้า knowledge base
    """
    # โหลด JSON
    with open(json_file, 'r', encoding='utf-8') as f:
        articles = json.load(f)
    
    # รวบรวม URLs ที่ไม่ซ้ำกัน
    urls = set()
    for article in articles:
        if 'url' in article and article['url']:
            urls.add(article['url'])
    
    print(f"Found {len(urls)} unique URLs to ingest")
    print(f"{'='*80}\n")
    
    # Ingest แต่ละ URL
    success_count = 0
    failed_urls = []
    
    for i, url in enumerate(sorted(urls), 1):
        print(f"\n[{i}/{len(urls)}] Processing: {url}")
        print(f"{'-'*80}")
        
        try:
            ingest_url(url)
            success_count += 1
            print(f"✅ Success")
        except Exception as e:
            print(f"❌ Failed: {e}")
            failed_urls.append(url)
    
    # สรุปผล
    print(f"\n{'='*80}")
    print(f"📊 SUMMARY")
    print(f"{'='*80}")
    print(f"Total URLs: {len(urls)}")
    print(f"✅ Successfully ingested: {success_count}")
    print(f"❌ Failed: {len(failed_urls)}")
    
    if failed_urls:
        print(f"\n Failed URLs:")
        for url in failed_urls:
            print(f"  - {url}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/batch_ingest_from_json.py <path_to_articles.json>")
        sys.exit(1)
    
    json_file = sys.argv[1]
    
    if not os.path.exists(json_file):
        print(f"Error: File '{json_file}' not found")
        sys.exit(1)
    
    batch_ingest_from_json(json_file)
