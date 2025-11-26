import requests
import json
import sys

BASE_URL = "http://127.0.0.1:8000"

def test_session_memory():
    print("\n🚀 AI Chat Bot Session Memory Test")
    print("="*60)

    # Test CSV Knowledge
    print("\n🧪 Testing CSV Knowledge...")
    
    question = "มีปัญหาเรื่องการ assign task ผิดพลาดแก้ไขไม่ได้หรือไม่?"
    print(f"\n[Question] {question}")
    
    try:
        response = requests.post(
            f"{BASE_URL}/chat",
            json={"message": question}
        )
        response.raise_for_status()
        data = response.json()
        print(f"🤖 Bot: {data['reply']}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    try:
        # Check if server is running
        requests.get(BASE_URL)
        test_session_memory()
    except requests.exceptions.ConnectionError:
        print("❌ Connection Error: Server is not running.")
        print("⚠️  Please run: python3 -m uvicorn main:app --reload")
        sys.exit(1)
