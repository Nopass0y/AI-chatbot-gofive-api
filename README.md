# 🤖 GONGON - AI Chatbot with RAG

A production-ready AI chatbot powered by **Multi-Agent Architecture** and **Retrieval-Augmented Generation (RAG)** using Qdrant vector database.

## ✨ Features

- **🧠 Multi-Agent System**: GONGON agent with internal reviewer for quality assurance
- **📚 RAG with Qdrant**: Semantic search over knowledge base using vector embeddings
- **💬 Session Management**: Maintains conversation context across multiple turns
- **🔄 Auto-generated Session IDs**: Seamless session handling for stateless clients
- **📊 CSV Knowledge Import**: Bulk ingest from Jira user stories and documentation
- **🔍 Intelligent Query Rewriting**: LLM-powered query expansion for better retrieval
- **🎯 Two-Tier Hierarchical Search**: Searches metadata first, then content chunks
- **🔗 Smart Source Citations**: Shows URLs for Articles, labels for CSV data

## 🏗️ Architecture

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │ HTTP Request
       ▼
┌─────────────────────────────────┐
│     FastAPI (main.py)           │
│  ┌─────────────────────────┐   │
│  │  Session Management     │   │
│  └─────────────────────────┘   │
└──────────┬──────────────────────┘
           │
           ▼
┌──────────────────────────────────┐
│   Multi-Agent Runner             │
│  ┌────────────┐  ┌─────────────┐│
│  │  GONGON    │→ │  Reviewer   ││
│  │  Agent     │← │  Agent      ││
│  └────────────┘  └─────────────┘│
└──────────┬───────────────────────┘
           │
           ▼
┌──────────────────────────────────┐
│  Knowledge Base Tool             │
│  ┌──────────────────────────┐   │
│  │  Qdrant Vector Database  │   │
│  │  - Articles (URLs)       │   │
│  │  - User Stories (CSV)    │   │
│  └──────────────────────────┘   │
└──────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- OpenAI API Key

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/ai-chat-bot.git
cd ai-chat-bot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

4. Run the server:
```bash
python3 -m uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

## 📖 API Usage

### Chat Endpoint

**Request:**
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "มี package อะไรบ้าง?",
    "session_id": "optional-session-id"
  }'
```

**Response:**
```json
{
  "reply": "empeo มี 5 แพ็กเกจหลัก ได้แก่...",
  "agent_name": "GONGON",
  "session_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

### Session Management

- **Auto-generated**: If no `session_id` is provided, the API automatically creates one
- **Persistent**: Use the returned `session_id` in subsequent requests to maintain context
- **Isolated**: Each session maintains separate conversation history

## 🔧 Tools & Scripts

### Ingest URLs
```bash
python tools/ingest.py "https://example.com/article"
```

### Ingest CSV (Jira Stories)
```bash
python tools/ingest_csv.py "path/to/stories.csv"
```

### List Knowledge Sources
```bash
python tools/list_sources.py
```

## 📊 Knowledge Base

The system currently contains:
- **435 Articles** from help documentation
- **2,145 User Stories** from Jira export (6,773 chunks)
- Total: **~7,200 searchable chunks**

## 🧪 Testing

Run the test suite:
```bash
python test_chatbot.py
```

## 🛠️ Technology Stack

- **Framework**: FastAPI
- **LLM**: OpenAI GPT-4o-mini
- **Embeddings**: OpenAI text-embedding-3-small
- **Vector DB**: Qdrant (local)
- **Agent Framework**: openai-agents
- **Language**: Python 3.12

## 📁 Project Structure

```
.
├── main.py                 # FastAPI application & agents
├── tools/
│   ├── ingest.py          # URL ingestion script
│   ├── ingest_csv.py      # CSV ingestion script
│   └── list_sources.py    # List knowledge sources
├── data/
│   ├── qdrant_db/         # Vector database (excluded from git)
│   └── knowledge_sources.json
├── test_chatbot.py        # Test suite
└── requirements.txt       # Python dependencies
```

## 🔐 Environment Variables

```env
OPENAI_API_KEY=your-api-key-here
```

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📮 Contact

For questions or support, please open an issue on GitHub.

---

Built with ❤️ using OpenAI Agents & Qdrant
