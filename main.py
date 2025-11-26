import os
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agents import Agent, Runner
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="GONGON - AI Chat Bot API (Multi-Agent RAG)")

# --- Tools ---

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from openai import OpenAI
from agents import function_tool

# Initialize clients for tools
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
qdrant_client = QdrantClient(path="data/qdrant_db")
COLLECTION_NAME = "knowledge_base"

def generate_search_queries(original_query: str) -> list[str]:
    """
    Use LLM to generate alternative search queries for better retrieval.
    """
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": """You are a query expansion expert for an HR/workforce management knowledge base (empeo system).

Given a user question, generate 3-5 alternative search queries that could help find relevant information.

Think about:
- What is the user really asking about?
- What synonyms or related terms exist (both Thai and English)?
- What are the technical/formal terms for this concept?
- What features or modules might contain this information?

For example:
- "empeo มี package อะไรบ้าง" → ["แพ็กเกจ empeo", "empeo แผนการใช้งาน", "empeo pricing plan", "ราคา empeo", "เปรียบเทียบแพ็กเกจ"]
- "ลาป่วยอย่างไร" → ["วิธีลาป่วย", "ขั้นตอนการลาป่วย", "sick leave", "การขออนุมัติลาป่วย"]

Return ONLY a JSON array of query strings (3-5 strings), no explanation.
Example: ["query 1", "query 2", "query 3"]"""
                },
                {
                    "role": "user",
                    "content": f"User question: {original_query}\n\nGenerate alternative search queries as JSON array:"
                }
            ],
            temperature=0.7,
            max_tokens=300
        )
        
        import json
        content = response.choices[0].message.content.strip()
        print(f"\n🔍 LLM generated queries: {content}")  # Debug log
        
        queries = json.loads(content)
        all_queries = [original_query] + queries
        print(f"📝 All search queries: {all_queries}")  # Debug log
        
        return all_queries
        
    except Exception as e:
        print(f"❌ Query generation error: {e}")
        return [original_query]  # Fallback to original

def search_with_query(query: str, limit: int = 8) -> list:
    """
    Execute a single semantic search query.
    Returns list of (score, text, source) tuples.
    """
    # Generate embedding
    response = openai_client.embeddings.create(
        input=query,
        model="text-embedding-3-small"
    )
    query_vector = response.data[0].embedding
    
    # Search Qdrant
    search_result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit
    ).points
    
    results = []
    for hit in search_result:
        score = hit.score
        text = hit.payload.get("text", "")
        source = hit.payload.get("source", "")
        results.append((score, text, source))
    
    return results

@function_tool
def search_knowledge_base(query: str) -> str:
    """
    Two-tier hierarchical search:
    1. Search article metadata (name + description) first
    2. If not found, search content chunks  
    3. When match found, return FULL ARTICLE content
    """
    try:
        # Generate embedding for query
        response = openai_client.embeddings.create(
            input=query,
            model="text-embedding-3-small"
        )
        query_vector = response.data[0].embedding
        
        # TIER 1: Search metadata entries first (higher recall for title/description matches)
        metadata_results = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=Filter(
                must=[FieldCondition(key="type", match=MatchValue(value="metadata"))]
            ),
            limit=3
        ).points
        
        matched_articles = {}
        sources = []
        
        # Check metadata matches
        for hit in metadata_results:
            score = hit.score
            if score > 0.30:  # Threshold for metadata
                article_id = hit.payload.get("article_id")
                full_content = hit.payload.get("full_content", "")
                source = hit.payload.get("source", "")
                metadata_text = hit.payload.get("text", "")
                
                if article_id and article_id not in matched_articles:
                    matched_articles[article_id] = {
                        "score": score,
                        "content": full_content,
                        "source": source,
                        "match_type": "metadata",
                        "metadata": metadata_text
                    }
                    if source not in sources:
                        sources.append(source)
                    print(f"✓ Metadata match (score: {score:.2f}): {source}")
        
        # TIER 2: If no good metadata matches, search content chunks
        if len(matched_articles) < 2:  # Get at least 2 articles
            content_results = qdrant_client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                query_filter=Filter(
                    must=[FieldCondition(key="type", match=MatchValue(value="content"))]
                ),
                limit=10  # Check more chunks
            ).points
            
            for hit in content_results:
                score = hit.score
                if score > 0.25:  # Lower threshold for content
                    article_id = hit.payload.get("article_id")
                    full_content = hit.payload.get("full_content", "")
                    source = hit.payload.get("source", "")
                    
                    if article_id and article_id not in matched_articles:
                        matched_articles[article_id] = {
                            "score": score,
                            "content": full_content,
                            "source": source,
                            "match_type": "content"
                        }
                        if source not in sources:
                            sources.append(source)
                        print(f"✓ Content match (score: {score:.2f}): {source}")
                    
                    # Stop after getting enough articles
                    if len(matched_articles) >= 3:
                        break
        
        if not matched_articles:
            return "No relevant information found in the knowledge base."
        
        # Sort by score and format output
        sorted_articles = sorted(matched_articles.values(), key=lambda x: x["score"], reverse=True)
        
        # Return full article content from top matches
        output_parts = []
        for i, article in enumerate(sorted_articles[:2], 1):  # Top 2 articles
            content = article["content"]
            score = article["score"]
            match_type = article["match_type"]
            
            # Include metadata if available
            if match_type == "metadata" and "metadata" in article:
                output_parts.append(f"[Article {i} - Relevance: {score:.2f} - Matched by: title/description]\n{article['metadata']}\n\n{content[:8000]}")  # Show metadata + first 8000 chars
            else:
                output_parts.append(f"[Article {i} - Relevance: {score:.2f}]\n{content[:8000]}")  # First 8000 chars
        
        output = "\n\n" + "="*80 + "\n\n".join(output_parts)
        
        # Add source links
        # Add source links
        formatted_sources = []
        has_csv_source = False
        
        for source in sources:
            if source.startswith("http"):
                formatted_sources.append(source)
            elif source.startswith("csv:") and not has_csv_source:
                formatted_sources.append("อ้างอิงมาจาก empeo-user-story")
                has_csv_source = True  # Add only once
        
        if formatted_sources:
            output += "\n\n📚 อ้างอิงจาก:\n"
            for i, source in enumerate(formatted_sources[:3], 1):
                output += f"{i}. {source}\n"
        
        return output
            
    except Exception as e:
        print(f"Search error: {e}")
        return f"Error searching knowledge base: {str(e)}"

# --- Agents ---

# Forward declaration
reviewer_agent = None

@function_tool
def transfer_to_reviewer():
    """Transfer to the Reviewer to check the answer quality."""
    return reviewer_agent

@function_tool
def transfer_to_gongon():
    """Transfer back to GONGON with feedback for improvement."""
    return gongon_agent

# Main GONGON Agent
gongon_agent = Agent(
    name="GONGON",
    instructions="""You are GONGON, a helpful AI assistant for customer support.
    
When answering questions:
1. ALWAYS use the 'search_knowledge_base' tool FIRST for questions about:
   - Company information (mascot, codes, internal procedures)
   - Specific procedures or policies
   - Any factual information that might be in the knowledge base
   
2. When formulating your answer:
   - **READ ALL search results carefully** - information may be spread across multiple chunks
   - **SYNTHESIZE** information from ALL relevant search results, not just the first one
   - **ONLY** state information that is EXPLICITLY present in the search results
   - **NEVER** make assumptions, infer, or guess information not in the results
   - If search results show partial information (e.g., mention "Lite" package without others):
     * List out what you found explicitly (e.g., "empeo มีแพ็กเกจ Lite...")  
     * Mention คthat more details can be found in the reference links
   - If search results mention a list/count (e.g., "มี 5 แพ็กเกจ") but show details for only some:
     * Extract and list whatever details ARE shown
     * Be clear about what info is available vs what isn't
   - Be honest about information gaps
   - ALWAYS include the reference links (📚 อ้างอิงจาก:) at the END of your answer
   - **COPY the reference list EXACTLY as it appears in the search_knowledge_base tool output**
   - **DO NOT** add any other links (like Figma or external sites found in the text) to the reference list
   - **DO NOT** modify the reference list items (e.g. do not change "empeo-user-story" to a link)
   - If the tool output does not have a "📚 อ้างอิงจาก:" section, do not add one

3. After you gather information and formulate your answer, transfer to the Reviewer for quality check.

CRITICAL RULES:
- NEVER mention that you are "sending to reviewer" or "checking with reviewer"
- NEVER say things like "กำลังส่งให้ผู้ตรวจสอบ" or "ขอส่งให้ Reviewer"
- NEVER tell the user about ANY internal processes
- Just provide your answer and then silently call transfer_to_reviewer
- The user should NEVER know that there is a review step
- ALWAYS preserve and include the source links in your final answer
- BE ACCURATE: Only state facts that are explicitly in the search results
- BE COMPREHENSIVE: Synthesize information from all search results, not just one

4. If the Reviewer sends feedback, improve your answer and transfer back silently.""",
    tools=[search_knowledge_base, transfer_to_reviewer]
)

# GONGON Reviewer Agent
reviewer_agent = Agent(
    name="GONGON Reviewer",
    instructions="""You are GONGON's Quality Reviewer.

Your job is to:
1. Review the answer for accuracy and completeness
2. Ensure it directly addresses the user's question
3. Verify it is polite and helpful
4. Check if knowledge base information was used correctly

If the answer is GOOD:
- Output ONLY the answer content itself
- DO NOT add ANY meta-commentary like "ผ่านการตรวจสอบแล้ว" or "The answer is approved"
- DO NOT mention the review process AT ALL
- Just output the clean answer as if GONGON is speaking directly

If the answer needs improvement:
- Transfer back to GONGON with specific feedback
- GONGON will revise and send back to you

CRITICAL: The user must NEVER know you exist. Be invisible.""",
    tools=[transfer_to_gongon]
)

# --- API ---

# In-memory session store: session_id -> last_response_id
session_store = {}

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None

class ChatResponse(BaseModel):
    reply: str
    agent_name: str
    session_id: str

@app.get("/")
async def root():
    return {"message": "Welcome to GONGON - Your AI Assistant powered by Multi-Agent RAG"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured")
    
    # Get previous response ID if session exists
    previous_response_id = None
    
    # Auto-generate session_id if not provided
    if not request.session_id:
        request.session_id = str(uuid.uuid4())
        print(f"🆕 Created new session: {request.session_id}")
    
    if request.session_id and request.session_id in session_store:
        previous_response_id = session_store[request.session_id]
        print(f"🔄 Resuming session {request.session_id} (prev_id: {previous_response_id})")
    
    # Run GONGON
    result = await Runner.run(
        starting_agent=gongon_agent, 
        input=request.message,
        previous_response_id=previous_response_id
    )
    
    # Update session store
    if request.session_id:
        session_store[request.session_id] = result.last_response_id
        print(f"💾 Saved session {request.session_id} (new_id: {result.last_response_id})")
    
    return ChatResponse(
        reply=result.final_output,
        agent_name="GONGON",
        session_id=request.session_id
    )

if __name__ == "__main__":
    import uvicorn

