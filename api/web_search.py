"""
Web interface for semantic meme search with LLM processing.
FastAPI backend + HTML frontend + Gemini RAG.

Usage:
    python web_search.py
    Open: http://localhost:8000
"""
import sys
from pathlib import Path
from typing import List, Optional

# Add project root
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import httpx
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.rag_store import get_rag_store
from src.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, LLM_MODEL

app = FastAPI(title="Meme Semantic Search + RAG", version="2.0")

# RAG store connection
rag_store = None

def get_store():
    global rag_store
    if rag_store is None:
        rag_store = get_rag_store(collection_name="memes")
    return rag_store


class SearchResult(BaseModel):
    name: str
    meme_id: str = ""
    score: float
    origin: str = ""
    type: str = ""
    year: str = ""
    url: str = ""
    image_url: str = ""
    content_preview: str = ""


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total: int
    llm_response: Optional[str] = None
    model_used: str = ""


def call_llm(query: str, context: str) -> str:
    """Call LLM to generate response based on retrieved memes."""
    system_prompt = """You are an expert on internet memes and viral content.
Based on the provided context from the meme database, answer the user's question.
Be informative and comprehensive. If no relevant memes are found, say so.
Use emojis for visual appeal. Always respond in the SAME LANGUAGE as the user's query.
If the query is in English, respond in English. If in Russian, respond in Russian."""

    user_prompt = f"""User query: {query}

Found memes from database:
{context}

Provide a comprehensive overview of the found memes, explain their origin, meaning and cultural significance. 
Be detailed and informative."""

    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "Meme RAG Search"
                },
                json={
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "max_tokens": 2000,
                    "temperature": 0.7
                }
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"⚠️ LLM Error: {str(e)}"


@app.get("/api/search")
async def search(
    q: str = Query(..., min_length=1), 
    limit: int = Query(10, ge=1, le=50),
    use_llm: bool = Query(True)
) -> SearchResponse:
    """Semantic search with optional LLM processing."""
    store = get_store()
    results = store.search(query=q, limit=limit)
    
    search_results = []
    context_parts = []
    
    for i, r in enumerate(results, 1):
        meta = r.document.metadata
        meme_id = meta.get("meme_id", "")
        name = meme_id.replace("-", " ").title() if meme_id else meta.get("name", "Unknown")
        
        search_results.append(SearchResult(
            name=name,
            meme_id=meme_id or "",
            score=round(r.score, 4),
            origin=meta.get("origin") or "",
            type=meta.get("type") or "",
            year=meta.get("year") or "",
            url=meta.get("url") or "",
            image_url=meta.get("image_url") or "",
            content_preview=r.document.content[:400] + "..." if len(r.document.content) > 400 else r.document.content
        ))
        
        # Build context for LLM
        context_parts.append(f"""
---
Meme #{i}: {name}
Relevance: {r.score:.1%}
Source: {meta.get('origin', 'Unknown')} | Type: {meta.get('type', '')} | Year: {meta.get('year', '')}
Description: {r.document.content[:500]}
---""")
    
    # Call LLM if enabled
    llm_response = None
    if use_llm and search_results:
        context = "\n".join(context_parts)
        llm_response = call_llm(q, context)
    
    return SearchResponse(
        query=q, 
        results=search_results, 
        total=len(search_results),
        llm_response=llm_response,
        model_used=LLM_MODEL if use_llm else ""
    )


@app.get("/api/stats")
async def stats():
    """Get collection stats."""
    store = get_store()
    info = store.get_stats()
    return {**(info or {}), "llm_model": LLM_MODEL}


@app.get("/api/meme/{meme_id}")
async def get_meme(meme_id: str):
    """Get full meme data by ID for detailed work with specific entity."""
    import json
    meme_data_dir = project_root / "meme_data"
    
    # Try to find the JSON file
    json_path = meme_data_dir / f"{meme_id}.json"
    
    if not json_path.exists():
        return {"error": f"Meme '{meme_id}' not found", "available": False}
    
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "available": True,
            "meme_id": meme_id,
            "data": data
        }
    except Exception as e:
        return {"error": str(e), "available": False}


@app.get("/api/memes")
async def list_memes():
    """List all available meme IDs."""
    meme_data_dir = project_root / "meme_data"
    memes = []
    
    for json_path in meme_data_dir.glob("*.json"):
        if json_path.stem != "registry":
            memes.append({
                "id": json_path.stem,
                "file": json_path.name
            })
    
    return {"total": len(memes), "memes": memes}


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🔍 Meme RAG Search</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0f0f1a;
            --bg-secondary: #1a1a2e;
            --bg-card: #16213e;
            --accent: #e94560;
            --accent-hover: #ff6b81;
            --accent-blue: #4a9eff;
            --text-primary: #eaeaea;
            --text-secondary: #a0a0b0;
            --border: #2a2a4a;
            --success: #4ade80;
        }
        
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            line-height: 1.6;
        }
        
        .container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
        
        header { text-align: center; margin-bottom: 2rem; }
        
        h1 {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(135deg, var(--accent), #ff9a9e, var(--accent-blue));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        
        .subtitle { color: var(--text-secondary); font-size: 1.1rem; }
        
        .stats-bar {
            display: flex;
            gap: 1rem;
            justify-content: center;
            margin-top: 1rem;
            flex-wrap: wrap;
        }
        
        .stat {
            background: var(--bg-secondary);
            padding: 0.5rem 1rem;
            border-radius: 20px;
            font-size: 0.85rem;
            border: 1px solid var(--border);
        }
        
        .stat-value { color: var(--success); font-weight: 600; }
        .stat-model { color: var(--accent-blue); }
        
        .search-box {
            background: var(--bg-secondary);
            padding: 1.5rem;
            border-radius: 16px;
            border: 1px solid var(--border);
            margin-bottom: 2rem;
        }
        
        .search-form { display: flex; gap: 1rem; flex-wrap: wrap; }
        
        input[type="text"] {
            flex: 1;
            min-width: 300px;
            padding: 1rem 1.5rem;
            font-size: 1.1rem;
            border: 2px solid var(--border);
            border-radius: 12px;
            background: var(--bg-primary);
            color: var(--text-primary);
            outline: none;
            transition: all 0.3s;
        }
        
        input[type="text"]:focus {
            border-color: var(--accent);
            box-shadow: 0 0 20px rgba(233, 69, 96, 0.2);
        }
        
        input::placeholder { color: var(--text-secondary); }
        
        button {
            padding: 1rem 2rem;
            font-size: 1.1rem;
            font-weight: 600;
            background: linear-gradient(135deg, var(--accent), #ff6b81);
            color: white;
            border: none;
            border-radius: 12px;
            cursor: pointer;
            transition: all 0.3s;
        }
        
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 30px rgba(233, 69, 96, 0.3);
        }
        
        button:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
        
        .options {
            display: flex;
            gap: 1rem;
            margin-top: 1rem;
            align-items: center;
        }
        
        .checkbox-label {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            cursor: pointer;
            color: var(--text-secondary);
        }
        
        .checkbox-label input { width: 18px; height: 18px; accent-color: var(--accent); }
        
        .example-queries {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            justify-content: center;
            margin-top: 1rem;
        }
        
        .example-query {
            padding: 0.5rem 1rem;
            background: var(--bg-primary);
            border: 1px solid var(--border);
            border-radius: 20px;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.2s;
            font-size: 0.9rem;
        }
        
        .example-query:hover { border-color: var(--accent); color: var(--accent); }
        
        /* LLM Response Box */
        .llm-response {
            background: linear-gradient(135deg, rgba(74, 158, 255, 0.1), rgba(233, 69, 96, 0.1));
            border: 1px solid var(--accent-blue);
            border-radius: 16px;
            padding: 1.5rem;
            margin-bottom: 2rem;
            position: relative;
        }
        
        .llm-header {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 1rem;
            color: var(--accent-blue);
            font-weight: 600;
        }
        
        .llm-content {
            color: var(--text-primary);
            line-height: 1.8;
            white-space: pre-wrap;
        }
        
        .llm-model {
            position: absolute;
            top: 1rem;
            right: 1rem;
            font-size: 0.75rem;
            color: var(--text-secondary);
            background: var(--bg-primary);
            padding: 0.25rem 0.75rem;
            border-radius: 12px;
        }
        
        /* Results */
        .results-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1rem;
        }
        
        .results-count { color: var(--text-secondary); }
        
        .results-grid { display: grid; gap: 1rem; }
        
        .result-card {
            background: var(--bg-card);
            border-radius: 16px;
            border: 1px solid var(--border);
            overflow: hidden;
            transition: all 0.3s;
        }
        
        .result-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
            border-color: var(--accent);
        }
        
        .card-header {
            display: flex;
            gap: 1rem;
            padding: 1.25rem;
            background: var(--bg-secondary);
            position: relative;
        }
        
        .card-image {
            width: 80px;
            height: 80px;
            border-radius: 10px;
            object-fit: cover;
            background: var(--bg-primary);
            flex-shrink: 0;
        }
        
        .card-title-area { flex: 1; }
        
        .card-title { font-size: 1.1rem; font-weight: 600; margin-bottom: 0.5rem; }
        .card-title a { color: var(--text-primary); text-decoration: none; }
        .card-title a:hover { color: var(--accent); }
        
        .card-meta { display: flex; flex-wrap: wrap; gap: 0.5rem; }
        
        .tag {
            padding: 0.2rem 0.6rem;
            background: var(--bg-primary);
            border-radius: 15px;
            font-size: 0.75rem;
            color: var(--text-secondary);
        }
        
        .tag.origin { background: rgba(233, 69, 96, 0.2); color: var(--accent); }
        
        .score-badge {
            position: absolute;
            top: 1rem;
            right: 1rem;
            background: linear-gradient(135deg, var(--accent), #ff6b81);
            padding: 0.4rem 0.8rem;
            border-radius: 15px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        
        .card-body { padding: 1rem 1.25rem; }
        
        .score-bar {
            height: 4px;
            background: var(--bg-primary);
            border-radius: 2px;
            margin-bottom: 0.75rem;
            overflow: hidden;
        }
        
        .score-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--accent), #ff6b81);
            border-radius: 2px;
        }
        
        .content-preview {
            color: var(--text-secondary);
            font-size: 0.9rem;
            line-height: 1.6;
            max-height: 100px;
            overflow: hidden;
        }
        
        .loading {
            text-align: center;
            padding: 3rem;
            color: var(--text-secondary);
        }
        
        .loading-spinner {
            width: 40px;
            height: 40px;
            border: 3px solid var(--border);
            border-top-color: var(--accent);
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 1rem;
        }
        
        @keyframes spin { to { transform: rotate(360deg); } }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .no-results {
            text-align: center;
            padding: 3rem 2rem;
            background: var(--bg-secondary);
            border-radius: 16px;
            border: 1px dashed var(--border);
        }
        
        .no-results-icon { font-size: 3rem; margin-bottom: 1rem; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🔍 Meme RAG Search</h1>
            <p class="subtitle">Semantic search + AI analysis powered by Gemini</p>
            <div class="stats-bar" id="stats"></div>
        </header>
        
        <div class="search-box">
            <form class="search-form" onsubmit="search(event)">
                <input type="text" id="query" placeholder="Describe what you're looking for..." autocomplete="off">
                <button type="submit" id="searchBtn">🔍 Search</button>
            </form>
            <div class="options">
                <label class="checkbox-label">
                    <input type="checkbox" id="useLlm" checked>
                    🤖 Use AI for analysis
                </label>
            </div>
            <div class="example-queries">
                <span class="example-query" onclick="searchExample(this)">TikTok dance trend</span>
                <span class="example-query" onclick="searchExample(this)">AI generated images</span>
                <span class="example-query" onclick="searchExample(this)">OnlyFans controversy</span>
                <span class="example-query" onclick="searchExample(this)">gaming market crash</span>
                <span class="example-query" onclick="searchExample(this)">millennial memes</span>
                <span class="example-query" onclick="searchExample(this)">celebrity drama</span>
            </div>
        </div>
        
        <div id="llmResponse"></div>
        <div id="results"></div>
    </div>
    
    <script>
        async function loadStats() {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();
                document.getElementById('stats').innerHTML = `
                    <div class="stat">📊 Documents: <span class="stat-value">${data.points_count}</span></div>
                    <div class="stat">💚 Status: <span class="stat-value">${data.status}</span></div>
                    <div class="stat">🤖 Model: <span class="stat-model">${data.llm_model}</span></div>
                `;
            } catch (e) { console.error('Failed to load stats:', e); }
        }
        loadStats();
        
        function searchExample(el) {
            document.getElementById('query').value = el.textContent;
            search(new Event('submit'));
        }
        
        async function search(e) {
            e.preventDefault();
            const query = document.getElementById('query').value.trim();
            if (!query) return;
            
            const useLlm = document.getElementById('useLlm').checked;
            const btn = document.getElementById('searchBtn');
            const resultsDiv = document.getElementById('results');
            const llmDiv = document.getElementById('llmResponse');
            
            btn.disabled = true;
            btn.textContent = useLlm ? '🤖 AI Processing...' : 'Searching...';
            llmDiv.innerHTML = '';
            resultsDiv.innerHTML = `
                <div class="loading">
                    <div class="loading-spinner"></div>
                    <p>${useLlm ? 'Search + AI analysis...' : 'Semantic search...'}</p>
                </div>
            `;
            
            try {
                const res = await fetch(`/api/search?q=${encodeURIComponent(query)}&limit=10&use_llm=${useLlm}`);
                const data = await res.json();
                
                // Show LLM response if available
                if (data.llm_response) {
                    llmDiv.innerHTML = `
                        <div class="llm-response" style="animation: fadeIn 0.5s ease-out">
                            <div class="llm-header">🤖 AI Analysis</div>
                            <div class="llm-content">${data.llm_response}</div>
                            <div class="llm-model">${data.model_used}</div>
                        </div>
                    `;
                }
                
                if (data.results.length === 0) {
                    resultsDiv.innerHTML = `
                        <div class="no-results">
                            <div class="no-results-icon">🔍</div>
                            <h3>No results found</h3>
                            <p>Try different keywords</p>
                        </div>
                    `;
                    return;
                }
                
                resultsDiv.innerHTML = `
                    <div class="results-header">
                        <h2>📋 Found Memes</h2>
                        <span class="results-count">${data.total} results for "${data.query}"</span>
                    </div>
                    <div class="results-grid">
                        ${data.results.map((r, i) => `
                            <div class="result-card" style="animation: fadeIn 0.3s ease-out ${i * 0.05}s both">
                                <div class="card-header">
                                    <img class="card-image" src="${r.image_url || 'https://via.placeholder.com/80?text=No+Img'}" 
                                         onerror="this.src='https://via.placeholder.com/80?text=No+Img'" alt="${r.name}">
                                    <div class="card-title-area">
                                        <h3 class="card-title">
                                            ${r.url ? `<a href="${r.url}" target="_blank">${r.name}</a>` : r.name}
                                        </h3>
                                        <div class="card-meta">
                                            ${r.origin ? `<span class="tag origin">${r.origin}</span>` : ''}
                                            ${r.type ? `<span class="tag">${r.type}</span>` : ''}
                                            ${r.year ? `<span class="tag">${r.year}</span>` : ''}
                                        </div>
                                    </div>
                                    <div class="score-badge">${(r.score * 100).toFixed(1)}%</div>
                                </div>
                                <div class="card-body">
                                    <div class="score-bar"><div class="score-fill" style="width: ${r.score * 100}%"></div></div>
                                    <p class="content-preview">${r.content_preview}</p>
                                </div>
                            </div>
                        `).join('')}
                    </div>
                `;
            } catch (err) {
                resultsDiv.innerHTML = `
                    <div class="no-results">
                        <div class="no-results-icon">❌</div>
                        <h3>Error</h3>
                        <p>${err.message}</p>
                    </div>
                `;
            } finally {
                btn.disabled = false;
                btn.textContent = '🔍 Search';
            }
        }
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_TEMPLATE


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 50)
    print("🚀 Meme RAG Search (Semantic + Gemini AI)")
    print("=" * 50)
    print(f"\n🤖 LLM Model: {LLM_MODEL}")
    print("📍 Open in browser: http://localhost:8000")
    print("📡 API: http://localhost:8000/api/search?q=query")
    print("\nPress Ctrl+C to stop\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
