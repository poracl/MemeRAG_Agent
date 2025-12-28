# 🧠 Meme RAG Agent

A semantic search and conversational RAG (Retrieval-Augmented Generation) agent for meme knowledge, powered by **Qdrant** vector database and **LangGraph**.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Qdrant-Vector%20DB-red.svg" alt="Qdrant">
  <img src="https://img.shields.io/badge/LangGraph-Agent-green.svg" alt="LangGraph">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
</p>

## 🎯 What is this?

This project lets you:
- **Scrape** meme data from KnowYourMeme.com (with images)
- **Analyze** meme images using Vision-Language Models
- **Store** memes as semantic vectors in Qdrant
- **Search** memes using natural language queries
- **Chat** with a RAG agent that knows about memes

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph Collection["📥 Data Collection"]
        KYM[KnowYourMeme.com] --> Scraper[Meme Scraper]
        Scraper --> JSON[(meme_data/*.json)]
        Scraper --> Images[(images/)]
    end
    
    subgraph Processing["⚙️ Processing"]
        JSON --> Loader[Meme Loader]
        Images --> Vision[Vision Service]
        Vision -->|image description| Loader
        Loader --> Embeddings[Embedding Service]
    end
    
    subgraph Storage["💾 Vector Storage"]
        Embeddings -->|3072-dim vectors| Qdrant[(Qdrant DB)]
    end
    
    subgraph Agent["🤖 RAG Agent"]
        Qdrant --> RAGStore[RAG Store]
        RAGStore --> Tools[Search Tools]
        Tools --> Graph[LangGraph Agent]
        LLM[OpenRouter LLM] --> Graph
    end
    
    User((User)) <--> Graph
```

## 📁 Project Structure

```
meme-rag-agent/
├── src/                        # Core library
│   ├── config.py               # Environment configuration
│   ├── embedding_service.py    # OpenRouter embeddings API
│   ├── qdrant_manager.py       # Qdrant client wrapper
│   ├── rag_store.py            # High-level RAG interface
│   ├── meme_loader.py          # Load memes into Qdrant
│   └── vision_service.py       # VLM image analysis
├── scraper/
│   └── meme_scraper.py         # KnowYourMeme parser
├── agent/
│   ├── graph.py                # LangGraph RAG agent
│   └── tools.py                # Agent tools (search, add, stats)
├── api/
│   └── web_search.py           # FastAPI web interface + RAG search
├── scripts/
│   ├── scrape_50.py            # Scrape 50 memes
│   └── scrape_500.py           # Bulk scraping script
├── tests/
│   ├── test_embeddings.py      # Embedding accuracy benchmark
│   ├── test_structured.py      # Structured data tests
│   └── vectorize_and_test.py   # Vectorization tests
├── examples/
│   ├── run_agent.py            # Full demo with interactive mode
│   ├── test_scraper.py         # Scraper test
│   ├── test_meme_rag.py        # RAG test
│   └── test_vision.py          # Vision service test
├── doc/
│   └── architecture.md         # Detailed architecture docs
├── docker-compose.yml          # Qdrant container
├── requirements.txt            # Python dependencies
└── .env.example                # Environment template
```

## 🚀 Quick Start

### 1. Start Qdrant

```bash
docker-compose up -d
```

Verify at: http://localhost:6333/dashboard

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your OPENROUTER_API_KEY
```

Get your API key at: https://openrouter.ai/keys

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Scrape Some Memes

```bash
python examples/test_scraper.py
```

This will scrape 3 memes for testing. For more:

```python
from scraper.meme_scraper import KnowYourMemeScraper

with KnowYourMemeScraper() as scraper:
    scraper.scrape_memes(count=50, download_images=True)
```

### 5. Load into Qdrant

```python
from src.meme_loader import get_meme_loader

loader = get_meme_loader()
loader.load_all_memes(analyze_images=True)  # Uses Vision model for images
```

### 6. Search Memes

```python
from src.rag_store import get_rag_store

store = get_rag_store(collection_name="memes")
results = store.search("crying laughing emoji meme", limit=5)

for r in results:
    print(f"{r.score:.3f}: {r.document.metadata['name']}")
```

### 7. Chat with Agent

```bash
python examples/run_agent.py
```

Or programmatically:

```python
from agent.graph import RAGAgent

agent = RAGAgent()
response = agent.chat("What memes are about AI or robots?")
print(response)
```

## 📖 Usage Examples

### RAG Store API

```python
from src.rag_store import get_rag_store, Document

store = get_rag_store()

# Add documents
store.add_texts([
    "Doge is a meme featuring a Shiba Inu dog",
    "Pepe the Frog originated from a comic called Boy's Club"
])

# Search with metadata filter
results = store.search(
    query="dog meme",
    limit=5,
    filter_metadata={"year": "2013"}
)

# Get stats
stats = store.get_stats()
print(f"Documents: {stats['points_count']}")
```

### Vision Analysis

```python
from src.vision_service import get_vision_service

vision = get_vision_service()
result = vision.analyze_meme("./meme_data/images/doge/main.jpg")
print(result["image_description"])
```

### Embedding Service

```python
from src.embedding_service import get_embedding_service

embeddings = get_embedding_service()
vector = embeddings.embed("What is the meaning of this meme?")
# Returns 3072-dimensional vector
```

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | - | **Required.** Your OpenRouter API key |
| `QDRANT_HOST` | `localhost` | Qdrant server host |
| `QDRANT_PORT` | `6333` | Qdrant REST API port |
| `EMBEDDING_MODEL` | `openai/text-embedding-3-large` | Embedding model via OpenRouter |
| `LLM_MODEL` | `openai/gpt-4o-mini` | LLM for the agent |

## 🧪 Testing

Run embedding accuracy benchmark:

```bash
python test_embeddings.py
```

This tests retrieval quality with metrics:
- **Hit@1** - Correct result as #1
- **Hit@3** - Correct result in top 3
- **MRR** - Mean Reciprocal Rank

## 🔧 Extending

### Adding New Data Sources

Implement the base pattern:

```python
class MemeSource:
    def get_memes(self, count: int) -> List[dict]:
        """Return list of meme data dicts."""
        pass
```

Potential sources to add:
- Reddit API (`praw`) - r/memes, r/dankmemes
- Imgflip API - Popular meme templates
- Tenor/Giphy - GIF memes

### Using Different Embeddings

Modify `src/embedding_service.py` to support:
- OpenAI directly
- Ollama (local models)
- HuggingFace Inference API

## 📊 Data Schema

Each meme is stored with:

```json
{
  "id": "doge",
  "name": "Doge",
  "url": "https://knowyourmeme.com/memes/doge",
  "year": "2013",
  "origin": "Tumblr",
  "type": "image macro",
  "about": "Doge is a slang term for dog...",
  "origin_description": "The original photo was posted...",
  "spread": "The meme spread to Reddit...",
  "image_description": "A Shiba Inu dog with...",
  "tags": ["dog", "shiba inu", "comic sans"],
  "local_image_path": "./meme_data/images/doge/main.jpg"
}
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## 📄 License

MIT License - see [LICENSE](LICENSE)

## 🙏 Acknowledgments

- [Qdrant](https://qdrant.tech/) - Vector database
- [LangGraph](https://github.com/langchain-ai/langgraph) - Agent framework
- [OpenRouter](https://openrouter.ai/) - LLM API gateway
- [KnowYourMeme](https://knowyourmeme.com/) - Meme data source
