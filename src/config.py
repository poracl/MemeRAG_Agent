import os
from dotenv import load_dotenv

load_dotenv()

# OpenRouter API
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Embedding Model
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-large")
EMBEDDING_DIMENSIONS = 3072  # text-embedding-3-large dimensions

# LLM Model
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")

# Qdrant Configuration
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

# Collection Settings
DEFAULT_COLLECTION_NAME = "rag_documents"
