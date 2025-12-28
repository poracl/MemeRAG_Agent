"""
Example: Running the RAG Agent with Qdrant.

Prerequisites:
1. Start Qdrant: docker-compose up -d
2. Copy .env.example to .env and add your OPENROUTER_API_KEY
3. Install dependencies: pip install -r requirements.txt
4. Run this script: python examples/run_agent.py
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.rag_store import get_rag_store, Document
from agent.graph import RAGAgent


def populate_knowledge_base():
    """Add sample documents to the knowledge base."""
    print("📚 Populating knowledge base...")
    
    rag_store = get_rag_store()
    
    # Sample documents about AI and ML
    documents = [
        Document(
            content="Machine Learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and use it to learn for themselves.",
            metadata={"source": "ml_intro", "category": "basics"}
        ),
        Document(
            content="RAG (Retrieval-Augmented Generation) is a technique that enhances LLM responses by retrieving relevant information from a knowledge base before generating answers. This combines the power of semantic search with generative AI.",
            metadata={"source": "rag_overview", "category": "techniques"}
        ),
        Document(
            content="Vector databases like Qdrant store data as high-dimensional vectors, enabling semantic similarity search. They are essential for RAG systems, recommendation engines, and image search applications.",
            metadata={"source": "vector_db_intro", "category": "databases"}
        ),
        Document(
            content="LangGraph is a framework for building stateful, multi-actor applications with LLMs. It extends LangChain to support cyclic graphs, enabling complex agent workflows with memory and tool calling.",
            metadata={"source": "langgraph_docs", "category": "frameworks"}
        ),
        Document(
            content="OpenRouter provides a unified API to access multiple LLM providers including OpenAI, Anthropic, and open-source models. It simplifies model switching and provides consistent pricing.",
            metadata={"source": "openrouter_info", "category": "apis"}
        ),
    ]
    
    ids = rag_store.add_documents(documents)
    print(f"✅ Added {len(ids)} documents to knowledge base")
    
    # Show stats
    stats = rag_store.get_stats()
    print(f"📊 Knowledge base stats: {stats['points_count']} documents stored")


def test_search():
    """Test semantic search functionality."""
    print("\n🔍 Testing semantic search...")
    
    rag_store = get_rag_store()
    
    queries = [
        "What is RAG and how does it work?",
        "How do vector databases work?",
        "Tell me about LangGraph"
    ]
    
    for query in queries:
        print(f"\nQuery: '{query}'")
        results = rag_store.search(query, limit=2)
        for i, result in enumerate(results, 1):
            print(f"  [{i}] Score: {result.score:.3f}")
            print(f"      {result.document.content[:100]}...")


def run_agent_demo():
    """Run interactive agent demo."""
    print("\n🤖 Starting RAG Agent Demo...")
    print("=" * 50)
    
    agent = RAGAgent()
    
    # Demo conversations
    demo_questions = [
        "What information do you have about vector databases?",
        "How can I use LangGraph with RAG?",
        "Summarize what you know about machine learning"
    ]
    
    for question in demo_questions:
        print(f"\n👤 User: {question}")
        response = agent.chat(question)
        print(f"\n🤖 Agent: {response}")
        print("-" * 50)


def interactive_mode():
    """Run agent in interactive mode."""
    print("\n💬 Interactive Mode (type 'quit' to exit)")
    print("=" * 50)
    
    agent = RAGAgent()
    
    while True:
        user_input = input("\n👤 You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not user_input:
            continue
        
        response = agent.chat(user_input)
        print(f"\n🤖 Agent: {response}")


def main():
    """Main entry point."""
    print("=" * 50)
    print("🚀 Qdrant RAG Agent Example")
    print("=" * 50)
    
    # Step 1: Populate knowledge base
    populate_knowledge_base()
    
    # Step 2: Test search
    test_search()
    
    # Step 3: Run agent demo
    run_agent_demo()
    
    # Step 4: Optional interactive mode
    print("\n" + "=" * 50)
    response = input("Start interactive mode? (y/n): ").strip().lower()
    if response == 'y':
        interactive_mode()


if __name__ == "__main__":
    main()
