"""
Test script for loading memes into RAG and searching.

Usage:
    python examples/test_meme_rag.py
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.meme_loader import MemeRAGLoader


def main():
    """Test meme RAG loading and search."""
    print("=" * 50)
    print("🚀 Meme RAG Integration Test")
    print("=" * 50)
    
    meme_data_dir = project_root / "meme_data"
    
    # Initialize loader
    loader = MemeRAGLoader(meme_data_dir=str(meme_data_dir))
    
    # Load all memes (analyze images if missing)
    print("\n📥 Loading memes into Qdrant...")
    ids = loader.load_all_memes(analyze_images=True)
    
    if not ids:
        print("No memes loaded!")
        return
    
    # Test semantic search
    print("\n" + "=" * 50)
    print("🔍 Testing Semantic Search")
    print("=" * 50)
    
    test_queries = [
        "basketball player meme",
        "AI generated image photoshop",
        "viral TikTok trend 2025",
        "six seven"
    ]
    
    for query in test_queries:
        print(f"\n🔎 Query: '{query}'")
        results = loader.search_memes(query, limit=2)
        
        if not results:
            print("   No results found")
            continue
        
        for i, r in enumerate(results, 1):
            print(f"   [{i}] {r['name']} (score: {r['score']:.3f})")
            print(f"       {r['content_preview'][:100]}...")
    
    print("\n" + "=" * 50)
    print("✅ RAG Integration Complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()
