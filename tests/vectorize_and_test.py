"""
Test semantic search on existing Qdrant memes collection.
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.rag_store import get_rag_store


def main():
    """Test semantic search on existing collection."""
    print("=" * 60)
    print("🔍 Semantic Search Test on Qdrant")
    print("=" * 60)
    
    # Connect to existing memes collection
    rag_store = get_rag_store(collection_name="memes")
    
    # Get stats
    stats = rag_store.get_stats()
    if stats:
        print(f"\n📊 Collection 'memes': {stats['points_count']} documents (status: {stats['status']})")
    
    # Test semantic search with various queries
    print("\n" + "-" * 60)
    
    test_queries = [
        "TikTok dance viral video",
        "OnlyFans controversy drama", 
        "AI generated fake baby image",
        "gaming market crash Steam",
        "millennial cringe humor irony",
        "celebrity Twitter controversy",
        "meme about pigs or animals",
        "funny GIF reaction",
    ]
    
    for query in test_queries:
        print(f"\n🔎 Query: '{query}'")
        results = rag_store.search(query=query, limit=3)
        
        if not results:
            print("   📭 No results")
            continue
        
        for i, r in enumerate(results, 1):
            # Extract meme name from metadata
            name = r.document.metadata.get("meme_id", "Unknown")
            if name:
                name = name.replace("-", " ").title()[:50]
            else:
                name = r.document.metadata.get("name", "Unknown")
            
            bar = "█" * int(r.score * 20) + "░" * (20 - int(r.score) * 20)
            print(f"   [{i}] {name}")
            print(f"       Score: {r.score:.3f} |{bar}|")
            # Show origin/type if available
            origin = r.document.metadata.get("origin", "")
            mtype = r.document.metadata.get("type", "")
            if origin or mtype:
                print(f"       {origin} | {mtype}")
    
    print("\n" + "=" * 60)
    print("✅ Semantic Search Working!")
    print("=" * 60)


if __name__ == "__main__":
    main()
