"""
Embedding Accuracy Benchmark
Tests how well the embedding model retrieves correct memes for known queries.

Metrics:
- Hit@1: Was the correct meme the top result?
- Hit@3: Was the correct meme in top 3 results?
- MRR: Mean Reciprocal Rank (higher = better)
- Average Score: Semantic similarity score for correct matches

Usage:
    python test_embeddings.py
"""
import sys
from pathlib import Path
from typing import List, Tuple
from dataclasses import dataclass

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.rag_store import get_rag_store
from src.config import EMBEDDING_MODEL


@dataclass
class BenchmarkResult:
    query: str
    expected_id: str
    found_rank: int  # 0 = not found, 1 = first, etc.
    found_score: float
    top_results: List[Tuple[str, float]]  # (meme_id, score)


# Test cases: (query, expected_meme_id)
# These should match meme IDs in the database
TEST_CASES = [
    # Direct matches
    ("AI generated baby video laughing", "ai-baby-holding-laugh"),
    ("TikTok dance trend viral", "jon-hamm-dancing-in-the-club-scene-turn-the-lights-off-trend"),
    ("pig with buzz cut haircut", "fade-pig-buzz-cut-pig"),
    ("OnlyFans scandal controversy", "anattraction-addictedtoana-onlyfans"),
    ("millennial humor cringe smile", "millennial-smirk"),
    ("gaming knife market crash", "counter-strike-2-knife-market-crash"),
    ("Jonah Hill GIF reaction", "i-guess-bro-jonah-hill-gif"),
    ("crying slang internet", "im-crine"),
    
    # Semantic / conceptual queries
    ("cute baby covering mouth meme 2025", "ai-baby-holding-laugh"),
    ("steam economy collapse", "counter-strike-2-knife-market-crash"),
    ("fitness influencer onlyfans drama", "anattraction-addictedtoana-onlyfans"),
    ("what is brainrot meme culture", "ai-baby-holding-laugh"),
    
    # Harder queries (natural language)
    ("tell me about that meme with baby holding laugh", "ai-baby-holding-laugh"),
    ("meme where pig has a fade", "fade-pig-buzz-cut-pig"),
    ("what is that dance trend from 2025 tiktok", "jon-hamm-dancing-in-the-club-scene-turn-the-lights-off-trend"),
]


def run_benchmark(limit: int = 10) -> List[BenchmarkResult]:
    """Run benchmark and collect results."""
    store = get_rag_store(collection_name="memes")
    results = []
    
    print(f"\n🔬 Running Embedding Benchmark")
    print(f"📊 Model: {EMBEDDING_MODEL}")
    print(f"📋 Test cases: {len(TEST_CASES)}")
    print("=" * 70)
    
    for query, expected_id in TEST_CASES:
        search_results = store.search(query=query, limit=limit)
        
        # Find rank of expected result
        found_rank = 0
        found_score = 0.0
        top_results = []
        
        for i, r in enumerate(search_results, 1):
            meme_id = r.document.metadata.get("meme_id", "")
            score = r.score
            top_results.append((meme_id, score))
            
            if meme_id == expected_id:
                found_rank = i
                found_score = score
        
        results.append(BenchmarkResult(
            query=query,
            expected_id=expected_id,
            found_rank=found_rank,
            found_score=found_score,
            top_results=top_results[:5]
        ))
        
        # Print result
        status = "✅" if found_rank == 1 else ("🟡" if found_rank <= 3 else "❌")
        print(f"\n{status} Query: \"{query[:50]}...\"" if len(query) > 50 else f"\n{status} Query: \"{query}\"")
        print(f"   Expected: {expected_id}")
        
        if found_rank > 0:
            print(f"   Found at rank: #{found_rank} (score: {found_score:.3f})")
        else:
            print(f"   ❌ NOT FOUND in top {limit}")
            
        # Show what was found instead
        if found_rank != 1 and top_results:
            top_id, top_score = top_results[0]
            print(f"   Top result: {top_id} (score: {top_score:.3f})")
    
    return results


def calculate_metrics(results: List[BenchmarkResult]) -> dict:
    """Calculate benchmark metrics."""
    n = len(results)
    
    hit_at_1 = sum(1 for r in results if r.found_rank == 1) / n
    hit_at_3 = sum(1 for r in results if 1 <= r.found_rank <= 3) / n
    hit_at_5 = sum(1 for r in results if 1 <= r.found_rank <= 5) / n
    
    # MRR: Mean Reciprocal Rank
    mrr = sum(1/r.found_rank for r in results if r.found_rank > 0) / n
    
    # Average score for found items
    found_results = [r for r in results if r.found_rank > 0]
    avg_score = sum(r.found_score for r in found_results) / len(found_results) if found_results else 0
    
    return {
        "total_tests": n,
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "hit_at_5": hit_at_5,
        "mrr": mrr,
        "avg_score": avg_score,
        "found_count": len(found_results),
        "not_found": n - len(found_results)
    }


def print_summary(metrics: dict):
    """Print summary of benchmark results."""
    print("\n" + "=" * 70)
    print("📊 BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"\n🎯 Model: {EMBEDDING_MODEL}")
    print(f"📋 Total tests: {metrics['total_tests']}")
    print(f"\n📈 METRICS:")
    print(f"   Hit@1:  {metrics['hit_at_1']:.1%}  (correct as #1 result)")
    print(f"   Hit@3:  {metrics['hit_at_3']:.1%}  (correct in top 3)")
    print(f"   Hit@5:  {metrics['hit_at_5']:.1%}  (correct in top 5)")
    print(f"   MRR:    {metrics['mrr']:.3f}  (Mean Reciprocal Rank)")
    print(f"   Avg Score: {metrics['avg_score']:.3f}")
    print(f"\n✅ Found: {metrics['found_count']}")
    print(f"❌ Not found: {metrics['not_found']}")
    
    # Quality assessment
    if metrics['hit_at_1'] >= 0.8:
        quality = "🏆 EXCELLENT"
    elif metrics['hit_at_1'] >= 0.6:
        quality = "👍 GOOD"
    elif metrics['hit_at_1'] >= 0.4:
        quality = "⚠️ FAIR"
    else:
        quality = "❌ NEEDS IMPROVEMENT"
    
    print(f"\n📊 Quality: {quality}")
    print("=" * 70)


if __name__ == "__main__":
    results = run_benchmark(limit=10)
    metrics = calculate_metrics(results)
    print_summary(metrics)
