"""
retriever.py — Hybrid search from Qdrant (dense + keyword) with RRF fusion.

Search strategy:
  1. Dense (semantic) search — embed the question, find top-K by vector similarity
  2. Keyword (sparse) search — full-text match on question text field
  3. Merge via Reciprocal Rank Fusion (RRF) for best-of-both ranking

Returns top-N candidates for reranking.
"""

import os
import sys
from collections import defaultdict
from qdrant_client.models import Filter, FieldCondition, MatchText, MatchValue

# Add parent dir for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import embedder
import qdrant_helper


DENSE_TOP_K   = 10   # semantic search results
KEYWORD_TOP_K = 10   # keyword search results
FINAL_TOP_K   = 10   # merged results after RRF
RRF_K         = 60   # RRF constant (standard default)

# Filter to exclude placeholder points from retrieval
_EXCLUDE_PLACEHOLDER = Filter(
    must_not=[
        FieldCondition(key="metadata.is_placeholder", match=MatchValue(value=True))
    ]
)


def _dense_search(query_vector: list, top_k: int = DENSE_TOP_K) -> list:
    """
    Semantic vector similarity search.
    Returns list of {id, score, payload}.
    """
    try:
        results = qdrant_helper.search_similar(
            query_vector, top_k=top_k, query_filter=_EXCLUDE_PLACEHOLDER
        )
        return [
            {
                "id": str(r.id),
                "score": r.score,
                "payload": r.payload or {},
            }
            for r in results
        ]
    except Exception as e:
        print(f"[RETRIEVER] Dense search error: {e}")
        return []


def _keyword_search(query_text: str, top_k: int = KEYWORD_TOP_K) -> list:
    """
    Full-text keyword search on question.full_text field.
    Returns list of {id, score, payload}.
    """
    try:
        if not qdrant_helper.client:
            return []

        # Extract key terms (take first 5 meaningful words for the keyword match)
        words = query_text.split()
        # Use the full query for matching
        search_text = " ".join(words[:15])  # limit to avoid overly long queries

        results, _ = qdrant_helper.client.scroll(
            collection_name=qdrant_helper.QDRANT_COLLECTION_NAME,
            scroll_filter=Filter(
                must_not=[
                    FieldCondition(key="metadata.is_placeholder", match=MatchValue(value=True))
                ],
                should=[
                    FieldCondition(key="question.full_text", match=MatchText(text=search_text)),
                    FieldCondition(key="question.text", match=MatchText(text=search_text)),
                ]
            ),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        return [
            {
                "id": str(r.id),
                "score": 1.0,  # keyword results don't have a score, treat equally
                "payload": r.payload or {},
            }
            for r in results
        ]
    except Exception as e:
        print(f"[RETRIEVER] Keyword search error: {e}")
        return []


def _reciprocal_rank_fusion(result_lists: list, k: int = RRF_K) -> list:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion.
    
    RRF score for a document = sum(1 / (k + rank_i)) across all lists it appears in.
    Higher score = better. Documents appearing in multiple lists get boosted.
    """
    scores = defaultdict(float)
    payloads = {}

    for results in result_lists:
        for rank, item in enumerate(results):
            doc_id = item["id"]
            scores[doc_id] += 1.0 / (k + rank + 1)  # rank is 0-indexed
            if doc_id not in payloads:
                payloads[doc_id] = item["payload"]

    # Sort by RRF score descending
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [
        {
            "id": doc_id,
            "rrf_score": score,
            "payload": payloads[doc_id],
        }
        for doc_id, score in ranked[:FINAL_TOP_K]
    ]


def retrieve(clean_question: str) -> list:
    """
    Full hybrid retrieval pipeline:
      1. Embed question → dense search (top 10)
      2. Keyword search on text fields (top 10)
      3. Merge with RRF → top 10 unique results
    
    Args:
        clean_question: reformulated clean question text
    
    Returns:
        list of top 10 candidates, each with {id, rrf_score, payload}
    """
    if not clean_question:
        return []

    # 1. Embed the question
    query_vector = embedder.get_embedding(clean_question)
    if not query_vector or all(v == 0 for v in query_vector):
        print("[RETRIEVER] Embedding failed")
        return []

    # 2. Run both searches
    dense_results   = _dense_search(query_vector, DENSE_TOP_K)
    keyword_results = _keyword_search(clean_question, KEYWORD_TOP_K)

    print(f"[RETRIEVER] Dense: {len(dense_results)} results, Keyword: {len(keyword_results)} results")

    # 3. Merge with RRF
    if not dense_results and not keyword_results:
        return []

    merged = _reciprocal_rank_fusion([dense_results, keyword_results])
    print(f"[RETRIEVER] RRF merged: {len(merged)} unique results")

    return merged
