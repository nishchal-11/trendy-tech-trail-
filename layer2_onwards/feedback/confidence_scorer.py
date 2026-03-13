"""
confidence_scorer.py — Apply confidence score multiplier to retrieval results.

Final Score = Similarity Score × Confidence Score

A point with confidence 1.5 scoring 0.80 similarity → 1.20 effective
A point with confidence 1.0 scoring 0.85 similarity → 0.85 effective

Higher-confidence (more approved) answers naturally rise to the top.
"""


def apply_confidence_scores(candidates: list) -> list:
    """
    Multiply each candidate's rrf_score by its confidence_score from payload metadata.
    Re-sort by the boosted score. Returns modified list (same objects, updated scores).
    
    candidates: list of {id, rrf_score, payload} from retriever RRF merge
    """
    for c in candidates:
        metadata = c.get("payload", {}).get("metadata", {})
        confidence = metadata.get("confidence_score", 1.0)
        # Clamp to reasonable range
        confidence = max(0.1, min(confidence, 2.0))
        original_score = c.get("rrf_score", 0.0)
        c["rrf_score"] = original_score * confidence

    # Re-sort by boosted score (descending)
    candidates.sort(key=lambda x: x.get("rrf_score", 0), reverse=True)
    return candidates
