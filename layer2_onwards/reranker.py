"""
reranker.py — Cohere reranker to pick the top 3 most relevant results.

Takes the RRF-merged top 10 candidates and uses Cohere's reranker
to deeply compare each against the question for true relevance.
Returns top 3 + confidence score.
"""

import os
import cohere
from dotenv import load_dotenv
from feedback.confidence_scorer import apply_confidence_scores

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

_co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

CONFIDENCE_THRESHOLD = 0.80  # above this = HIGH confidence
RERANK_TOP_N         = 3     # return top 3 after reranking


def rerank(question: str, candidates: list, top_n: int = RERANK_TOP_N) -> dict:
    """
    Rerank candidates using Cohere for deep relevance scoring.
    
    Args:
        question: clean reformulated question
        candidates: list of {id, rrf_score, payload} from retriever
        top_n: how many top results to return
    
    Returns:
        {
            "top_results": [{id, score, payload, question_text, answer_text}, ...],
            "confidence_score": float (highest rerank score),
            "confidence_flag": "HIGH" or "LOW"
        }
    """
    if not candidates:
        return {
            "top_results": [],
            "confidence_score": 0.0,
            "confidence_flag": "LOW",
        }

    # Apply confidence score multiplier before reranking
    candidates = apply_confidence_scores(candidates)

    # Build documents for reranking — use question + answer text from payload
    documents = []
    for c in candidates:
        q = c.get("payload", {}).get("question", {})
        a = c.get("payload", {}).get("answer", {})
        q_text = q.get("text") or q.get("full_text") or ""
        a_text = a.get("text") or a.get("full_text") or ""
        doc_text = f"Q: {q_text}\nA: {a_text}".strip()
        documents.append(doc_text)

    if not documents:
        return {
            "top_results": [],
            "confidence_score": 0.0,
            "confidence_flag": "LOW",
        }

    try:
        response = _co.rerank(
            model="rerank-v3.5",
            query=question,
            documents=documents,
            top_n=min(top_n, len(documents)),
        )

        top_results = []
        for r in response.results:
            idx = r.index
            candidate = candidates[idx]
            q = candidate.get("payload", {}).get("question", {})
            a = candidate.get("payload", {}).get("answer", {})

            top_results.append({
                "id": candidate["id"],
                "rerank_score": r.relevance_score,
                "payload": candidate["payload"],
                "question_text": q.get("text") or q.get("full_text") or "",
                "answer_text": a.get("text") or a.get("full_text") or "",
            })

        confidence_score = top_results[0]["rerank_score"] if top_results else 0.0
        confidence_flag = "HIGH" if confidence_score >= CONFIDENCE_THRESHOLD else "LOW"

        print(f"[RERANKER] Top score: {confidence_score:.3f} → {confidence_flag}")
        return {
            "top_results": top_results,
            "confidence_score": confidence_score,
            "confidence_flag": confidence_flag,
        }

    except Exception as e:
        print(f"[RERANKER ERROR] {e}")
        # Fallback: return first N candidates without reranking
        fallback = []
        for c in candidates[:top_n]:
            q = c.get("payload", {}).get("question", {})
            a = c.get("payload", {}).get("answer", {})
            fallback.append({
                "id": c["id"],
                "rerank_score": c.get("rrf_score", 0),
                "payload": c["payload"],
                "question_text": q.get("text") or q.get("full_text") or "",
                "answer_text": a.get("text") or a.get("full_text") or "",
            })
        return {
            "top_results": fallback,
            "confidence_score": 0.0,
            "confidence_flag": "LOW",
        }
