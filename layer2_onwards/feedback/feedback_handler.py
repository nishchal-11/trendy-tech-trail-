"""
feedback_handler.py — Core feedback logic for like/dislike actions.

On 👍 Like:
  - Update Qdrant point: confidence_score += 0.05 (cap 2.0), upvotes += 1
  - Log to feedback_log
  - Deliver answer to student

On 👎 Dislike + Correct Answer:
  - Log failure to failure_log
  - Update wrong Qdrant point: downvotes += 1, confidence_score -= 0.1
  - If downvotes >= 5 → move point to qa_flagged collection
  - Embed corrected Q&A → insert new point into qa_production (confidence 1.5)
  - Deliver corrected answer to student
"""

import os
import sys
import uuid
import json
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue,
)

import embedder
from layer2_onwards.feedback import failure_log

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
PRODUCTION_COLLECTION = "qa_production"
FLAGGED_COLLECTION = "qa_flagged"
VECTOR_SIZE = 1024

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL, timeout=30)
    return _client


def _ensure_flagged_collection():
    """Create qa_flagged collection if it doesn't exist."""
    client = _get_client()
    collections = [c.name for c in client.get_collections().collections]
    if FLAGGED_COLLECTION not in collections:
        client.create_collection(
            collection_name=FLAGGED_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        print(f"[FEEDBACK] Created '{FLAGGED_COLLECTION}' collection")


# ─── LIKE (👍) ────────────────────────────────────────────────────────────────

def handle_like(review_id: int, review_data: dict) -> dict:
    """
    Process a 👍 like action.
    
    1. Find the top Qdrant point used for this answer
    2. Increase confidence_score by 0.05 (cap 2.0), upvotes += 1
    3. Log to feedback_log
    4. Return result
    """
    client = _get_client()
    sources = []
    try:
        sources = json.loads(review_data.get("sources_json", "[]"))
    except (json.JSONDecodeError, TypeError):
        pass

    if not sources:
        # No source points to update, just log it
        failure_log.log_like(
            review_id=review_id,
            ticket_id="",
            point_id="",
            student_question=review_data.get("reformulated_question", ""),
            generated_answer=review_data.get("generated_answer", ""),
        )
        return {"success": True, "updated_points": 0}

    updated = 0
    for source in sources[:1]:  # Update the top source point
        point_id = source.get("id")
        ticket_id = source.get("ticket_id", "")
        if not point_id:
            continue

        try:
            # Fetch current point
            points = client.retrieve(
                collection_name=PRODUCTION_COLLECTION,
                ids=[point_id],
                with_payload=True,
                with_vectors=False,
            )
            if not points:
                continue

            point = points[0]
            payload = dict(point.payload)
            metadata = payload.get("metadata", {})

            # Update confidence & upvotes
            old_conf = metadata.get("confidence_score", 1.0)
            new_conf = min(old_conf + 0.05, 2.0)
            old_upvotes = metadata.get("upvotes", 0)

            metadata["confidence_score"] = round(new_conf, 2)
            metadata["upvotes"] = old_upvotes + 1
            payload["metadata"] = metadata

            client.set_payload(
                collection_name=PRODUCTION_COLLECTION,
                payload=payload,
                points=[point_id],
            )
            updated += 1
            print(f"[FEEDBACK] 👍 Point {point_id[:8]}... confidence {old_conf:.2f} → {new_conf:.2f}, upvotes → {old_upvotes + 1}")

        except Exception as e:
            print(f"[FEEDBACK ERROR] Like update failed for {point_id}: {e}")

    # Log to feedback_log
    failure_log.log_like(
        review_id=review_id,
        ticket_id=sources[0].get("ticket_id", "") if sources else "",
        point_id=sources[0].get("id", "") if sources else "",
        student_question=review_data.get("reformulated_question", ""),
        generated_answer=review_data.get("generated_answer", ""),
    )

    return {"success": True, "updated_points": updated}


# ─── DISLIKE (👎) + CORRECT ──────────────────────────────────────────────────

def handle_dislike(review_id: int, review_data: dict, correct_answer: str) -> dict:
    """
    Process a 👎 dislike with corrected answer.
    
    1. Log failure to failure_log
    2. Downvote wrong Qdrant points (confidence -= 0.1, downvotes += 1)
    3. If downvotes >= 5 → move to qa_flagged
    4. Embed corrected Q&A → insert new point (confidence 1.5)
    5. Return result
    """
    client = _get_client()
    _ensure_flagged_collection()

    sources = []
    try:
        sources = json.loads(review_data.get("sources_json", "[]"))
    except (json.JSONDecodeError, TypeError):
        pass

    retrieved_point_ids = [s.get("id", "") for s in sources]

    # Step 1: Log failure
    failure_id = failure_log.log_failure(
        review_id=review_id,
        student_question_raw=review_data.get("original_question", ""),
        student_question_clean=review_data.get("reformulated_question", ""),
        retrieved_point_ids=retrieved_point_ids,
        generated_answer=review_data.get("generated_answer", ""),
        correct_answer=correct_answer,
    )

    # Step 2: Downvote wrong points
    flagged_count = 0
    for source in sources[:3]:  # Downvote top 3 retrieved points
        point_id = source.get("id")
        if not point_id:
            continue

        try:
            points = client.retrieve(
                collection_name=PRODUCTION_COLLECTION,
                ids=[point_id],
                with_payload=True,
                with_vectors=True,
            )
            if not points:
                continue

            point = points[0]
            payload = dict(point.payload)
            metadata = payload.get("metadata", {})

            old_conf = metadata.get("confidence_score", 1.0)
            new_conf = max(old_conf - 0.1, 0.0)
            old_downvotes = metadata.get("downvotes", 0)
            new_downvotes = old_downvotes + 1

            metadata["confidence_score"] = round(new_conf, 2)
            metadata["downvotes"] = new_downvotes
            payload["metadata"] = metadata

            # Step 3: If downvotes >= 5 → move to qa_flagged
            if new_downvotes >= 5:
                # Copy to flagged collection
                client.upsert(
                    collection_name=FLAGGED_COLLECTION,
                    points=[PointStruct(
                        id=point_id,
                        vector=point.vector,
                        payload=payload,
                    )],
                )
                # Delete from production
                client.delete(
                    collection_name=PRODUCTION_COLLECTION,
                    points_selector=[point_id],
                )
                # Log flagged point
                failure_log.log_flagged_point(
                    point_id=str(point_id),
                    ticket_id=str(payload.get("ticket_id", "")),
                    downvotes=new_downvotes,
                )
                flagged_count += 1
                print(f"[FEEDBACK] ⚠️ Point {str(point_id)[:8]}... moved to qa_flagged (downvotes={new_downvotes})")
            else:
                # Just update payload
                client.set_payload(
                    collection_name=PRODUCTION_COLLECTION,
                    payload=payload,
                    points=[point_id],
                )
                print(f"[FEEDBACK] 👎 Point {str(point_id)[:8]}... confidence {old_conf:.2f} → {new_conf:.2f}, downvotes → {new_downvotes}")

        except Exception as e:
            print(f"[FEEDBACK ERROR] Downvote failed for {point_id}: {e}")

    # Step 4: Embed corrected Q&A → insert new point
    new_point_id = None
    clean_question = review_data.get("reformulated_question", "")
    if clean_question and correct_answer:
        try:
            embed_text = f"{clean_question} {correct_answer}"
            vector = embedder.get_embedding(embed_text)

            new_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"corrected-{failure_id}-{clean_question}"))

            new_payload = {
                "ticket_id": f"corrected_{failure_id}",
                "version": 1,
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "question": {
                    "text": clean_question,
                    "original_text": review_data.get("original_question", ""),
                    "image_captions": [],
                    "full_text": clean_question,
                },
                "answer": {
                    "text": correct_answer,
                    "original_text": "",
                    "image_captions": [],
                    "full_text": correct_answer,
                },
                "metadata": {
                    "confidence_score": 1.5,
                    "upvotes": 1,
                    "downvotes": 0,
                    "source": "human_corrected",
                    "failure_log_id": failure_id,
                },
                "history": [],
            }

            client.upsert(
                collection_name=PRODUCTION_COLLECTION,
                points=[PointStruct(id=new_point_id, vector=vector, payload=new_payload)],
            )

            failure_log.update_failure_new_point(failure_id, new_point_id)
            print(f"[FEEDBACK] ✅ New corrected point {new_point_id[:8]}... inserted (confidence=1.5)")

        except Exception as e:
            print(f"[FEEDBACK ERROR] Failed to insert corrected point: {e}")

    return {
        "success": True,
        "failure_id": failure_id,
        "new_point_id": new_point_id,
        "flagged_count": flagged_count,
    }
