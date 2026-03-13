"""
deduplicator.py — Check for duplicate questions in Qdrant before inserting.

Uses cosine similarity with a threshold of 0.92 to detect near-duplicates.
When a duplicate is found, the existing entry is updated with the new answer
and the old answer is pushed into the history array.
"""

import os
from datetime import datetime
import qdrant_helper

# Similarity threshold — above this = duplicate
SIMILARITY_THRESHOLD = 0.92


# ───────────────────────────────────────────────────────────────
# Function: Check if a question already exists in Qdrant
# ───────────────────────────────────────────────────────────────
def check_duplicate(question_vector: list):
    """
    Search Qdrant for similar questions.
    Returns the existing point if similarity >= 0.92, else None.
    """
    try:
        if not question_vector:
            return None

        results = qdrant_helper.search_similar(question_vector, top_k=3)

        if not results:
            return None

        # Check the top result's similarity score
        top_result = results[0]
        if top_result.score >= SIMILARITY_THRESHOLD:
            print(f"[DEDUP] Duplicate found! Score: {top_result.score:.4f}, ID: {top_result.id}")
            return top_result

        return None

    except Exception as e:
        print(f"[DEDUP ERROR] check_duplicate failed: {e}")
        return None


# ───────────────────────────────────────────────────────────────
# Function: Update existing entry with new answer
# ───────────────────────────────────────────────────────────────
def update_existing_with_new_answer(
    existing_point,
    new_answer_text: str,
    new_answer_captions: list,
    new_ticket_id: str,
) -> str:
    """
    Update an existing Qdrant point with a newer answer.
    Pushes the old answer into the history array.
    Returns 'updated' on success, 'failed' on failure.
    """
    try:
        existing_payload = existing_point.payload

        # Get current history or initialize empty list
        history = existing_payload.get("history", [])

        # Push current (old) answer into history
        old_answer = existing_payload.get("answer", {})
        history.append({
            "answer_text": old_answer.get("text", ""),
            "date": existing_payload.get("updated_at", ""),
            "ticket_id": existing_payload.get("ticket_id", ""),
        })

        # Build new full answer text
        new_answer_full = new_answer_text
        if new_answer_captions:
            new_answer_full += " " + " ".join(new_answer_captions)

        # Build updated payload
        current_version = existing_payload.get("version", 1)

        updated_payload = {
            "ticket_id": new_ticket_id,
            "version": current_version + 1,
            "created_at": existing_payload.get("created_at", ""),
            "updated_at": datetime.now().isoformat(),
            "question": existing_payload.get("question", {}),
            "answer": {
                "text": new_answer_text,
                "image_captions": new_answer_captions,
                "full_text": new_answer_full,
            },
            "metadata": existing_payload.get("metadata", {}),
            "history": history,
        }

        # Update in Qdrant
        success = qdrant_helper.update_payload(existing_point.id, updated_payload)

        if success:
            print(f"[DEDUP] Updated existing point {existing_point.id} (v{current_version + 1})")
            return "updated"
        else:
            return "failed"

    except Exception as e:
        print(f"[DEDUP ERROR] update_existing_with_new_answer failed: {e}")
        return "failed"
