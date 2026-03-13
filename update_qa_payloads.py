"""
update_qa_payloads.py — Re-fetch, re-rephrase, and update ALL Qdrant Q&A payloads.

What this does:
  1. Reads ALL existing points from Qdrant (by ticket_id)
  2. Re-fetches conversations from Zoho for each ticket (skips private comments)
  3. Re-rephrases Q&A with IMPROVED prompt (preserves full detail, no over-simplification)
  4. Updates Qdrant payload (question + answer fields) + re-embeds vector
  5. Keeps image_captions, metadata, and everything else UNTOUCHED

Does NOT delete anything. Uses in-place upsert with same point ID.
"""

import os
import re
import sys
import time
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

load_dotenv()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qdrant_helper
import zoho_fetcher
import embedder
import rephraser


# ─── Config ───
BATCH_SIZE = 50          # Tickets per Zoho fetch batch
REPHRASE_WORKERS = 10    # Parallel rephrase threads
QDRANT_BATCH_SIZE = 50   # Points per Qdrant upsert batch
PROGRESS_FILE = os.path.join(os.path.dirname(__file__), "update_progress.json")


def strip_html(text: str) -> str:
    """Remove HTML tags and clean whitespace."""
    if not text:
        return ""
    clean = re.sub(r"<[^>]+>", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def extract_qa_from_conversations(conversations: list, comments: list, ticket_detail: dict) -> tuple:
    """
    Extract question and answer from ticket conversations.
    SKIPS private comments (like 'move to technical').
    """
    question_parts = []
    answer_parts = []

    # Ticket description = first customer message
    description = strip_html(ticket_detail.get("description", ""))
    if description and len(description) > 5:
        question_parts.append(description)

    # Walk conversations: in = customer, out = agent
    for conv in conversations:
        direction = conv.get("direction", "").lower()
        content = strip_html(conv.get("content", "") or conv.get("summary", ""))
        if not content or len(content) < 3:
            continue

        if direction in ("in", "received"):
            if content not in " ".join(question_parts):
                question_parts.append(content)
        elif direction in ("out", "sent"):
            answer_parts.append(content)

    # Fallback: use only PUBLIC comments (skip private ones like "move to technical")
    if not question_parts and not answer_parts:
        public_comments = [c for c in comments if c.get("isPublic", True)]
        if public_comments:
            question_parts.append(strip_html(public_comments[0].get("content", "")))
            if len(public_comments) > 1:
                answer_parts.append(strip_html(public_comments[-1].get("content", "")))

    # Last resort: use subject
    if not question_parts:
        question_parts.append(ticket_detail.get("subject", ""))

    question_text = "\n".join(p for p in question_parts if p).strip()
    answer_text = "\n".join(p for p in answer_parts if p).strip()

    return question_text, answer_text


def load_progress() -> set:
    """Load set of already-updated ticket IDs."""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            data = json.load(f)
            return set(data.get("updated", []))
    return set()


def save_progress(updated_ids: set):
    """Save progress to disk."""
    with open(PROGRESS_FILE, "w") as f:
        json.dump({"updated": list(updated_ids), "last_save": datetime.now().isoformat()}, f)


def get_all_qdrant_points() -> list:
    """Scroll through ALL points in Qdrant and return them with payload + vector."""
    all_points = []
    offset = None

    print("[QDRANT] Scrolling through all points...")
    while True:
        results, next_offset = qdrant_helper.client.scroll(
            collection_name=qdrant_helper.QDRANT_COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,  # We'll re-embed, don't need old vectors
        )

        if not results:
            break

        for point in results:
            all_points.append({
                "point_id": point.id,
                "payload": point.payload,
                "ticket_id": str(point.payload.get("ticket_id", "")),
            })

        if next_offset is None:
            break
        offset = next_offset

    print(f"[QDRANT] Found {len(all_points)} total points")
    return all_points


def rephrase_single_ticket(ticket_id: str, detail: dict, comments: list,
                           conversations: list, existing_payload: dict) -> dict:
    """
    Re-fetch Q&A, re-rephrase, return updated fields.
    Preserves image_captions from existing payload.
    """
    try:
        # Extract fresh Q&A from conversations (skipping private comments)
        question_text, answer_text = extract_qa_from_conversations(
            conversations, comments, detail
        )

        if not question_text and not answer_text:
            return {"status": "skip", "ticket_id": ticket_id, "reason": "empty_qa"}

        # Get existing image captions to preserve
        existing_q = existing_payload.get("question", {})
        existing_captions = existing_q.get("image_captions", [])

        # Rephrase with improved prompt (preserves detail now)
        rephrased = rephraser.rephrase_ticket(
            subject=detail.get("subject", ""),
            description=strip_html(detail.get("description", "")),
            question_text=question_text,
            answer_text=answer_text,
            question_captions=existing_captions,
            answer_captions=[],
        )

        clean_question = rephrased["question"]
        clean_answer = rephrased["answer"]

        # Build full text for embedding (question + captions)
        question_full_text = clean_question
        if existing_captions:
            question_full_text += "\n" + "\n".join(
                [f"[Image: {cap}]" for cap in existing_captions if cap]
            )

        return {
            "status": "ready",
            "ticket_id": ticket_id,
            "question_text": question_text,       # raw from Zoho
            "answer_text": answer_text,             # raw from Zoho
            "clean_question": clean_question,       # rephrased
            "clean_answer": clean_answer,           # rephrased (detailed now)
            "question_full_text": question_full_text,
            "answer_full_text": clean_answer,
            "image_captions": existing_captions,
        }

    except Exception as e:
        return {"status": "failed", "ticket_id": ticket_id, "reason": str(e)}


def main():
    print("=" * 60)
    print("  QDRANT Q&A PAYLOAD UPDATE — RE-REPHRASE ALL TICKETS")
    print("=" * 60)
    start_time = time.time()

    # ── Step 1: Get all points from Qdrant ──
    all_points = get_all_qdrant_points()
    if not all_points:
        print("[ERROR] No points in Qdrant. Exiting.")
        return

    # ── Step 2: Load progress (resume support) ──
    updated_ids = load_progress()
    remaining = [p for p in all_points if p["ticket_id"] not in updated_ids]

    print(f"\n[PROGRESS] {len(updated_ids)} already updated, {len(remaining)} remaining")

    if not remaining:
        print("[DONE] All points already updated!")
        return

    # ── Step 3: Process in batches ──
    total_updated = len(updated_ids)
    total_failed = 0
    total_skipped = 0

    for batch_start in range(0, len(remaining), BATCH_SIZE):
        batch = remaining[batch_start:batch_start + BATCH_SIZE]
        batch_num = (batch_start // BATCH_SIZE) + 1
        total_batches = (len(remaining) + BATCH_SIZE - 1) // BATCH_SIZE
        batch_time = time.time()

        print(f"\n{'━' * 50}")
        print(f"[BATCH {batch_num}/{total_batches}] Processing {len(batch)} tickets")

        # ── Fetch conversations from Zoho (async batch) ──
        ticket_ids = [p["ticket_id"] for p in batch]
        try:
            batch_data = zoho_fetcher.fetch_batch_sync(ticket_ids)
        except Exception as e:
            print(f"[ERROR] Batch Zoho fetch failed: {e}")
            # Fallback: fetch one by one
            batch_data = {}
            for tid in ticket_ids:
                batch_data[tid] = {
                    "detail": zoho_fetcher.fetch_ticket_detail(tid),
                    "comments": zoho_fetcher.fetch_ticket_comments(tid),
                    "conversations": zoho_fetcher.fetch_ticket_conversations(tid),
                }

        # ── Rephrase in parallel ──
        results = []
        with ThreadPoolExecutor(max_workers=REPHRASE_WORKERS) as executor:
            futures = {}
            for point in batch:
                tid = point["ticket_id"]
                td = batch_data.get(tid, {})
                detail = td.get("detail", {})
                comments = td.get("comments", [])
                conversations = td.get("conversations", [])

                # If batch returned nothing, try individual fetch
                if not detail:
                    detail = zoho_fetcher.fetch_ticket_detail(tid)
                if not comments and not conversations:
                    comments = zoho_fetcher.fetch_ticket_comments(tid)
                    conversations = zoho_fetcher.fetch_ticket_conversations(tid)

                future = executor.submit(
                    rephrase_single_ticket,
                    tid, detail, comments, conversations, point["payload"]
                )
                futures[future] = point

            for future in as_completed(futures):
                try:
                    result = future.result(timeout=120)
                    result["_point"] = futures[future]
                    results.append(result)
                except Exception as e:
                    point = futures[future]
                    results.append({
                        "status": "failed",
                        "ticket_id": point["ticket_id"],
                        "reason": str(e),
                        "_point": point,
                    })

        # ── Batch embed all rephrased question texts ──
        ready_results = [r for r in results if r["status"] == "ready"]
        if ready_results:
            texts_to_embed = [r["question_full_text"] for r in ready_results]
            print(f"  [EMBED] Batch embedding {len(texts_to_embed)} texts...")
            embed_time = time.time()
            vectors = embedder.get_embeddings_batch(texts_to_embed)
            print(f"  [EMBED] Done in {time.time() - embed_time:.1f}s")

            for r, vec in zip(ready_results, vectors):
                r["vector"] = vec

        # ── Update Qdrant points ──
        for result in results:
            tid = result["ticket_id"]
            point = result["_point"]

            if result["status"] == "skip":
                total_skipped += 1
                updated_ids.add(tid)
                continue

            if result["status"] == "failed":
                total_failed += 1
                print(f"  [FAILED] {tid}: {result.get('reason', '')[:80]}")
                continue

            if "vector" not in result:
                total_failed += 1
                continue

            # Build updated payload — preserve everything except Q&A text
            existing = point["payload"]
            updated_payload = {
                "ticket_id": existing.get("ticket_id", tid),
                "version": existing.get("version", 1) + 1,
                "created_at": existing.get("created_at", ""),
                "updated_at": datetime.now().isoformat(),
                "question": {
                    "text": result["clean_question"],
                    "original_text": result["question_text"],
                    "image_captions": result["image_captions"],
                    "full_text": result["question_full_text"],
                },
                "answer": {
                    "text": result["clean_answer"],
                    "original_text": result["answer_text"],
                    "image_captions": existing.get("answer", {}).get("image_captions", []),
                    "full_text": result["answer_full_text"],
                },
                "metadata": existing.get("metadata", {}),
                "history": existing.get("history", []),
            }

            # Upsert (same point ID = in-place update, no deletion)
            success = qdrant_helper.update_vector_and_payload(
                point["point_id"], result["vector"], updated_payload
            )

            if success:
                total_updated += 1
                updated_ids.add(tid)
            else:
                total_failed += 1
                print(f"  [QDRANT FAIL] {tid}: upsert failed")

        # ── Save progress after each batch ──
        save_progress(updated_ids)
        batch_elapsed = time.time() - batch_time
        print(f"  [BATCH DONE] {batch_elapsed:.1f}s | Updated: {total_updated} | Failed: {total_failed} | Skipped: {total_skipped}")

    # ── Final summary ──
    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  UPDATE COMPLETE")
    print(f"  Total updated: {total_updated}")
    print(f"  Total failed:  {total_failed}")
    print(f"  Total skipped: {total_skipped}")
    print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f}m)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
