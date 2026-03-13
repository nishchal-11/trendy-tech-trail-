"""
main.py — Master ingestion pipeline: Zoho Desk → Groq (rephrase) → Gemini (images) → BGE-M3 (embed) → Qdrant

OPTIMIZED FOR SPEED:
- ThreadPoolExecutor for parallel rephrase + embed
- Batch Qdrant upserts (50 at a time)
- Async Zoho fetching (25 concurrent)
- Connection pooling everywhere
- Zero artificial delays

Usage: python main.py
"""

import os
import re
import uuid
import shutil
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

# ─── Load environment variables ───
load_dotenv()

# ─── Import project modules ───
import ingestion_log
import qdrant_helper
import zoho_fetcher
import image_captioner
import embedder
import deduplicator
import rephraser

# ─── Constants ───
TEMP_IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_images")
BATCH_SIZE = 50  # Tickets to fetch concurrently per batch
QDRANT_BATCH_SIZE = 50  # Points to upsert in one Qdrant call
MAX_PARALLEL_WORKERS = 12  # Threads for parallel rephrase (embedding is batched separately)


# ───────────────────────────────────────────────────────────────
# Helper: Strip HTML tags from text
# ───────────────────────────────────────────────────────────────
def strip_html(text: str) -> str:
    """Remove HTML tags from text and clean up whitespace."""
    if not text:
        return ""
    clean = re.sub(r"<[^>]+>", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


# ───────────────────────────────────────────────────────────────
# Helper: Extract question and answer from comments thread
# ───────────────────────────────────────────────────────────────
def extract_qa_from_conversations(conversations: list, comments: list, ticket: dict) -> tuple:
    """
    Extract the real question and answer from the ticket conversation thread.

    Conversations = actual email thread (direction 'in'/'received' = customer, 'out'/'sent' = agent)
    Comments      = internal agent notes (fallback)

    Question: ticket description (the customer's opening message) + any follow-up 'in' messages
    Answer:   all agent 'out' messages combined (last reply is primary)

    Returns: (question_text, answer_text)
    """
    question_parts = []
    answer_parts = []

    # --- Use ticket description as the primary question (it IS the first customer message) ---
    description = strip_html(ticket.get("description", ""))
    if description and len(description) > 5:
        question_parts.append(description)

    # --- Walk conversations: in/received = customer follow-ups, out/sent = agent replies ---
    for conv in conversations:
        direction = conv.get("direction", "").lower()
        content = strip_html(conv.get("content", "") or conv.get("summary", ""))
        if not content or len(content) < 3:
            continue

        if direction in ("in", "received"):
            # Customer message - add as question context if not already covered by description
            if content not in " ".join(question_parts):
                question_parts.append(content)
        elif direction in ("out", "sent"):
            # Agent reply
            answer_parts.append(content)

    # --- Fallback: if no description and no conversations, use ONLY public comments ---
    if not question_parts and not answer_parts:
        public_comments = [c for c in comments if c.get("isPublic", True)]
        if public_comments:
            question_parts.append(strip_html(public_comments[0].get("content", "")))
            if len(public_comments) > 1:
                answer_parts.append(strip_html(public_comments[-1].get("content", "")))

    # --- Last resort: use subject only ---
    if not question_parts:
        question_parts.append(ticket.get("subject", ""))

    question_text = "\n".join(p for p in question_parts if p).strip()
    answer_text = "\n".join(p for p in answer_parts if p).strip()

    return question_text, answer_text


# ───────────────────────────────────────────────────────────────
# Helper: Clean up temp images for a ticket
# ───────────────────────────────────────────────────────────────
def cleanup_temp_images():
    """Delete all files in temp_images directory to save disk space."""
    try:
        if os.path.exists(TEMP_IMAGES_DIR):
            for f in os.listdir(TEMP_IMAGES_DIR):
                filepath = os.path.join(TEMP_IMAGES_DIR, f)
                if os.path.isfile(filepath):
                    os.remove(filepath)
    except Exception as e:
        print(f"[CLEANUP] Warning: Could not clean temp images: {e}")


# ───────────────────────────────────────────────────────────────
# Helper: Process a single ticket (runs in thread pool)
# Phase 1: Fetch + Caption + Rephrase only (NO embedding here)
# Phase 2: Batch embed all texts at once after threads complete
# ───────────────────────────────────────────────────────────────
def process_single_ticket(ticket: dict, detail: dict, comments: list, conversations: list) -> dict:
    """
    Process one ticket: extract Q&A from conversations → rephrase → ready for batch embed.
    Embedding is done in batch AFTER all threads complete (much faster).
    Returns dict with status and text data. Embedding added by caller.
    """
    ticket_id = ticket["id"]

    try:
        # ── Extract Q&A from conversations + ticket description ──
        question_text, answer_text = extract_qa_from_conversations(conversations, comments, ticket)

        if not question_text and not answer_text:
            return {"status": "skip", "ticket_id": ticket_id, "reason": "empty"}

        # ── Fetch and download image attachments ──
        attachments = zoho_fetcher.fetch_ticket_attachments(ticket_id)
        question_image_paths = []

        if attachments:
            for att in attachments:
                local_path = zoho_fetcher.download_attachment(
                    att.get("href", ""),
                    att.get("id", ""),
                    att.get("name", ""),
                )
                if local_path:
                    question_image_paths.append(local_path)

        # ── Caption images with Gemini ──
        question_captions = []
        if question_image_paths:
            question_captions = image_captioner.caption_images_list(question_image_paths)

        # ── Rephrase with round-robin LLM ──
        rephrased = rephraser.rephrase_ticket(
            subject=ticket.get("subject", ""),
            description=strip_html(ticket.get("description", "")),
            question_text=question_text,
            answer_text=answer_text,
            question_captions=question_captions,
            answer_captions=[],
        )

        clean_question = rephrased["question"]
        clean_answer = rephrased["answer"]

        # ── Build full text for embedding ──
        question_full_text = clean_question
        if question_captions:
            question_full_text += "\n" + "\n".join(
                [f"[Image: {cap}]" for cap in question_captions if cap]
            )

        answer_full_text = clean_answer

        # ── Clean up temp images ──
        for p in question_image_paths:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except:
                pass

        # Return WITHOUT vector — batch embedding done by caller
        return {
            "status": "ready",
            "ticket_id": ticket_id,
            "question_text": question_text,
            "answer_text": answer_text,
            "clean_question": clean_question,
            "clean_answer": clean_answer,
            "question_captions": question_captions,
            "question_full_text": question_full_text,
            "answer_full_text": answer_full_text,
            "created_time": ticket.get("createdTime", ""),
            "department_id": ticket.get("departmentId", ""),
            "ticket_status": ticket.get("status", ""),
        }

    except Exception as e:
        return {"status": "failed", "ticket_id": ticket_id, "reason": str(e)}


# ───────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ───────────────────────────────────────────────────────────────
def main():
    """Run the full ingestion pipeline — OPTIMIZED FOR SPEED."""

    print("=" * 60)
    print("  ZOHO → QDRANT INGESTION PIPELINE (TURBO)")
    print("=" * 60)
    start_time = time.time()

    # ── STEP 1: Initialize database ──
    print("\n[STEP 1] Initializing ingestion log database...")
    ingestion_log.setup()

    # ── STEP 2: Initialize Qdrant collection ──
    print("\n[STEP 2] Setting up Qdrant collection...")
    qdrant_helper.create_collection_if_not_exists()

    # ── STEP 3: Show current progress ──
    stats = ingestion_log.get_stats()
    print(f"\n[PROGRESS] Current stats: {stats['done']} done | {stats['failed']} failed | {stats['total']} total")

    # ── STEP 4: Fetch ALL tickets from Zoho ──
    print("\n[STEP 4] Fetching all tickets from Zoho Desk...")
    tickets = zoho_fetcher.fetch_all_tickets()

    if not tickets:
        print("[PIPELINE] No tickets fetched. Exiting.")
        return

    print(f"\n[PIPELINE] Total tickets fetched: {len(tickets)}")

    # ── Filter out already-processed tickets ──
    unprocessed = [t for t in tickets if not ingestion_log.is_processed(t["id"])]
    skipped = len(tickets) - len(unprocessed)

    print(f"[PIPELINE] Tickets to process: {len(unprocessed)} (skipping {skipped} already done)")

    if not unprocessed:
        print("[PIPELINE] All tickets already processed. Nothing to do.")
        return

    # ── STEP 5: Process in batches with parallel workers ──
    print(f"\n[STEP 5] Processing {len(unprocessed)} tickets (batch={BATCH_SIZE}, workers={MAX_PARALLEL_WORKERS})...")
    processed_count = 0
    failed_count = 0
    qdrant_buffer = []  # Buffer for batch Qdrant upserts

    for batch_start in range(0, len(unprocessed), BATCH_SIZE):
        batch = unprocessed[batch_start:batch_start + BATCH_SIZE]
        batch_ids = [t["id"] for t in batch]
        batch_num = (batch_start // BATCH_SIZE) + 1
        total_batches = (len(unprocessed) + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"\n{'━' * 50}")
        print(f"[BATCH {batch_num}/{total_batches}] Tickets {batch_start + 1}-{batch_start + len(batch)} of {len(unprocessed)}")
        batch_time = time.time()

        # ── Async fetch details + comments for entire batch ──
        try:
            batch_data = zoho_fetcher.fetch_batch_sync(batch_ids)
        except Exception as e:
            print(f"[BATCH ERROR] Async fetch failed: {e}")
            batch_data = {}
            for tid in batch_ids:
                batch_data[tid] = {
                    "detail": zoho_fetcher.fetch_ticket_detail(tid),
                    "comments": zoho_fetcher.fetch_ticket_comments(tid),
                }

        # ── Process tickets in parallel with ThreadPoolExecutor ──
        results = []
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_WORKERS) as executor:
            futures = {}
            for ticket in batch:
                tid = ticket["id"]
                td = batch_data.get(tid, {})
                detail = td.get("detail", {})
                comments = td.get("comments", [])
                conversations = td.get("conversations", [])

                # Retry individual fetch if batch returned error
                if not detail or (isinstance(detail, dict) and detail.get("error")):
                    detail = zoho_fetcher.fetch_ticket_detail(tid)
                if not comments and not conversations:
                    comments = zoho_fetcher.fetch_ticket_comments(tid)
                    conversations = zoho_fetcher.fetch_ticket_conversations(tid)

                future = executor.submit(process_single_ticket, ticket, detail, comments, conversations)
                futures[future] = tid

            for future in as_completed(futures):
                try:
                    result = future.result(timeout=120)
                    results.append(result)
                except Exception as e:
                    tid = futures[future]
                    results.append({"status": "failed", "ticket_id": tid, "reason": str(e)})

        # ── Phase 2: Batch embed all rephrased texts at once (FAST locally) ──
        ready_results = [r for r in results if r["status"] == "ready"]
        if ready_results:
            texts_to_embed = [r["question_full_text"] for r in ready_results]
            print(f"  [EMBED] Batch embedding {len(texts_to_embed)} texts locally...")
            embed_time = time.time()
            vectors = embedder.get_embeddings_batch(texts_to_embed)
            print(f"  [EMBED] Done in {time.time() - embed_time:.1f}s")
            for r, vec in zip(ready_results, vectors):
                r["vector"] = vec
                r["status"] = "ok"

        # ── Handle results: dedup check + buffer for batch upsert ──
        for result in results:
            tid = result["ticket_id"]

            if result["status"] == "skip":
                ingestion_log.mark_done(tid, "skipped_empty")
                continue

            if result["status"] == "failed":
                ingestion_log.mark_failed(tid, result.get("reason", "unknown"))
                print(f"  [FAILED] {tid}: {result.get('reason', '')[:80]}")
                failed_count += 1
                continue

            # ── Check duplicate ──
            try:
                duplicate = deduplicator.check_duplicate(result["vector"])

                if duplicate:
                    deduplicator.update_existing_with_new_answer(
                        existing_point=duplicate,
                        new_answer_text=result["clean_answer"],
                        new_answer_captions=result.get("question_captions", []),
                        new_ticket_id=tid,
                    )
                    ingestion_log.mark_done(tid, str(duplicate.id))
                    print(f"  [DUP] {tid} → {duplicate.id}")
                    processed_count += 1
                else:
                    # Buffer for batch upsert
                    point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, str(tid)))
                    payload = {
                        "ticket_id": tid,
                        "version": 1,
                        "created_at": result.get("created_time", ""),
                        "updated_at": datetime.now().isoformat(),
                        "question": {
                            "text": result["clean_question"],
                            "original_text": result["question_text"],
                            "image_captions": result.get("question_captions", []),
                            "full_text": result["question_full_text"],
                        },
                        "answer": {
                            "text": result["clean_answer"],
                            "original_text": result["answer_text"],
                            "image_captions": [],
                            "full_text": result["answer_full_text"],
                        },
                        "metadata": {
                            "confidence_score": 1.0,
                            "upvotes": 0,
                            "downvotes": 0,
                            "source": "zoho",
                            "department_id": result.get("department_id", ""),
                            "status": result.get("ticket_status", ""),
                        },
                        "history": [],
                    }

                    qdrant_buffer.append({
                        "id": point_id,
                        "vector": result["vector"],
                        "payload": payload,
                        "ticket_id": tid,
                    })

            except Exception as e:
                ingestion_log.mark_failed(tid, str(e))
                print(f"  [FAILED] {tid}: {e}")
                failed_count += 1

        # ── Flush Qdrant buffer if full ──
        if len(qdrant_buffer) >= QDRANT_BATCH_SIZE:
            print(f"  [QDRANT] Batch upserting {len(qdrant_buffer)} points...")
            success = qdrant_helper.upsert_points_batch(qdrant_buffer)
            if success:
                for p in qdrant_buffer:
                    ingestion_log.mark_done(p["ticket_id"], p["id"])
                    processed_count += 1
                print(f"  [QDRANT] ✓ {len(qdrant_buffer)} points inserted")
            else:
                # Fallback: try one by one
                for p in qdrant_buffer:
                    if qdrant_helper.upsert_point(p["id"], p["vector"], p["payload"]):
                        ingestion_log.mark_done(p["ticket_id"], p["id"])
                        processed_count += 1
                    else:
                        ingestion_log.mark_failed(p["ticket_id"], "Qdrant upsert failed")
                        failed_count += 1
            qdrant_buffer = []

        batch_elapsed = time.time() - batch_time
        print(f"  [BATCH {batch_num}] Done in {batch_elapsed:.1f}s | Running total: {processed_count} ok, {failed_count} fail")

    # ── Flush remaining Qdrant buffer ──
    if qdrant_buffer:
        print(f"\n[QDRANT] Final batch upsert: {len(qdrant_buffer)} points...")
        success = qdrant_helper.upsert_points_batch(qdrant_buffer)
        if success:
            for p in qdrant_buffer:
                ingestion_log.mark_done(p["ticket_id"], p["id"])
                processed_count += 1
            print(f"[QDRANT] ✓ {len(qdrant_buffer)} points inserted")
        else:
            for p in qdrant_buffer:
                if qdrant_helper.upsert_point(p["id"], p["vector"], p["payload"]):
                    ingestion_log.mark_done(p["ticket_id"], p["id"])
                    processed_count += 1
                else:
                    ingestion_log.mark_failed(p["ticket_id"], "Qdrant upsert failed")
                    failed_count += 1

    # ── FINAL: Print summary ──
    elapsed = time.time() - start_time
    final_stats = ingestion_log.get_stats()
    tps = processed_count / elapsed if elapsed > 0 else 0

    print("\n" + "=" * 60)
    print("  INGESTION COMPLETE")
    print("=" * 60)
    print(f"  This run:  {processed_count} processed | {failed_count} failed")
    print(f"  All time:  {final_stats['done']} done | {final_stats['failed']} failed | {final_stats['total']} total")
    print(f"  Time:      {elapsed:.1f}s ({elapsed/60:.1f} min) | Speed: {tps:.1f} tickets/sec")
    print("=" * 60)


if __name__ == "__main__":
    main()
