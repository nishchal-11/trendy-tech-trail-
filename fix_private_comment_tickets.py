"""
fix_private_comment_tickets.py

Finds Qdrant points where the ticket had NO public agent reply from Zoho —
only a private internal comment (e.g. "Devices removed. Please close").

During ingestion the rephraser had no real answer to rephrase, so it fabricated one.
This script UPDATES those points in-place (NEVER deletes) to replace the fake
answer with an honest "handled by support team" message.

Detection strategy (3-signal, very conservative):
  Step 1: Qdrant scan — answer.original_text truly empty (< 5 chars).
  Step 2: Zoho verify — MUST explicitly confirm BOTH:
             a) zero outbound conversations (direction='out') — 200 OK response required
             b) at least one PRIVATE comment (isPublic=False)
           Any API error, rate-limit, or missing data → SKIP (never update).
  Step 3: set_payload on confirmed points — update text + full_text only.

Run: python fix_private_comment_tickets.py
     python fix_private_comment_tickets.py --dry-run   (no writes, just report)
"""

import os
import sys
import time
import asyncio
import aiohttp
import argparse
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# Fix Windows console unicode (₹ and other non-ASCII chars in subjects)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ─── Path setup ───
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qdrant_client import QdrantClient
from zoho_auth import get_valid_access_token

# ─── Config ───
QDRANT_URL        = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION        = os.getenv("QDRANT_COLLECTION_NAME", "qa_production")
ZOHO_ORG_ID       = os.getenv("ZOHO_ORG_ID")
BASE_URL          = "https://desk.zoho.in/api/v1"
SCROLL_BATCH      = 250
MAX_CONCURRENT    = 10    # Lower to avoid rate-limiting

# Replacement text for tickets with no public answer
SUPPORT_HANDLED_MSG = "TrendyTech support team will take care."


def get_qdrant():
    return QdrantClient(url=QDRANT_URL, timeout=30)


# ─── Step 1: Scan Qdrant — only original_text truly empty (< 5 chars) ─────────
def collect_candidates(client: QdrantClient) -> list[dict]:
    candidates = []
    offset = None
    batch = 0

    print(f"[SCAN] Scrolling {COLLECTION} for candidates (original_text < 5 chars)...")

    while True:
        result = client.scroll(
            collection_name=COLLECTION,
            limit=SCROLL_BATCH,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points, next_offset = result

        for p in points:
            payload = p.payload or {}
            answer  = payload.get("answer", {})
            if not isinstance(answer, dict):
                continue
            original_text = (answer.get("original_text") or "").strip()

            # STRICT: only truly empty (no real text at all)
            if len(original_text) < 5:
                ticket_id = str(payload.get("ticket_id", "")).strip()
                if ticket_id and ticket_id != "0":
                    candidates.append({
                        "point_id": p.id,
                        "ticket_id": ticket_id,
                        "payload": payload,
                    })

        batch += 1
        if batch % 4 == 0:
            print(f"[SCAN] Batch {batch}: ~{batch * SCROLL_BATCH} scanned, {len(candidates)} candidates so far")

        if next_offset is None:
            break
        offset = next_offset

    print(f"[SCAN] Done. {len(candidates)} candidates with truly empty original_text.")
    return candidates


# ─── Step 2: Zoho verification — ULTRA strict 4-signal check ──────────────────

# Known support team identifiers (if any in-direction conv has these → it's an agent reply)
SUPPORT_AUTHORS = {"technical-support", "technicalsupport"}
SUPPORT_EMAIL_PATTERNS = ["technicalsupport@", "trendytech", "support@"]


def _is_support_reply(conv: dict) -> bool:
    """Check if this conversation entry is actually from the support team (even if direction=in)."""
    author = conv.get("author", {})
    name = (author.get("name", "") if isinstance(author, dict) else str(author)).lower().strip()
    email = (conv.get("fromEmailAddress", "") or "").lower().strip()

    if name in SUPPORT_AUTHORS:
        return True
    for pattern in SUPPORT_EMAIL_PATTERNS:
        if pattern in email:
            return True
    return False


async def _check_ticket(
    session: aiohttp.ClientSession,
    ticket_id: str,
    headers: dict,
    semaphore: asyncio.Semaphore,
) -> tuple[str, bool, str]:
    """
    Returns (ticket_id, is_confirmed_private, reason).
    is_confirmed_private=True ONLY when ALL of:
      1. API returns 200 OK for both endpoints
      2. No direction='out'/'sent' conversations (no email reply)
      3. No direction='in' conversation that is actually FROM the support team
         (catches portal replies tagged as 'in')
      4. At least one PRIVATE comment exists (confirms agent took internal action)
    On ANY API error → False (never update on uncertainty).
    """
    async with semaphore:
        timeout = aiohttp.ClientTimeout(total=15)
        try:
            # ── Check 1: Conversations ──────────────────────────────────────
            conv_url = f"{BASE_URL}/tickets/{ticket_id}/conversations"
            async with session.get(conv_url, headers=headers, params={"limit": 50}, timeout=timeout) as resp:
                if resp.status == 429:
                    await asyncio.sleep(3)
                    return ticket_id, False, "rate_limited"
                if resp.status == 204:
                    convs = []
                elif resp.status == 200:
                    data = await resp.json()
                    convs = data.get("data", [])
                else:
                    return ticket_id, False, f"conv_error_{resp.status}"

            # Signal A: Any direction='out'/'sent' conversation → has email reply → skip
            for c in convs:
                direction = (c.get("direction") or c.get("type") or "").lower()
                if direction in ("out", "sent"):
                    return ticket_id, False, "has_outbound_reply"

            # Signal B: Any 'in' direction conversation from support team → has portal reply → skip
            for c in convs:
                direction = (c.get("direction") or c.get("type") or "").lower()
                if direction == "in" and _is_support_reply(c):
                    return ticket_id, False, "has_support_portal_reply"

            # ── Check 2: Comments ───────────────────────────────────────────
            comm_url = f"{BASE_URL}/tickets/{ticket_id}/comments"
            async with session.get(comm_url, headers=headers, timeout=timeout) as resp2:
                if resp2.status == 429:
                    await asyncio.sleep(3)
                    return ticket_id, False, "rate_limited"
                if resp2.status == 204:
                    return ticket_id, False, "no_comments_at_all"
                if resp2.status != 200:
                    return ticket_id, False, f"comm_error_{resp2.status}"
                cdata = await resp2.json()
                comments = cdata.get("data", [])

            # Signal C: Must have at least one PRIVATE comment
            has_private = any(c.get("isPublic") is False for c in comments)
            if not has_private:
                return ticket_id, False, "no_private_comment"

            # Signal D: No public comments at all (any public comment could be an agent reply)
            has_public_comment = any(c.get("isPublic") is True or c.get("isPublic") is None for c in comments)
            if has_public_comment:
                return ticket_id, False, "has_public_comment"

            # ALL 4 signals pass → confirmed private-only
            return ticket_id, True, "confirmed_private_only"

        except asyncio.TimeoutError:
            return ticket_id, False, "timeout"
        except Exception as e:
            return ticket_id, False, f"exception:{str(e)[:40]}"


async def verify_candidates_async(candidates: list[dict]) -> list[dict]:
    access_token = get_valid_access_token()
    headers = {
        "Authorization": f"Zoho-oauthtoken {access_token}",
        "orgId": ZOHO_ORG_ID,
        "Content-Type": "application/json",
    }
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    # Deduplicate by ticket_id
    tid_to_candidates: dict[str, list] = {}
    for c in candidates:
        tid_to_candidates.setdefault(c["ticket_id"], []).append(c)
    unique_tids = list(tid_to_candidates.keys())

    print(f"[VERIFY] Checking {len(unique_tids)} unique ticket IDs against Zoho (strict mode)...")

    confirmed = []
    reason_counts: dict[str, int] = {}
    done = 0

    async with aiohttp.ClientSession() as session:
        tasks = [
            _check_ticket(session, tid, headers, semaphore)
            for tid in unique_tids
        ]

        for coro in asyncio.as_completed(tasks):
            tid, is_private, reason = await coro
            done += 1
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

            if is_private:
                confirmed.extend(tid_to_candidates[tid])

            if done % 100 == 0:
                print(f"[VERIFY] {done}/{len(unique_tids)} checked, {len(confirmed)} confirmed so far")

    print(f"\n[VERIFY] Done. {len(confirmed)} confirmed private-only points.")
    print(f"[VERIFY] Reason breakdown:")
    for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"           {reason}: {count}")
    return confirmed


def verify_candidates(candidates: list[dict]) -> list[dict]:
    return asyncio.run(verify_candidates_async(candidates))


# ─── Step 3: Update Qdrant ─────────────────────────────────────────────────────
def update_qdrant_points(client: QdrantClient, confirmed: list[dict], dry_run: bool) -> int:
    count = 0
    for item in confirmed:
        point_id = item["point_id"]
        payload  = item["payload"]
        answer   = dict(payload.get("answer", {}))

        answer["text"]      = SUPPORT_HANDLED_MSG
        answer["full_text"] = SUPPORT_HANDLED_MSG

        new_payload = dict(payload)
        new_payload["answer"]     = answer
        new_payload["updated_at"] = datetime.now().isoformat()

        ticket_id = payload.get("ticket_id", "?")
        subject   = payload.get("question", {}).get("text", "")[:60] if isinstance(payload.get("question"), dict) else ""

        if dry_run:
            old = (answer.get("text", "") or "")[:70]
            try:
                print(f"  [DRY-RUN] ticket {ticket_id} | {subject!r}")
                print(f"            Old answer: {old!r}")
            except UnicodeEncodeError:
                print(f"  [DRY-RUN] ticket {ticket_id}")
            count += 1
            continue

        try:
            client.set_payload(
                collection_name=COLLECTION,
                payload=new_payload,
                points=[point_id],
            )
            count += 1
            if count <= 5 or count % 25 == 0:
                print(f"  [UPDATE] {count} done — ticket {ticket_id}")
        except Exception as e:
            print(f"  [ERROR] {point_id}: {e}")

    return count


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="No writes, preview only")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Fix Private-Comment Tickets (STRICT mode)")
    print(f"  Mode: {'DRY RUN' if args.dry_run else 'LIVE — will update Qdrant'}")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    client  = get_qdrant()
    t_start = time.time()

    candidates = collect_candidates(client)
    if not candidates:
        print("[DONE] No candidates found.")
        return

    print(f"\n[INFO] {len(candidates)} candidates found. Verifying against Zoho...\n")
    confirmed = verify_candidates(candidates)

    if not confirmed:
        print("[DONE] Zero tickets confirmed as private-only. Nothing to update.")
        return

    print(f"\n[INFO] {len(confirmed)} confirmed. Proceeding...\n")
    count = update_qdrant_points(client, confirmed, dry_run=args.dry_run)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    if args.dry_run:
        print(f"  DRY RUN complete. Would update {count} points.")
    else:
        print(f"  DONE. {count} Qdrant points updated.")
    print(f"  Elapsed: {elapsed:.1f}s")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
