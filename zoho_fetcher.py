"""
zoho_fetcher.py — Fetch ALL tickets from Zoho Desk with full details.

Uses async (aiohttp + asyncio) for FAST concurrent fetching.
Falls back to synchronous requests if async isn't available.
"""

import os
import time
import asyncio
import aiohttp
import requests
from dotenv import load_dotenv
from zoho_auth import get_valid_access_token

load_dotenv()

ZOHO_ORG_ID = os.getenv("ZOHO_ORG_ID")
BASE_URL = "https://desk.zoho.in/api/v1"
TEMP_IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_images")

# Allowed image extensions for download
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}

# Max concurrent requests for async fetching
MAX_CONCURRENT = 25

# ─── Persistent HTTP session with connection pooling (speed boost) ───
_session = requests.Session()
_adapter = requests.adapters.HTTPAdapter(
    pool_connections=30, pool_maxsize=30,
    max_retries=requests.adapters.Retry(total=2, backoff_factor=0.3),
)
_session.mount("https://", _adapter)


# ───────────────────────────────────────────────────────────────
# Helper: Build headers with fresh token
# ───────────────────────────────────────────────────────────────
def _get_headers(access_token: str = None) -> dict:
    """Build request headers with valid access token."""
    if not access_token:
        access_token = get_valid_access_token()
    return {
        "Authorization": f"Zoho-oauthtoken {access_token}",
        "orgId": ZOHO_ORG_ID,
        "Content-Type": "application/json",
    }


# ───────────────────────────────────────────────────────────────
# Function 1: Fetch ALL tickets (paginated, all statuses)
# ───────────────────────────────────────────────────────────────
def fetch_all_tickets() -> list:
    """
    Fetch ALL tickets from Zoho Desk using pagination.
    Returns list of ticket basic objects with: id, subject, description, createdTime, departmentId.
    """
    try:
        access_token = get_valid_access_token()
        if not access_token:
            print("[FETCHER ERROR] No valid access token.")
            return []

        headers = _get_headers(access_token)
        all_tickets = []
        offset = 0
        limit = 100
        page = 1

        while True:
            params = {
                "limit": limit,
                "from": offset,
                "sortBy": "createdTime",
            }

            response = _session.get(
                f"{BASE_URL}/tickets",
                headers=headers,
                params=params,
                timeout=30,
            )

            if response.status_code == 204:
                # No more content
                break

            if response.status_code != 200:
                print(f"[FETCHER ERROR] Page {page} failed: {response.status_code} — {response.text}")
                break

            data = response.json()
            tickets = data.get("data", [])

            if not tickets:
                break

            # Extract relevant fields from each ticket
            for ticket in tickets:
                all_tickets.append({
                    "id": str(ticket.get("id", "")),
                    "subject": ticket.get("subject", ""),
                    "description": ticket.get("description", ""),
                    "createdTime": ticket.get("createdTime", ""),
                    "departmentId": str(ticket.get("departmentId", "")),
                    "status": ticket.get("status", ""),
                })

            print(f"[FETCHER] Page {page}: fetched {len(tickets)} tickets (total: {len(all_tickets)})")

            # If we got fewer than the limit, we've hit the last page
            if len(tickets) < limit:
                break

            offset += limit
            page += 1

            # Minimal delay between pages
            time.sleep(0.05)

        print(f"[FETCHER] Total tickets fetched: {len(all_tickets)}")
        return all_tickets

    except Exception as e:
        print(f"[FETCHER ERROR] fetch_all_tickets failed: {e}")
        return []


# ───────────────────────────────────────────────────────────────
# Function 2: Fetch full ticket detail
# ───────────────────────────────────────────────────────────────
def fetch_ticket_detail(ticket_id: str) -> dict:
    """Fetch complete details for a single ticket."""
    try:
        headers = _get_headers()
        response = _session.get(
            f"{BASE_URL}/tickets/{ticket_id}",
            headers=headers,
            timeout=30,
        )

        if response.status_code != 200:
            print(f"[FETCHER ERROR] Ticket detail {ticket_id}: {response.status_code}")
            return {}

        return response.json()

    except Exception as e:
        print(f"[FETCHER ERROR] fetch_ticket_detail({ticket_id}) failed: {e}")
        return {}


# ───────────────────────────────────────────────────────────────
# Function 3: Fetch ticket comments (conversation thread)
# ───────────────────────────────────────────────────────────────
def fetch_ticket_comments(ticket_id: str) -> list:
    """
    Fetch all comments/conversations for a ticket.
    Returns list of comments with: content, author, createdTime, type (public/private).
    """
    try:
        headers = _get_headers()
        response = _session.get(
            f"{BASE_URL}/tickets/{ticket_id}/comments",
            headers=headers,
            timeout=30,
        )

        if response.status_code == 204:
            return []

        if response.status_code != 200:
            print(f"[FETCHER ERROR] Comments for {ticket_id}: {response.status_code}")
            return []

        data = response.json()
        comments = data.get("data", [])

        result = []
        for comment in comments:
            result.append({
                "id": str(comment.get("id", "")),
                "content": comment.get("content", ""),
                "contentType": comment.get("contentType", ""),
                "author": comment.get("author", {}).get("name", "Unknown"),
                "authorEmail": comment.get("author", {}).get("email", ""),
                "createdTime": comment.get("createdTime", ""),
                "isPublic": comment.get("isPublic", True),
                "commentedBy": comment.get("commentedBy", ""),
            })

        return result

    except Exception as e:
        print(f"[FETCHER ERROR] fetch_ticket_comments({ticket_id}) failed: {e}")
        return []


# ───────────────────────────────────────────────────────────────
# Function 3b: Fetch ticket conversations (actual email thread)
# ───────────────────────────────────────────────────────────────
def fetch_ticket_conversations(ticket_id: str) -> list:
    """
    Fetch the FULL paginated email conversation thread for a ticket.
    Paginates with limit=50 until all pages are exhausted.
    direction='in'/'received' = from customer (question)
    direction='out'/'sent'    = from agent (answer)
    """
    try:
        headers = _get_headers()
        result  = []
        offset  = 0
        limit   = 50

        while True:
            response = _session.get(
                f"{BASE_URL}/tickets/{ticket_id}/conversations",
                headers=headers,
                params={"limit": limit, "from": offset},
                timeout=30,
            )

            if response.status_code == 204:
                break
            if response.status_code != 200:
                print(f"[FETCHER ERROR] Conversations for {ticket_id}: {response.status_code}")
                break

            data          = response.json()
            conversations = data.get("data", [])
            if not conversations:
                break

            for conv in conversations:
                direction = conv.get("direction", "") or conv.get("type", "")
                result.append({
                    "id":               str(conv.get("id", "")),
                    "content":          conv.get("content", ""),
                    "summary":          conv.get("summary", ""),
                    "contentType":      conv.get("contentType", ""),
                    "direction":        direction,
                    "fromEmailAddress": conv.get("fromEmailAddress", ""),
                    "author":           conv.get("author", {}).get("name", "") if isinstance(conv.get("author"), dict) else str(conv.get("author", "")),
                    "createdTime":      conv.get("createdTime", ""),
                    "channel":          conv.get("channel", ""),
                    "hasAttach":        conv.get("hasAttach", False),
                })

            if len(conversations) < limit:
                break  # last page
            offset += limit
            time.sleep(0.05)

        return result

    except Exception as e:
        print(f"[FETCHER ERROR] fetch_ticket_conversations({ticket_id}) failed: {e}")
        return []


# ───────────────────────────────────────────────────────────────
# Function 3c: Extract inline image URLs from HTML content
# ───────────────────────────────────────────────────────────────
def extract_inline_image_urls(html: str) -> list:
    """
    Parse HTML and extract all <img src="..."> URLs.
    Zoho stores images as inline <img> tags in description/conversation HTML,
    NOT as file attachments. URLs are HTML-encoded so we unescape them.

    Catches ALL Zoho domain variants:
      desk.zoho.in, desk.zoho.com, attachments.zoho.com, cdn.zoho.in,
      zohopublic.com, zohocdn.com, desk.zoho.eu, etc.
    Also catches data-src (lazy-load pattern) in addition to src.
    """
    import html as html_lib
    import re
    if not html:
        return []

    # Match src and data-src attributes on <img> tags
    srcs = re.findall(r'<img[^>]+(?:src|data-src)=["\']([^"\']+)["\']', html, re.IGNORECASE)
    # Also catch src= without quotes (malformed HTML)
    srcs += re.findall(r'<img[^>]+(?:src|data-src)=([^\s>"\'][^\s>]+)', html, re.IGNORECASE)

    ZOHO_DOMAINS = (
        "zoho.in", "zoho.com", "zohopublic.com",
        "zoho.eu", "zoho.com.au", "zoho.jp", "ImageDisplay",
    )
    # Static CDN assets (emojis, UI icons) are NOT real ticket images — skip them
    SKIP_PATTERNS = (
        "static.zohocdn.com",   # emoji/icon sprites
        "zohodeskstatic",       # desk UI assets
        "emoji-",               # emoji filename pattern
        "/app/images/",         # desk app images
    )
    IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg")

    urls = []
    seen = set()
    for src in srcs:
        url = html_lib.unescape(src).strip()
        if not url.startswith("http"):
            continue
        url_lower = url.lower()
        # Skip static CDN assets (emojis, icons, etc.)
        if any(skip in url_lower for skip in SKIP_PATTERNS):
            continue
        is_zoho = any(d in url_lower for d in ZOHO_DOMAINS)
        has_img_ext = any(url_lower.split("?")[0].endswith(e) for e in IMAGE_EXTS)
        if (is_zoho or has_img_ext) and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


# ───────────────────────────────────────────────────────────────
# Function 3d: Download an inline image URL (requires Zoho auth)
# ───────────────────────────────────────────────────────────────
def download_inline_image(url: str, index: int) -> str:
    """
    Download an inline Zoho image URL (requires auth header).
    Saves to temp_images/inline_{index}.png.
    Returns local path, or "" on failure.
    """
    try:
        os.makedirs(TEMP_IMAGES_DIR, exist_ok=True)
        headers = _get_headers()
        response = _session.get(url, headers=headers, timeout=30, stream=True)
        if response.status_code != 200:
            return ""
        # Detect extension from content-type
        ctype = response.headers.get("content-type", "image/png").lower()
        ext = ".jpg" if "jpeg" in ctype else ".png"
        local_path = os.path.join(TEMP_IMAGES_DIR, f"inline_{index}{ext}")
        with open(local_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        # Verify it's a valid image file (not an error HTML page)
        if os.path.getsize(local_path) < 500:
            os.remove(local_path)
            return ""
        print(f"[FETCHER] Downloaded inline image → {local_path}")
        return local_path
    except Exception as e:
        return ""


# ───────────────────────────────────────────────────────────────
# Function 3e: Collect ALL inline images for a ticket
#              (description HTML + every conversation HTML)
# ───────────────────────────────────────────────────────────────
def fetch_all_image_attachments(ticket_id: str) -> list:
    """
    Exhaustively find and download EVERY image for a ticket from ALL sources:

      SOURCE 1 — Ticket description HTML            (inline <img src>)
      SOURCE 2 — Conversations (paginated)          (inline <img src> in each message)
      SOURCE 3 — Comments / internal notes          (inline <img src> in each comment)
      SOURCE 4 — Ticket-level file attachments      (/tickets/{id}/attachments API)
      SOURCE 5 — Thread-level file attachments      (fetch single-thread detail for
                 every conversation with hasAttach=True — this is how Zoho stores
                 customer-uploaded screenshots like "Screenshot 2025-*.png")

    Returns list of local file paths for successfully downloaded images.
    Deduplicates by URL so the same image isn't downloaded twice.
    """
    seen_urls   = set()
    inline_urls = []   # URLs to download via download_inline_image
    local_paths = []

    def _add_urls_from_html(html: str):
        for url in extract_inline_image_urls(str(html or "")):
            if url not in seen_urls:
                seen_urls.add(url)
                inline_urls.append(url)

    # ── SOURCE 1: Ticket description ─────────────────────────────────────────
    detail    = fetch_ticket_detail(ticket_id)
    desc_html = detail.get("description", "") or detail.get("descriptionText", "")
    _add_urls_from_html(desc_html)

    # ── SOURCE 2: Conversations (paginated — catches all replies) ─────────────
    #    Also collect thread IDs with hasAttach=True for SOURCE 5.
    threads_with_attach = []
    convos = fetch_ticket_conversations(ticket_id)
    for conv in convos:
        _add_urls_from_html(conv.get("content", ""))
        if conv.get("hasAttach", False):
            threads_with_attach.append(str(conv.get("id", "")))

    # ── SOURCE 3: Comments / internal notes ──────────────────────────────────
    for comment in fetch_ticket_comments(ticket_id):
        _add_urls_from_html(comment.get("content", ""))

    # ── Download all inline URLs ──────────────────────────────────────────────
    for i, url in enumerate(inline_urls):
        path = download_inline_image(url, i)
        if path:
            local_paths.append(path)

    # ── SOURCE 4: Ticket-level file attachments ──────────────────────────────
    for att in fetch_ticket_attachments(ticket_id):
        name = att.get("name", "")
        href = att.get("href", "")
        att_id = att.get("id", "")
        ext  = os.path.splitext(name)[1].lower()
        if ext in IMAGE_EXTENSIONS and href and href not in seen_urls:
            seen_urls.add(href)
            path = download_attachment(href, f"att_{att_id}", name)
            if path:
                local_paths.append(path)

    # ── SOURCE 5: Thread-level file attachments ──────────────────────────────
    #    The /conversations listing only returns hasAttach=True but NOT the
    #    actual attachment data. We must fetch each thread individually via
    #    GET /tickets/{tid}/threads/{thread_id} to get the attachments array.
    for thread_id in threads_with_attach:
        try:
            headers = _get_headers()
            r = _session.get(
                f"{BASE_URL}/tickets/{ticket_id}/threads/{thread_id}",
                headers=headers,
                timeout=30,
            )
            if r.status_code != 200:
                continue
            thread_data = r.json()
            thread_atts = thread_data.get("attachments", [])
            for att in thread_atts:
                name   = att.get("name", "")
                href   = att.get("href", "")
                att_id = str(att.get("id", ""))
                ext    = os.path.splitext(name)[1].lower()
                if ext in IMAGE_EXTENSIONS and href and href not in seen_urls:
                    seen_urls.add(href)
                    path = download_attachment(href, f"thread_{att_id}", name)
                    if path:
                        local_paths.append(path)
        except Exception:
            continue

    return local_paths


# ───────────────────────────────────────────────────────────────
# Function 4: Fetch ticket attachments (explicit file attachments)
# ───────────────────────────────────────────────────────────────
def fetch_ticket_attachments(ticket_id: str) -> list:
    """
    Fetch list of attachments for a ticket.
    Returns list with: id, name, href (download URL), size.
    """
    try:
        headers = _get_headers()
        response = _session.get(
            f"{BASE_URL}/tickets/{ticket_id}/attachments",
            headers=headers,
            timeout=30,
        )

        if response.status_code == 204:
            return []

        if response.status_code != 200:
            print(f"[FETCHER ERROR] Attachments for {ticket_id}: {response.status_code}")
            return []

        data = response.json()
        attachments = data.get("data", [])

        result = []
        for att in attachments:
            result.append({
                "id": str(att.get("id", "")),
                "name": att.get("name", ""),
                "href": att.get("href", ""),
                "size": att.get("size", 0),
                "creatorId": str(att.get("creatorId", "")),
            })

        return result

    except Exception as e:
        print(f"[FETCHER ERROR] fetch_ticket_attachments({ticket_id}) failed: {e}")
        return []


# ───────────────────────────────────────────────────────────────
# Function 5: Download an attachment (images only)
# ───────────────────────────────────────────────────────────────
def download_attachment(attachment_url: str, attachment_id: str, filename: str = "") -> str:
    """
    Download an image attachment to ./temp_images/.
    Only downloads jpg, jpeg, png, gif, webp files.
    Returns local file path, or empty string if skipped/failed.
    """
    try:
        # Check file extension
        ext = os.path.splitext(filename)[1].lower() if filename else ""
        if ext not in IMAGE_EXTENSIONS:
            print(f"[FETCHER] Skipping non-image attachment: {filename}")
            return ""

        # Ensure temp_images directory exists
        os.makedirs(TEMP_IMAGES_DIR, exist_ok=True)

        # Download the file
        headers = _get_headers()
        response = _session.get(attachment_url, headers=headers, timeout=60, stream=True)

        if response.status_code != 200:
            print(f"[FETCHER ERROR] Download attachment {attachment_id}: {response.status_code}")
            return ""

        # Save to local file
        local_path = os.path.join(TEMP_IMAGES_DIR, f"{attachment_id}{ext}")
        with open(local_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        print(f"[FETCHER] Downloaded: {filename} → {local_path}")
        return local_path

    except Exception as e:
        print(f"[FETCHER ERROR] download_attachment({attachment_id}) failed: {e}")
        return ""


# ───────────────────────────────────────────────────────────────
# ASYNC: Fetch multiple ticket details concurrently for speed
# ───────────────────────────────────────────────────────────────
async def _fetch_single_detail(session: aiohttp.ClientSession, ticket_id: str, headers: dict) -> dict:
    """Fetch a single ticket's detail asynchronously."""
    try:
        async with session.get(
            f"{BASE_URL}/tickets/{ticket_id}",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            if response.status != 200:
                return {"id": ticket_id, "error": True}
            data = await response.json()
            return data
    except Exception as e:
        return {"id": ticket_id, "error": True, "message": str(e)}


async def _fetch_single_comments(session: aiohttp.ClientSession, ticket_id: str, headers: dict) -> dict:
    """Fetch a single ticket's comments asynchronously."""
    try:
        async with session.get(
            f"{BASE_URL}/tickets/{ticket_id}/comments",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            if response.status == 204:
                return {"ticket_id": ticket_id, "comments": []}
            if response.status != 200:
                return {"ticket_id": ticket_id, "comments": [], "error": True}
            data = await response.json()
            comments = data.get("data", [])
            result = []
            for comment in comments:
                result.append({
                    "id": str(comment.get("id", "")),
                    "content": comment.get("content", ""),
                    "contentType": comment.get("contentType", ""),
                    "author": comment.get("author", {}).get("name", "Unknown"),
                    "authorEmail": comment.get("author", {}).get("email", ""),
                    "createdTime": comment.get("createdTime", ""),
                    "isPublic": comment.get("isPublic", True),
                    "commentedBy": comment.get("commentedBy", ""),
                })
            return {"ticket_id": ticket_id, "comments": result}
    except Exception as e:
        return {"ticket_id": ticket_id, "comments": [], "error": str(e)}


async def _fetch_single_conversations(session: aiohttp.ClientSession, ticket_id: str, headers: dict) -> dict:
    """Fetch a single ticket's conversations (email thread) asynchronously."""
    try:
        async with session.get(
            f"{BASE_URL}/tickets/{ticket_id}/conversations",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            if response.status == 204:
                return {"ticket_id": ticket_id, "conversations": []}
            if response.status != 200:
                return {"ticket_id": ticket_id, "conversations": [], "error": True}
            data = await response.json()
            conversations = data.get("data", [])
            result = []
            for conv in conversations:
                # direction: "in" = received from customer, "out" = sent by agent
                direction = conv.get("direction", "") or conv.get("type", "")
                result.append({
                    "id": str(conv.get("id", "")),
                    "content": conv.get("content", ""),
                    "summary": conv.get("summary", ""),
                    "contentType": conv.get("contentType", ""),
                    "direction": direction,  # "in"/"received" = customer, "out"/"sent" = agent
                    "fromEmailAddress": conv.get("fromEmailAddress", ""),
                    "author": conv.get("author", {}).get("name", "") if isinstance(conv.get("author"), dict) else str(conv.get("author", "")),
                    "createdTime": conv.get("createdTime", ""),
                    "channel": conv.get("channel", ""),
                    "hasAttach": conv.get("hasAttach", False),
                })
            return {"ticket_id": ticket_id, "conversations": result}
    except Exception as e:
        return {"ticket_id": ticket_id, "conversations": [], "error": str(e)}


async def fetch_batch_details_and_comments(ticket_ids: list) -> dict:
    """
    Fetch details + comments + conversations for a batch of ticket IDs concurrently.
    Returns dict: { ticket_id: { "detail": {...}, "comments": [...], "conversations": [...] } }
    """
    access_token = get_valid_access_token()
    headers = _get_headers(access_token)
    # Remove Content-Type for aiohttp (it handles it)
    aio_headers = {
        "Authorization": headers["Authorization"],
        "orgId": headers["orgId"],
    }

    results = {}
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    async def bounded_detail(session, tid):
        async with semaphore:
            return await _fetch_single_detail(session, tid, aio_headers)

    async def bounded_comments(session, tid):
        async with semaphore:
            return await _fetch_single_comments(session, tid, aio_headers)

    async def bounded_conversations(session, tid):
        async with semaphore:
            return await _fetch_single_conversations(session, tid, aio_headers)

    async with aiohttp.ClientSession() as session:
        # Fire off all detail + comment + conversation requests at once
        detail_tasks = [bounded_detail(session, tid) for tid in ticket_ids]
        comment_tasks = [bounded_comments(session, tid) for tid in ticket_ids]
        conversation_tasks = [bounded_conversations(session, tid) for tid in ticket_ids]

        all_details = await asyncio.gather(*detail_tasks, return_exceptions=True)
        all_comments = await asyncio.gather(*comment_tasks, return_exceptions=True)
        all_conversations = await asyncio.gather(*conversation_tasks, return_exceptions=True)

    for i, tid in enumerate(ticket_ids):
        detail = all_details[i] if not isinstance(all_details[i], Exception) else {}
        comments_data = all_comments[i] if not isinstance(all_comments[i], Exception) else {"comments": []}
        conversations_data = all_conversations[i] if not isinstance(all_conversations[i], Exception) else {"conversations": []}

        results[tid] = {
            "detail": detail if isinstance(detail, dict) and not detail.get("error") else {},
            "comments": comments_data.get("comments", []) if isinstance(comments_data, dict) else [],
            "conversations": conversations_data.get("conversations", []) if isinstance(conversations_data, dict) else [],
        }

    return results


def fetch_batch_sync(ticket_ids: list) -> dict:
    """
    Synchronous wrapper for the async batch fetcher.
    Call this from main.py for fast concurrent fetching.
    """
    try:
        # Use asyncio.run() for top-level call
        return asyncio.run(fetch_batch_details_and_comments(ticket_ids))
    except Exception as e:
        print(f"[FETCHER ERROR] Batch fetch failed: {e}")
        # Fallback: fetch one by one
        results = {}
        for tid in ticket_ids:
            results[tid] = {
                "detail": fetch_ticket_detail(tid),
                "comments": fetch_ticket_comments(tid),
                "conversations": fetch_ticket_conversations(tid),
            }
        return results


# ───────────────────────────────────────────────────────────────
# FAST SCAN: Identify tickets that have images (async, high concurrency)
# ───────────────────────────────────────────────────────────────
def scan_tickets_for_images(ticket_ids: list, batch_size: int = 100) -> list:
    """
    Fast async scan to identify which tickets have images.
    Checks: description HTML for inline <img>, conversation hasAttach flags.
    Returns list of {ticket_id, thread_ids_with_attach} for tickets with images.
    Much faster than fetching + downloading everything per ticket.
    """
    import re as _re

    all_image_tickets = []

    for i in range(0, len(ticket_ids), batch_size):
        batch = ticket_ids[i : i + batch_size]
        b_num = (i // batch_size) + 1
        total_b = (len(ticket_ids) + batch_size - 1) // batch_size

        try:
            batch_data = asyncio.run(fetch_batch_details_and_comments(batch))
        except Exception as e:
            print(f"[SCAN ERROR] Batch {b_num}: {e}")
            continue

        found_in_batch = 0
        for tid in batch:
            data = batch_data.get(tid, {})
            has_images = False
            thread_ids_with_attach = []

            # Check 1: Inline <img> in ticket description
            desc = data.get("detail", {}).get("description", "") or ""
            if desc and extract_inline_image_urls(desc):
                has_images = True

            # Check 2: Conversation hasAttach flag OR inline images
            for conv in data.get("conversations", []):
                if conv.get("hasAttach", False):
                    thread_ids_with_attach.append(str(conv.get("id", "")))
                    has_images = True
                content = conv.get("content", "") or ""
                if content and extract_inline_image_urls(content):
                    has_images = True

            # Check 3: Comments with inline images
            for comment in data.get("comments", []):
                content = comment.get("content", "") or ""
                if content and extract_inline_image_urls(content):
                    has_images = True

            if has_images:
                all_image_tickets.append({
                    "ticket_id": tid,
                    "thread_ids_with_attach": thread_ids_with_attach,
                })
                found_in_batch += 1

        print(f"[SCAN] Batch {b_num}/{total_b}: {len(batch)} tickets scanned, {found_in_batch} with images")

    return all_image_tickets
