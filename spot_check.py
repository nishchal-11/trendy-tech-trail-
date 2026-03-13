"""Spot-check 20 random candidate tickets against Zoho — verifying CONFIRMED private-only."""
import os, json, random, sys, re, requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from dotenv import load_dotenv; load_dotenv()
from qdrant_client import QdrantClient
from zoho_auth import get_valid_access_token

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
ZOHO_ORG_ID = os.getenv("ZOHO_ORG_ID")
BASE = "https://desk.zoho.in/api/v1"
SUPPORT_AUTHORS = {"technical-support", "technicalsupport"}
SUPPORT_EMAIL_PATTERNS = ["technicalsupport@", "trendytech", "support@"]

def strip_html(text):
    if not text: return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()

def is_support_reply(conv):
    author = conv.get("author", {})
    name = (author.get("name", "") if isinstance(author, dict) else str(author)).lower().strip()
    email = (conv.get("fromEmailAddress", "") or "").lower()
    if name in SUPPORT_AUTHORS: return True
    for p in SUPPORT_EMAIL_PATTERNS:
        if p in email: return True
    return False

client = QdrantClient(url=QDRANT_URL, timeout=30)
token = get_valid_access_token()
h = {"Authorization": f"Zoho-oauthtoken {token}", "orgId": ZOHO_ORG_ID, "Content-Type": "application/json"}

# Scroll — find candidates
candidates = []
offset = None
while True:
    pts, nxt = client.scroll("qa_production", limit=250, offset=offset, with_payload=True, with_vectors=False)
    for p in pts:
        ans = (p.payload or {}).get("answer", {})
        if isinstance(ans, dict) and len((ans.get("original_text") or "").strip()) < 5:
            tid = str((p.payload or {}).get("ticket_id", ""))
            if tid and tid != "0":
                candidates.append({"point_id": p.id, "ticket_id": tid, "payload": p.payload})
    if nxt is None: break
    offset = nxt

print(f"Total candidates: {len(candidates)}")

# Apply the EXACT same 4-signal filter
confirmed = []
rejected_reasons = {}
unique_seen = set()
for cand in candidates:
    tid = cand["ticket_id"]
    if tid in unique_seen: continue
    unique_seen.add(tid)
    
    # Check conversations
    r1 = requests.get(f"{BASE}/tickets/{tid}/conversations", headers=h, params={"limit": 50}, timeout=15)
    if r1.status_code == 200:
        convs = r1.json().get("data", [])
        if any((c.get("direction") or "").lower() in ("out", "sent") for c in convs):
            rejected_reasons["has_outbound"] = rejected_reasons.get("has_outbound", 0) + 1
            continue
        if any((c.get("direction") or "").lower() == "in" and is_support_reply(c) for c in convs):
            rejected_reasons["support_portal"] = rejected_reasons.get("support_portal", 0) + 1
            continue
    elif r1.status_code != 204:
        continue
    
    # Check comments
    r2 = requests.get(f"{BASE}/tickets/{tid}/comments", headers=h, timeout=15)
    if r2.status_code == 200:
        comms = r2.json().get("data", [])
        has_private = any(c.get("isPublic") is False for c in comms)
        has_public = any(c.get("isPublic") is True or c.get("isPublic") is None for c in comms)
        if not has_private:
            rejected_reasons["no_private"] = rejected_reasons.get("no_private", 0) + 1
            continue
        if has_public:
            rejected_reasons["has_public_comment"] = rejected_reasons.get("has_public_comment", 0) + 1
            continue
    elif r2.status_code == 204:
        rejected_reasons["no_comments"] = rejected_reasons.get("no_comments", 0) + 1
        continue
    else:
        continue
    
    confirmed.append(cand)
    
    # Stop after we verify enough to get 20 confirmed samples
    if len(confirmed) >= 20:
        break

print(f"\nGot {len(confirmed)} confirmed samples. Partial rejection counts: {rejected_reasons}")
print(f"\n{'='*70}")
print("DETAILED VIEW OF 20 CONFIRMED PRIVATE-ONLY TICKETS:")

for i, cand in enumerate(confirmed, 1):
    tid = cand["ticket_id"]
    q_text = (cand["payload"].get("question", {}).get("text", "") or "")[:100]
    a_text = (cand["payload"].get("answer", {}).get("text", "") or "")[:100]

    print(f"\n--- #{i} Ticket {tid} ---")
    print(f"  QUESTION: {q_text}")
    print(f"  FABRICATED ANSWER: {a_text}")

    r1 = requests.get(f"{BASE}/tickets/{tid}/conversations", headers=h, params={"limit": 50}, timeout=15)
    if r1.status_code == 200:
        convs = r1.json().get("data", [])
        for c in convs:
            d = (c.get("direction") or "").lower()
            author = c.get("author", {})
            name = author.get("name", "") if isinstance(author, dict) else str(author)
            email = (c.get("fromEmailAddress", "") or "")
            content = strip_html(c.get("content") or c.get("summary") or "")[:100]
            print(f"  CONV [{d.upper():>8}] author={name} email={email}")
            print(f"       content: {content}")
    elif r1.status_code == 204:
        print(f"  CONV: none (204)")

    r2 = requests.get(f"{BASE}/tickets/{tid}/comments", headers=h, timeout=15)
    if r2.status_code == 200:
        comms = r2.json().get("data", [])
        for c in comms:
            pub = "PUBLIC" if c.get("isPublic") else "PRIVATE"
            author = c.get("author", {})
            name = author.get("name", "") if isinstance(author, dict) else str(author)
            content = strip_html(c.get("content") or "")[:100]
            print(f"  COMMENT [{pub}] {name}: {content}")
    elif r2.status_code == 204:
        print(f"  COMMENTS: none (204)")

print(f"\n{'='*70}")
print("DONE — Every ticket above should show ONLY private comments and NO support replies")
