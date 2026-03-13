"""
qdrant_helper.py — Manage all Qdrant vector database operations.

Collection: qa_production
Vector size: 1024 (BAAI/bge-m3 output dimension)
Distance: Cosine
"""

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "qa_production")
VECTOR_SIZE = 1024  # bge-m3 output dimension

# Initialize Qdrant client
try:
    client = QdrantClient(url=QDRANT_URL, timeout=30)
    print(f"[QDRANT] Connected to {QDRANT_URL}")
except Exception as e:
    print(f"[QDRANT ERROR] Failed to connect: {e}")
    client = None


# ───────────────────────────────────────────────────────────────
# Function: Create collection if it doesn't exist
# ───────────────────────────────────────────────────────────────
def create_collection_if_not_exists():
    """Create the Qdrant collection if it doesn't already exist."""
    try:
        if client is None:
            print("[QDRANT ERROR] No client connection.")
            return False

        # Check existing collections
        collections = client.get_collections().collections
        collection_names = [c.name for c in collections]

        if QDRANT_COLLECTION_NAME in collection_names:
            print(f"[QDRANT] Collection '{QDRANT_COLLECTION_NAME}' already exists. Ready.")
            return True

        # Create new collection
        client.create_collection(
            collection_name=QDRANT_COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )
        print(f"[QDRANT] Collection '{QDRANT_COLLECTION_NAME}' created successfully. Ready.")
        return True

    except Exception as e:
        print(f"[QDRANT ERROR] create_collection_if_not_exists failed: {e}")
        return False


# ───────────────────────────────────────────────────────────────
# Function: Upsert (insert or update) a point
# ───────────────────────────────────────────────────────────────
def upsert_point(point_id: str, vector: list, payload: dict) -> bool:
    """
    Insert or update a point in the collection.
    Returns True on success, False on failure.
    """
    try:
        if client is None:
            print("[QDRANT ERROR] No client connection.")
            return False

        client.upsert(
            collection_name=QDRANT_COLLECTION_NAME,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            ],
        )
        return True

    except Exception as e:
        print(f"[QDRANT ERROR] upsert_point({point_id}) failed: {e}")
        return False


# ───────────────────────────────────────────────────────────────
# Function: Update only the payload of an existing point
# ───────────────────────────────────────────────────────────────
def update_payload(point_id: str, new_payload: dict) -> bool:
    """
    Update only the payload of an existing point (vector stays the same).
    Returns True on success, False on failure.
    """
    try:
        if client is None:
            print("[QDRANT ERROR] No client connection.")
            return False

        client.set_payload(
            collection_name=QDRANT_COLLECTION_NAME,
            payload=new_payload,
            points=[point_id],
        )
        return True

    except Exception as e:
        print(f"[QDRANT ERROR] update_payload({point_id}) failed: {e}")
        return False


# ───────────────────────────────────────────────────────────────
# Function: Batch upsert multiple points at once (FAST)
# ───────────────────────────────────────────────────────────────
def upsert_points_batch(points_list: list) -> bool:
    """
    Insert or update multiple points in one API call.
    points_list: list of dicts with keys: id, vector, payload
    Returns True on success, False on failure.
    """
    try:
        if client is None:
            print("[QDRANT ERROR] No client connection.")
            return False

        if not points_list:
            return True

        structs = [
            PointStruct(
                id=p["id"],
                vector=p["vector"],
                payload=p["payload"],
            )
            for p in points_list
        ]

        client.upsert(
            collection_name=QDRANT_COLLECTION_NAME,
            points=structs,
        )
        return True

    except Exception as e:
        print(f"[QDRANT ERROR] upsert_points_batch ({len(points_list)} points) failed: {e}")
        return False


# ───────────────────────────────────────────────────────────────
# Function: Search for similar vectors
# ───────────────────────────────────────────────────────────────
def search_similar(query_vector: list, top_k: int = 3, query_filter=None) -> list:
    """
    Search collection for most similar vectors.
    Returns list of results with: id, score, payload.
    """
    try:
        if client is None:
            print("[QDRANT ERROR] No client connection.")
            return []

        results = client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            query_filter=query_filter,
        ).points

        return results

    except Exception as e:
        print(f"[QDRANT ERROR] search_similar failed: {e}")
        return []


# ───────────────────────────────────────────────────────────────
# Function: Update BOTH vector AND payload of an existing point
# ───────────────────────────────────────────────────────────────
def update_vector_and_payload(point_id: str, new_vector: list, new_payload: dict) -> bool:
    """
    Update the vector + payload of an existing point IN PLACE.
    Upsert with same ID = atomic in-place update. NEVER deletes.
    """
    try:
        if client is None:
            return False
        client.upsert(
            collection_name=QDRANT_COLLECTION_NAME,
            points=[PointStruct(id=point_id, vector=new_vector, payload=new_payload)],
        )
        return True
    except Exception as e:
        print(f"[QDRANT ERROR] update_vector_and_payload({point_id}) failed: {e}")
        return False


# ───────────────────────────────────────────────────────────────
# Function: Find a point by ticket_id payload field
# ───────────────────────────────────────────────────────────────
def find_point_by_ticket_id(ticket_id: str) -> object:
    """
    Scroll with a payload filter to find the Qdrant point matching a ticket_id.
    Returns the point with payload (no vector), or None.
    """
    try:
        if client is None:
            return None
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        results, _ = client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            scroll_filter=Filter(
                must=[FieldCondition(key="ticket_id", match=MatchValue(value=str(ticket_id)))]
            ),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        return results[0] if results else None
    except Exception as e:
        print(f"[QDRANT ERROR] find_point_by_ticket_id({ticket_id}) failed: {e}")
        return None
