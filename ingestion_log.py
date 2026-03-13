"""
ingestion_log.py — SQLite tracker to make ingestion resumable.

Tracks which tickets have been processed, allowing the pipeline
to resume from where it left off if it crashes.
"""

import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ingestion_log.db")


# ───────────────────────────────────────────────────────────────
# Function: Initialize the database
# ───────────────────────────────────────────────────────────────
def setup():
    """Create the ingestion_log table if it doesn't exist."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_log (
                ticket_id TEXT PRIMARY KEY,
                qdrant_id TEXT,
                status TEXT,
                error TEXT,
                processed_at TEXT
            )
        """)
        conn.commit()
        conn.close()
        print("[LOG] Ingestion log database ready.")
    except Exception as e:
        print(f"[LOG ERROR] setup failed: {e}")


# ───────────────────────────────────────────────────────────────
# Function: Check if a ticket has already been processed
# ───────────────────────────────────────────────────────────────
def is_processed(ticket_id: str) -> bool:
    """Return True if ticket has been successfully processed."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM ingestion_log WHERE ticket_id = ? AND status = 'done'",
            (str(ticket_id),),
        )
        result = cursor.fetchone()
        conn.close()
        return result is not None
    except Exception as e:
        print(f"[LOG ERROR] is_processed({ticket_id}) failed: {e}")
        return False


# ───────────────────────────────────────────────────────────────
# Function: Mark a ticket as successfully processed
# ───────────────────────────────────────────────────────────────
def mark_done(ticket_id: str, qdrant_id: str):
    """Record that a ticket was successfully processed."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO ingestion_log VALUES (?, ?, ?, ?, ?)",
            (str(ticket_id), str(qdrant_id), "done", "", datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[LOG ERROR] mark_done({ticket_id}) failed: {e}")


# ───────────────────────────────────────────────────────────────
# Function: Mark a ticket as failed
# ───────────────────────────────────────────────────────────────
def mark_failed(ticket_id: str, error_message: str):
    """Record that a ticket processing failed."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO ingestion_log VALUES (?, ?, ?, ?, ?)",
            (str(ticket_id), "", "failed", str(error_message)[:500], datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[LOG ERROR] mark_failed({ticket_id}) failed: {e}")


# ───────────────────────────────────────────────────────────────
# Function: Get statistics
# ───────────────────────────────────────────────────────────────
def get_stats() -> dict:
    """Return counts of done, failed, and total processed tickets."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM ingestion_log WHERE status = 'done'")
        done = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM ingestion_log WHERE status = 'failed'")
        failed = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM ingestion_log")
        total = cursor.fetchone()[0]

        conn.close()
        return {"done": done, "failed": failed, "total": total}

    except Exception as e:
        print(f"[LOG ERROR] get_stats failed: {e}")
        return {"done": 0, "failed": 0, "total": 0}
