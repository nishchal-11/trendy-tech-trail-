"""
setup_db.py — Initialize the SQLite database for ingestion tracking.
Run this once before starting the pipeline, or let main.py call it automatically.
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ingestion_log.db")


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
        print("[SETUP] Database initialized successfully.")
    except Exception as e:
        print(f"[SETUP ERROR] Failed to initialize database: {e}")


if __name__ == "__main__":
    setup()
