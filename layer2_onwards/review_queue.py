"""
review_queue.py — SQLite queue for pending Q&A reviews.

Stores every student question and generated answer for the review team.
Team can approve (👍) or correct (👎) each answer.
"""

import os
import sqlite3
import json
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_queue.db")

_conn = None


def _get_conn():
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _init_db()
    return _conn


def _init_db():
    _get_conn().executescript("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            
            -- Student input
            original_question TEXT,
            reformulated_question TEXT,
            subject TEXT,
            topic TEXT,
            ocr_texts TEXT,
            
            -- Retrieval
            confidence_score REAL,
            confidence_flag TEXT,
            sources_json TEXT,
            
            -- Generated answer
            generated_answer TEXT,
            
            -- Review outcome
            reviewed_at TEXT,
            reviewer_action TEXT,
            corrected_answer TEXT,
            
            -- Final answer sent to student
            final_answer TEXT
        );
        
        CREATE INDEX IF NOT EXISTS idx_reviews_status ON reviews(status);
        CREATE INDEX IF NOT EXISTS idx_reviews_created ON reviews(created_at);
    """)
    _get_conn().commit()


def add_review(
    original_question: str,
    reformulated_question: str,
    subject: str,
    topic: str,
    ocr_texts: list,
    confidence_score: float,
    confidence_flag: str,
    sources: list,
    generated_answer: str,
) -> int:
    """Add a new Q&A to the review queue. Returns the review ID."""
    conn = _get_conn()
    cur = conn.execute(
        """INSERT INTO reviews 
           (created_at, status, original_question, reformulated_question,
            subject, topic, ocr_texts, confidence_score, confidence_flag,
            sources_json, generated_answer)
           VALUES (?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().isoformat(),
            original_question,
            reformulated_question,
            subject,
            topic,
            json.dumps(ocr_texts or []),
            confidence_score,
            confidence_flag,
            json.dumps(sources or []),
            generated_answer,
        ),
    )
    conn.commit()
    return cur.lastrowid


def get_pending(limit: int = 50) -> list:
    """Get pending reviews (newest first)."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM reviews WHERE status = 'pending' ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_all(limit: int = 100) -> list:
    """Get all reviews (newest first)."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM reviews ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_by_id(review_id: int) -> dict:
    """Get a single review by ID."""
    conn = _get_conn()
    row = conn.execute("SELECT * FROM reviews WHERE id = ?", (review_id,)).fetchone()
    return dict(row) if row else None


def approve(review_id: int) -> bool:
    """Approve the generated answer (👍). Sets final_answer = generated_answer."""
    conn = _get_conn()
    review = get_by_id(review_id)
    if not review:
        return False
    conn.execute(
        """UPDATE reviews SET 
           status = 'approved', 
           reviewed_at = ?, 
           reviewer_action = 'approved',
           final_answer = generated_answer
           WHERE id = ?""",
        (datetime.now().isoformat(), review_id),
    )
    conn.commit()
    return True


def correct(review_id: int, corrected_answer: str) -> bool:
    """Reject generated answer and provide correction (👎)."""
    conn = _get_conn()
    review = get_by_id(review_id)
    if not review:
        return False
    conn.execute(
        """UPDATE reviews SET 
           status = 'corrected', 
           reviewed_at = ?, 
           reviewer_action = 'corrected',
           corrected_answer = ?,
           final_answer = ?
           WHERE id = ?""",
        (datetime.now().isoformat(), corrected_answer, corrected_answer, review_id),
    )
    conn.commit()
    return True


def get_stats() -> dict:
    """Get review queue stats."""
    conn = _get_conn()
    total = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM reviews WHERE status = 'pending'").fetchone()[0]
    approved = conn.execute("SELECT COUNT(*) FROM reviews WHERE status = 'approved'").fetchone()[0]
    corrected = conn.execute("SELECT COUNT(*) FROM reviews WHERE status = 'corrected'").fetchone()[0]
    return {
        "total": total,
        "pending": pending,
        "approved": approved,
        "corrected": corrected,
    }
