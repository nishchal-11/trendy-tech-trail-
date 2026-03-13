"""
failure_log.py — SQLite operations for feedback_log, failure_log, and flagged_points tables.

Three tables:
  feedback_log    — tracks every 👍 like (question, point_id, timestamp, team_member)
  failure_log     — tracks every 👎 dislike (question, wrong_answer, correct_answer, processed flag)
  flagged_points  — tracks points that hit 5 downvotes and were moved to qa_flagged
"""

import os
import sqlite3
import json
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "feedback.db")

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
        CREATE TABLE IF NOT EXISTS feedback_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            review_id INTEGER,
            ticket_id TEXT,
            point_id TEXT,
            student_question TEXT,
            generated_answer TEXT,
            action TEXT NOT NULL DEFAULT 'liked',
            team_member TEXT DEFAULT 'team'
        );

        CREATE TABLE IF NOT EXISTS failure_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            review_id INTEGER,
            student_question_raw TEXT,
            student_question_clean TEXT,
            retrieved_point_ids TEXT,
            generated_answer TEXT,
            correct_answer TEXT,
            corrected_by TEXT DEFAULT 'team',
            status TEXT NOT NULL DEFAULT 'corrected',
            processed INTEGER NOT NULL DEFAULT 0,
            new_point_id TEXT
        );

        CREATE TABLE IF NOT EXISTS flagged_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            flagged_at TEXT NOT NULL,
            point_id TEXT NOT NULL,
            ticket_id TEXT,
            reason TEXT,
            downvotes INTEGER DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'flagged'
        );

        CREATE INDEX IF NOT EXISTS idx_feedback_action ON feedback_log(action);
        CREATE INDEX IF NOT EXISTS idx_failure_status ON failure_log(status);
        CREATE INDEX IF NOT EXISTS idx_failure_processed ON failure_log(processed);
        CREATE INDEX IF NOT EXISTS idx_flagged_status ON flagged_points(status);
    """)
    _get_conn().commit()


# ─── Feedback Log (Likes) ────────────────────────────────────────────────────

def log_like(review_id: int, ticket_id: str, point_id: str,
             student_question: str, generated_answer: str, team_member: str = "team") -> int:
    conn = _get_conn()
    cur = conn.execute(
        """INSERT INTO feedback_log 
           (created_at, review_id, ticket_id, point_id, student_question, generated_answer, action, team_member)
           VALUES (?, ?, ?, ?, ?, ?, 'liked', ?)""",
        (datetime.now().isoformat(), review_id, ticket_id, point_id,
         student_question, generated_answer, team_member),
    )
    conn.commit()
    return cur.lastrowid


# ─── Failure Log (Dislikes) ──────────────────────────────────────────────────

def log_failure(review_id: int, student_question_raw: str, student_question_clean: str,
                retrieved_point_ids: list, generated_answer: str, correct_answer: str,
                corrected_by: str = "team") -> int:
    conn = _get_conn()
    cur = conn.execute(
        """INSERT INTO failure_log
           (created_at, review_id, student_question_raw, student_question_clean,
            retrieved_point_ids, generated_answer, correct_answer, corrected_by, status, processed)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'corrected', 0)""",
        (datetime.now().isoformat(), review_id, student_question_raw, student_question_clean,
         json.dumps(retrieved_point_ids or []), generated_answer, correct_answer, corrected_by),
    )
    conn.commit()
    return cur.lastrowid


def update_failure_new_point(failure_id: int, new_point_id: str):
    conn = _get_conn()
    conn.execute(
        "UPDATE failure_log SET new_point_id = ?, status = 'indexed' WHERE id = ?",
        (new_point_id, failure_id),
    )
    conn.commit()


def get_unprocessed_failures(limit: int = 500) -> list:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM failure_log WHERE processed = 0 AND correct_answer IS NOT NULL ORDER BY created_at ASC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def mark_failures_processed(failure_ids: list):
    conn = _get_conn()
    placeholders = ",".join("?" * len(failure_ids))
    conn.execute(f"UPDATE failure_log SET processed = 1 WHERE id IN ({placeholders})", failure_ids)
    conn.commit()


# ─── Flagged Points ──────────────────────────────────────────────────────────

def log_flagged_point(point_id: str, ticket_id: str, downvotes: int, reason: str = "auto_flagged_5_downvotes"):
    conn = _get_conn()
    conn.execute(
        """INSERT INTO flagged_points (flagged_at, point_id, ticket_id, reason, downvotes, status)
           VALUES (?, ?, ?, ?, ?, 'flagged')""",
        (datetime.now().isoformat(), point_id, ticket_id, reason, downvotes),
    )
    conn.commit()


def get_flagged_points(status: str = "flagged") -> list:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM flagged_points WHERE status = ? ORDER BY flagged_at DESC", (status,),
    ).fetchall()
    return [dict(r) for r in rows]


def resolve_flagged_point(point_id: str, new_status: str = "resolved"):
    conn = _get_conn()
    conn.execute(
        "UPDATE flagged_points SET status = ? WHERE point_id = ?", (new_status, point_id),
    )
    conn.commit()


# ─── Stats ────────────────────────────────────────────────────────────────────

def get_feedback_stats() -> dict:
    conn = _get_conn()
    total_likes = conn.execute("SELECT COUNT(*) FROM feedback_log WHERE action = 'liked'").fetchone()[0]
    total_dislikes = conn.execute("SELECT COUNT(*) FROM failure_log").fetchone()[0]
    unprocessed = conn.execute("SELECT COUNT(*) FROM failure_log WHERE processed = 0").fetchone()[0]
    flagged = conn.execute("SELECT COUNT(*) FROM flagged_points WHERE status = 'flagged'").fetchone()[0]
    return {
        "total_likes": total_likes,
        "total_dislikes": total_dislikes,
        "unprocessed_failures": unprocessed,
        "flagged_points": flagged,
    }
