"""
weekly_report.py — Generate failure analysis report from failure_log.

Run manually or via scheduled job once a week to see:
  - Which topics have the most failures
  - Which Qdrant points keep getting downvoted
  - Topic areas with no good answers
"""

import os
import sys
import json
from datetime import datetime, timedelta
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from feedback import failure_log


def generate_report(days: int = 7) -> dict:
    """
    Generate a weekly failure analysis report.
    
    Returns dict with:
      - total_failures: count
      - top_failed_questions: most common failed question patterns
      - most_downvoted_points: which Qdrant points keep failing
      - failure_details: list of all failures in the period
    """
    conn = failure_log._get_conn()
    cutoff = (datetime.now() - timedelta(days=days)).isoformat()

    # All failures in the period
    rows = conn.execute(
        "SELECT * FROM failure_log WHERE created_at >= ? ORDER BY created_at DESC",
        (cutoff,),
    ).fetchall()
    failures = [dict(r) for r in rows]

    # Count question patterns
    question_counter = Counter()
    point_counter = Counter()
    for f in failures:
        q = f.get("student_question_clean", "")
        if q:
            # Normalize: lowercase, first 80 chars
            question_counter[q.lower()[:80]] += 1
        # Count which points keep failing
        try:
            pids = json.loads(f.get("retrieved_point_ids", "[]"))
            for pid in pids:
                if pid:
                    point_counter[str(pid)] += 1
        except (json.JSONDecodeError, TypeError):
            pass

    # Likes in period
    likes = conn.execute(
        "SELECT COUNT(*) FROM feedback_log WHERE created_at >= ?", (cutoff,),
    ).fetchone()[0]

    # Flagged points
    flagged = conn.execute(
        "SELECT COUNT(*) FROM flagged_points WHERE status = 'flagged'",
    ).fetchone()[0]

    report = {
        "period_days": days,
        "generated_at": datetime.now().isoformat(),
        "total_failures": len(failures),
        "total_likes": likes,
        "flagged_points": flagged,
        "accuracy_rate": round(likes / max(likes + len(failures), 1) * 100, 1),
        "top_failed_questions": question_counter.most_common(20),
        "most_downvoted_points": point_counter.most_common(20),
        "unprocessed_count": sum(1 for f in failures if not f.get("processed")),
    }

    return report


def print_report(days: int = 7):
    """Print a human-readable weekly report to console."""
    r = generate_report(days)
    print(f"\n{'='*60}")
    print(f"  WEEKLY FAILURE REPORT — Last {r['period_days']} days")
    print(f"  Generated: {r['generated_at'][:19]}")
    print(f"{'='*60}")
    print(f"  Total Likes:     {r['total_likes']}")
    print(f"  Total Dislikes:  {r['total_failures']}")
    print(f"  Accuracy Rate:   {r['accuracy_rate']}%")
    print(f"  Flagged Points:  {r['flagged_points']}")
    print(f"  Unprocessed:     {r['unprocessed_count']}")
    print()

    if r["top_failed_questions"]:
        print("  TOP FAILED QUESTIONS:")
        for q, count in r["top_failed_questions"][:10]:
            print(f"    [{count}x] {q}")
        print()

    if r["most_downvoted_points"]:
        print("  MOST DOWNVOTED POINTS:")
        for pid, count in r["most_downvoted_points"][:10]:
            print(f"    [{count}x] {pid[:20]}...")
        print()

    print(f"{'='*60}\n")


if __name__ == "__main__":
    print_report()
