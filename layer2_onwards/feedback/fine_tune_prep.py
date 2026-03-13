"""
fine_tune_prep.py — Extract training pairs from failure_log for reranker fine-tuning.

Produces JSONL with:
  - query: the student question
  - positive: the corrected (human-approved) answer
  - negative: the original wrong answer

Usable for fine-tuning Cohere reranker or a local cross-encoder.
"""

import os
import sys
import json
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from feedback import failure_log


def extract_training_pairs(output_path: str = None) -> list[dict]:
    """
    Extract training pairs from unprocessed failure_log entries
    that have a corrected_answer and a new_point_id (fully resolved).

    Returns list of training dicts.
    """
    conn = failure_log._get_conn()
    rows = conn.execute(
        """SELECT * FROM failure_log
           WHERE processed = 0
             AND corrected_answer IS NOT NULL
             AND corrected_answer != ''
           ORDER BY created_at""",
    ).fetchall()

    pairs = []
    processed_ids = []

    for row in rows:
        r = dict(row)
        question = r.get("student_question_clean", "")
        wrong = r.get("wrong_answer", "")
        correct = r.get("corrected_answer", "")

        if not question or not correct:
            continue

        pair = {
            "query": question,
            "positive": correct,
            "negative": wrong if wrong else "",
            "review_id": r["review_id"],
            "created_at": r["created_at"],
        }
        pairs.append(pair)
        processed_ids.append(r["id"])

    if output_path and pairs:
        with open(output_path, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"Wrote {len(pairs)} training pairs to {output_path}")

    # Mark as processed
    if processed_ids:
        failure_log.mark_failures_processed(processed_ids)
        print(f"Marked {len(processed_ids)} failures as processed")

    return pairs


if __name__ == "__main__":
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(os.path.dirname(__file__), f"training_pairs_{ts}.jsonl")
    pairs = extract_training_pairs(out)
    print(f"Total pairs extracted: {len(pairs)}")
