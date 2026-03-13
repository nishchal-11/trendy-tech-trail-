"""
query_reformulator.py — Clean up messy student questions using Groq (LLaMA 3.3 70B).

Takes raw student input (possibly with OCR text appended) and:
  1. Rewrites the question clearly and formally
  2. Extracts subject and topic metadata for filtering

Uses Groq API — fast, free tier, LLaMA 3.3 70B.
Fallback: Mistral API if Groq fails.
"""

import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# Groq clients (2 keys for load balancing)
_groq_keys = [
    os.getenv("GROQ_API_KEY"),
    os.getenv("GROQ_API_KEY_2"),
]
_groq_clients = [Groq(api_key=k) for k in _groq_keys if k]
_current_key = 0

REFORMULATION_PROMPT = """You are a query reformulator for a student support system at a tech training institute.

The student has submitted a question. It may be poorly worded, have typos, broken grammar, or mixed language (English + Hindi/Hinglish).

Your job:
1. Rewrite the question clearly and formally in English, preserving the exact meaning.
2. If image OCR text is included (marked with [From image: ...]), incorporate that context into the question naturally.
3. Identify the subject area and specific topic.

IMPORTANT RULES:
- Do NOT answer the question. Only reformulate it.
- Keep technical terms, code references, and tool names exactly as-is.
- If the question is already clear, keep it mostly unchanged.
- If you cannot determine the subject/topic, use "General" and "Unknown".

Respond ONLY with valid JSON (no markdown, no code fences):
{
  "reformulated_question": "The clean, well-formed question",
  "subject": "Subject area (e.g., Python, Data Engineering, Machine Learning, SQL, Cloud, DevOps, Mathematics, General)",
  "topic": "Specific topic (e.g., Pandas DataFrames, Kafka Setup, Linear Regression, Docker Compose)"
}

Student's raw input:
"""


def reformulate(raw_question: str) -> dict:
    """
    Clean up a student question and extract metadata.
    
    Args:
        raw_question: raw student text (may include [From image: ...] OCR text)
    
    Returns:
        {
            "reformulated_question": str,
            "subject": str,
            "topic": str,
            "raw_question": str
        }
    """
    global _current_key

    if not raw_question or not raw_question.strip():
        return {
            "reformulated_question": "",
            "subject": "General",
            "topic": "Unknown",
            "raw_question": raw_question or "",
        }

    prompt = REFORMULATION_PROMPT + raw_question

    # Try each Groq key
    for attempt in range(len(_groq_clients)):
        idx = (_current_key + attempt) % len(_groq_clients)
        client = _groq_clients[idx]
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )

            text = response.choices[0].message.content.strip()
            _current_key = (idx + 1) % len(_groq_clients)  # rotate for next call

            # Strip markdown code fences if present
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
            if text.startswith("json"):
                text = text[4:].strip()

            result = json.loads(text)

            return {
                "reformulated_question": result.get("reformulated_question", raw_question),
                "subject": result.get("subject", "General"),
                "topic": result.get("topic", "Unknown"),
                "raw_question": raw_question,
            }

        except Exception as e:
            print(f"[REFORMULATOR] Groq key {idx} failed: {e}")
            continue

    # All Groq keys failed — fallback: return raw
    print(f"[REFORMULATOR ERROR] All providers failed")
    return {
        "reformulated_question": raw_question.strip(),
        "subject": "General",
        "topic": "Unknown",
        "raw_question": raw_question,
    }
