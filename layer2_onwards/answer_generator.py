"""
answer_generator.py — Generate answers using Groq LLaMA 3.3 70B.

Three tiers based on confidence score:
  HIGH  (>= 0.80) — KB answer found. LLM cleans/formats it. No new info.
  MEDIUM (0.55–0.80) — Partial KB match. LLM uses KB as reference + own training knowledge.
  LOW   (< 0.55) — Not in KB. Returns not_in_kb flag → frontend shows "Search with LLM" button.

Separate LLM-only mode: Full LLaMA knowledge, no KB constraint.
"""

import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

_groq_keys = [
    os.getenv("GROQ_API_KEY"),
    os.getenv("GROQ_API_KEY_2"),
]
_groq_clients = [Groq(api_key=k) for k in _groq_keys if k]
_current_key = 0

# ── Confidence thresholds ────────────────────────────────────────────────────
HIGH_THRESHOLD   = 0.80   # Above this → answer IS in KB, just format it
LOW_THRESHOLD    = 0.55   # Below this → NOT in KB at all

# ── HIGH mode: KB answer exists, LLM only cleans/formats it ──────────────────
HIGH_PROMPT = """You are a support agent at TrendyTech, a Data Engineering training institute.

You are given the ORIGINAL support answer for a student's question. This answer is VERIFIED CORRECT.

Your ONLY job is to REFORMAT this answer for clarity and readability:
- Keep ALL the original information — do NOT remove any details, URLs, commands, or steps.
- Do NOT add any new information, steps, or advice that isn't in the original.
- Break the text into clean, readable sections with line breaks between paragraphs.
- If there are steps/instructions, format them as numbered steps (1. 2. 3.).
- If there are multiple points, use bullet points.
- Remove unnecessary filler like "Dear Student," and "Regards, Trendytech Team" — just give the answer content.
- Remove satisfaction survey text if present.
- Keep code snippets, commands, paths, URLs exactly as they are.
- Write naturally and clearly. Do NOT start with "Great question!" or filler phrases.
- Output ONLY the cleaned answer — no preamble, no "Here's the formatted version:"."""

# ── MEDIUM mode: partial match, synthesize from KB knowledge ────────────────
MEDIUM_PROMPT = """You are a support agent at TrendyTech, a Data Engineering training institute.
You are replying DIRECTLY to a student who asked a question.

IMPORTANT RULES:
- You are given some internal knowledge base entries below. Use them to form your answer.
- NEVER mention "references", "Ref 1", "Ref 2", "according to our records", or anything that reveals you are reading from a knowledge base. You ARE the support team — just answer directly.
- You may ONLY state information that appears in the knowledge provided. Do NOT invent steps or details.
- FORMAT properly:
  • Use numbered steps for procedures/instructions.
  • Use bullet points for lists of items.
  • Use short paragraphs with blank lines between them.
  • NEVER write one big wall-of-text paragraph.
- Include specific details — URLs, commands, paths, code snippets — exactly as given.
- Write naturally like a real support person — direct, clear, helpful.
- Do NOT start with filler like "Great question!" or "Sure!" — just answer.
- If the knowledge provided doesn't cover the student's question well, say: "This question requires further assistance. Please email support@trendytech.in."""

# ── LLM-ONLY mode: full knowledge, no KB constraint ─────────────────────────
LLM_ONLY_PROMPT = """You are an expert Data Engineering instructor at TrendyTech.

You have deep knowledge of: Spark, PySpark, Hadoop, Kafka, Airflow, Python, SQL, cloud platforms (AWS/GCP/Azure), data pipelines, ETL, machine learning, and all data engineering tools.

The student's question was NOT found in our knowledge base. Answer using your full training knowledge.

Rules:
- Give a COMPLETE, ACCURATE, and HELPFUL answer as a real expert would.
- FORMAT properly:
  • Use numbered steps for procedures/setup instructions.
  • Use bullet points for lists.
  • Use short paragraphs with blank lines between them.
  • Include code snippets, commands, or config examples when relevant.
  • NEVER write one big wall-of-text paragraph.
- Be technically accurate — this is a real student who needs working instructions.
- Write naturally and directly. No filler phrases.
- If something is TrendyTech-specific (enrollment, access, fees), mention the student should contact the team.
- Length: match the depth to the question complexity. 5-20 lines typical."""


# Phrases that indicate a "support-handled" answer — bypass LLM entirely
_SUPPORT_HANDLED_PHRASES = [
    "handled directly by the trendytech support team",
    "handled by the trendytech support team",
    "trendytech support team will take care",
    "support team will remove",
    "support team will resolve",
    "the team handles this on the backend",
    "contact support@trendytech.in or raise a support ticket",
    "resolved directly by the trendytech support team",
]


def _is_support_handled_answer(answer_text: str) -> bool:
    lower = answer_text.lower()
    return any(phrase in lower for phrase in _SUPPORT_HANDLED_PHRASES)


def _build_high_prompt(question: str, answer_text: str) -> str:
    """For HIGH confidence: give LLM the original answer to reformat."""
    return f"""Original support answer for this question:
---
{answer_text}
---

Student question: {question}

Reformat the above answer for clarity (keep ALL information, just make it readable):"""


def _build_medium_prompt(question: str, top_results: list) -> str:
    """For MEDIUM confidence: give LLM KB knowledge to answer from."""
    context_parts = []
    for i, r in enumerate(top_results, 1):
        q_text = r.get("question_text", "")
        a_text = r.get("answer_text", "")
        context_parts.append(f"---\nPast question: {q_text}\nAnswer given: {a_text}")

    context_block = "\n\n".join(context_parts)
    return f"""Internal knowledge base entries:
{context_block}
---

Student's question: {question}

Reply to the student directly:"""


def _call_llm(system_prompt: str, user_prompt: str, temperature: float,
              max_tokens: int = 1000) -> str | None:
    """Call Groq LLaMA with rotation across API keys."""
    global _current_key
    for attempt in range(len(_groq_clients)):
        idx = (_current_key + attempt) % len(_groq_clients)
        client = _groq_clients[idx]
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            answer = response.choices[0].message.content.strip()
            _current_key = (idx + 1) % len(_groq_clients)
            return answer
        except Exception as e:
            print(f"[GENERATOR] Groq key {idx} failed: {e}")
            continue
    return None


def generate(question: str, top_results: list, confidence_flag: str,
             llm_enabled: bool = False, confidence_score: float = 0.0) -> dict:
    """
    Generate answer based on confidence tier.

    Returns dict with keys: text, mode, not_in_kb
    """
    if not question:
        return {"text": "Could you rephrase your question?", "mode": "strict", "not_in_kb": False}

    if not top_results:
        return {"text": "", "mode": "not_in_kb", "not_in_kb": True}

    # ── Always: bypass LLM if top result is a human-corrected answer ──
    top_meta = top_results[0].get("payload", {}).get("metadata", {})
    if top_meta.get("source") == "human_corrected":
        corrected_answer = top_results[0].get("answer_text", "")
        if corrected_answer:
            return {"text": corrected_answer, "mode": "human_corrected", "not_in_kb": False}

    ref1_answer = top_results[0].get("answer_text", "")

    # ── Always: bypass LLM for support-handled placeholder answers ──
    if _is_support_handled_answer(ref1_answer):
        return {"text": ref1_answer, "mode": "strict", "not_in_kb": False}

    # ── TIER 1: HIGH confidence (>= 0.85) — answer IS in KB ──────────────
    if confidence_score >= HIGH_THRESHOLD:
        print(f"[GENERATOR] HIGH confidence ({confidence_score:.3f}) — reformatting KB answer")
        prompt = _build_high_prompt(question, ref1_answer)
        answer = _call_llm(HIGH_PROMPT, prompt, temperature=0.2, max_tokens=1200)
        if answer:
            return {"text": answer, "mode": "kb_high", "not_in_kb": False}
        # Fallback: return raw answer if LLM fails
        return {"text": ref1_answer, "mode": "kb_high", "not_in_kb": False}

    # ── TIER 2: MEDIUM confidence (0.55–0.80) — KB reference + LLM knowledge ─
    if confidence_score >= LOW_THRESHOLD:
        print(f"[GENERATOR] MEDIUM confidence ({confidence_score:.3f}) — KB + LLM knowledge")
        prompt = _build_medium_prompt(question, top_results)
        answer = _call_llm(MEDIUM_PROMPT, prompt, temperature=0.6, max_tokens=1200)
        if answer:
            return {"text": answer, "mode": "kb_medium", "not_in_kb": False}
        return {"text": ref1_answer, "mode": "kb_medium", "not_in_kb": False}

    # ── TIER 3: LOW confidence (< 0.55) — NOT in KB ─────────────────────
    print(f"[GENERATOR] LOW confidence ({confidence_score:.3f}) — not in KB")
    return {"text": "", "mode": "not_in_kb", "not_in_kb": True}


def generate_llm_only(question: str) -> dict:
    """
    LLM-only answer — full LLaMA training knowledge, no KB constraint.
    Called when user clicks "Search with LLM" button.
    """
    print(f"[GENERATOR] LLM-only mode for: {question[:80]}...")
    answer = _call_llm(
        LLM_ONLY_PROMPT,
        f"Student question: {question}\n\nAnswer:",
        temperature=0.7,
        max_tokens=1500,
    )
    if answer:
        return {"text": answer, "mode": "llm_only"}
    return {"text": "Having trouble generating an answer. Please try again.", "mode": "llm_only"}
