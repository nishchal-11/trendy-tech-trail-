"""
rephraser.py — Multi-API round-robin LLM rephraser for cleaning Q&A before embedding.

LOAD-BALANCED across 5 API providers:
  1. Groq #1 (LLaMA 3.3 70B) — free tier
  2. Groq #2 (LLaMA 3.3 70B) — free tier (separate key)
  3. Mistral #1 (mistral-small-latest) — paid, fast
  4. Mistral #2 (mistral-small-latest) — paid, fast
  5. Mistral #3 (mistral-small-latest) — paid, fast

Round-robin cycling with automatic failover:
  - Cycles through providers in order
  - If one hits rate limit / error → cooldown for 60s, skip to next
  - Thread-safe with lock on provider selection
"""

import os
import re
import time
import json
import threading
from dotenv import load_dotenv
from groq import Groq
from mistralai import Mistral

load_dotenv()

# ─── API Keys ───
GROQ_API_KEY_1 = os.getenv("GROQ_API_KEY")
GROQ_API_KEY_2 = os.getenv("GROQ_API_KEY_2")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_API_KEY_2 = os.getenv("MISTRAL_API_KEY_2")
MISTRAL_API_KEY_3 = os.getenv("MISTRAL_API_KEY_3")
MISTRAL_API_KEY_4 = os.getenv("MISTRAL_API_KEY_4")
MISTRAL_API_KEY_5 = os.getenv("MISTRAL_API_KEY_5")

# ─── Provider configs ───
PROVIDERS = []


def _init_providers():
    """Initialize all available LLM providers."""
    global PROVIDERS

    # Groq #1
    if GROQ_API_KEY_1:
        try:
            client = Groq(api_key=GROQ_API_KEY_1)
            PROVIDERS.append({
                "name": "Groq-1",
                "client": client,
                "type": "groq",
                "model": "llama-3.3-70b-versatile",
                "fallback_model": "llama-3.1-8b-instant",
                "cooldown_until": 0,
            })
            print("[REPHRASER] ✓ Groq #1 initialized")
        except Exception as e:
            print(f"[REPHRASER] ✗ Groq #1 failed: {e}")

    # Groq #2
    if GROQ_API_KEY_2:
        try:
            client = Groq(api_key=GROQ_API_KEY_2)
            PROVIDERS.append({
                "name": "Groq-2",
                "client": client,
                "type": "groq",
                "model": "llama-3.3-70b-versatile",
                "fallback_model": "llama-3.1-8b-instant",
                "cooldown_until": 0,
            })
            print("[REPHRASER] ✓ Groq #2 initialized")
        except Exception as e:
            print(f"[REPHRASER] ✗ Groq #2 failed: {e}")

    # Mistral #1
    if MISTRAL_API_KEY:
        try:
            client = Mistral(api_key=MISTRAL_API_KEY)
            PROVIDERS.append({
                "name": "Mistral-1",
                "client": client,
                "type": "mistral",
                "model": "mistral-small-latest",
                "fallback_model": "mistral-small-latest",
                "cooldown_until": 0,
            })
            print("[REPHRASER] ✓ Mistral #1 initialized")
        except Exception as e:
            print(f"[REPHRASER] ✗ Mistral #1 failed: {e}")

    # Mistral #2
    if MISTRAL_API_KEY_2:
        try:
            client = Mistral(api_key=MISTRAL_API_KEY_2)
            PROVIDERS.append({
                "name": "Mistral-2",
                "client": client,
                "type": "mistral",
                "model": "mistral-small-latest",
                "fallback_model": "mistral-small-latest",
                "cooldown_until": 0,
            })
            print("[REPHRASER] ✓ Mistral #2 initialized")
        except Exception as e:
            print(f"[REPHRASER] ✗ Mistral #2 failed: {e}")

    # Mistral #3
    if MISTRAL_API_KEY_3:
        try:
            client = Mistral(api_key=MISTRAL_API_KEY_3)
            PROVIDERS.append({
                "name": "Mistral-3",
                "client": client,
                "type": "mistral",
                "model": "mistral-small-latest",
                "fallback_model": "mistral-small-latest",
                "cooldown_until": 0,
            })
            print("[REPHRASER] ✓ Mistral #3 initialized")
        except Exception as e:
            print(f"[REPHRASER] ✗ Mistral #3 failed: {e}")

    # Mistral #4
    if MISTRAL_API_KEY_4:
        try:
            client = Mistral(api_key=MISTRAL_API_KEY_4)
            PROVIDERS.append({
                "name": "Mistral-4",
                "client": client,
                "type": "mistral",
                "model": "mistral-small-latest",
                "fallback_model": "mistral-small-latest",
                "cooldown_until": 0,
            })
            print("[REPHRASER] ✓ Mistral #4 initialized")
        except Exception as e:
            print(f"[REPHRASER] ✗ Mistral #4 failed: {e}")
    # Mistral #5
    if MISTRAL_API_KEY_5:
        try:
            client = Mistral(api_key=MISTRAL_API_KEY_5)
            PROVIDERS.append({
                "name": "Mistral-5",
                "client": client,
                "type": "mistral",
                "model": "mistral-small-latest",
                "fallback_model": "mistral-small-latest",
                "cooldown_until": 0,
            })
            print("[REPHRASER] \u2713 Mistral #5 initialized")
        except Exception as e:
            print(f"[REPHRASER] \u2717 Mistral #5 failed: {e}")
    if not PROVIDERS:
        print("[REPHRASER] ⚠ NO providers available! Rephrasing will be skipped.")


# Initialize on module load
_init_providers()

# ─── Round-robin state (thread-safe) ───
_provider_index = 0
_provider_lock = threading.Lock()
COOLDOWN_SECONDS = 60  # How long to skip a rate-limited provider


def _get_next_provider() -> dict:
    """Get the next available provider using round-robin. Thread-safe."""
    global _provider_index

    if not PROVIDERS:
        return None

    with _provider_lock:
        now = time.time()
        # Try each provider once, cycling through
        for _ in range(len(PROVIDERS)):
            provider = PROVIDERS[_provider_index]
            _provider_index = (_provider_index + 1) % len(PROVIDERS)

            if now >= provider["cooldown_until"]:
                return provider

        # All providers on cooldown — return the one with shortest remaining cooldown
        best = min(PROVIDERS, key=lambda p: p["cooldown_until"])
        wait = best["cooldown_until"] - now
        if wait > 0:
            print(f"[REPHRASER] All providers on cooldown, waiting {wait:.0f}s for {best['name']}...")
            time.sleep(wait)
        return best


def _extract_json(text: str) -> dict:
    """Robustly extract JSON from LLM response, even if wrapped in markdown or extra text."""
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Regex: find first { ... } that contains "question" and "answer"
    match = re.search(r'\{[^{}]*"question"\s*:\s*".*?"[^{}]*"answer"\s*:\s*".*?"[^{}]*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Last resort: find any JSON object
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise json.JSONDecodeError("No valid JSON found", text, 0)


def _mark_provider_cooldown(provider: dict, seconds: int = None):
    """Put a provider on cooldown after rate limit."""
    cd = seconds if seconds else COOLDOWN_SECONDS
    provider["cooldown_until"] = time.time() + cd
    print(f"[REPHRASER] {provider['name']} on cooldown for {cd}s")


def _call_llm(provider: dict, system_prompt: str, user_prompt: str, use_fallback: bool = False) -> str:
    """Call an LLM provider. Returns response text or raises exception."""
    model = provider["fallback_model"] if use_fallback else provider["model"]
    ptype = provider["type"]

    if ptype == "groq":
        response = provider["client"].chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )
        if response and response.choices:
            return response.choices[0].message.content.strip()
        return ""

    elif ptype == "mistral":
        response = provider["client"].chat.complete(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )
        if response and response.choices:
            return response.choices[0].message.content.strip()
        return ""

    return ""


# ─── System prompt (shared across all providers) ───
SYSTEM_PROMPT = (
    "You are an expert at restructuring educational support tickets into clean Q&A pairs. "
    "You will receive a raw support ticket from a Data Engineering training platform (TrendyTech). "
    "Your job is to:\n"
    "1. Extract and REPHRASE the student's question into a clear, complete, well-written question. "
    "Fix grammar, typos, and make it searchable. Keep the original meaning intact.\n"
    "2. Extract and REPHRASE the agent's answer — but DO NOT over-simplify or shorten it. "
    "PRESERVE ALL technical details, steps, commands, formulas, code snippets, URLs, and explanations. "
    "The rephrased answer should be roughly the SAME LENGTH or LONGER than the original. "
    "Clean up formatting and grammar, but keep every piece of technical content.\n\n"
    "IMPORTANT RULES:\n"
    "- NEVER summarize or condense the answer. Keep ALL details — every step, every command, every formula.\n"
    "- If the answer has numbered steps, keep them as numbered steps.\n"
    "- If the answer has code, commands, or formulas (like hash(100) % 10 = 4), keep them EXACTLY.\n"
    "- Keep all technical accuracy — never change the meaning\n"
    "- Make both question and answer standalone (someone reading just this Q&A should understand fully)\n"
    "- If the question or answer references an image, include the image description inline\n"
    "- Remove only truly irrelevant content: greetings (Hi, Hello, Dear Student), sign-offs, "
    "user-agent strings, referrer URLs, email signatures. Keep everything else.\n\n"
    "CRITICAL — NEVER FABRICATE:\n"
    "- If the agent's reply is VAGUE or just an action note (e.g. 'devices removed', 'issue resolved', "
    "'please close the ticket', 'moved to technical team', 'access granted', 'reset done'), "
    "DO NOT invent steps, UI instructions, or procedures that are NOT in the original answer.\n"
    "- For such vague answers, write: 'This issue was resolved directly by the TrendyTech support team. "
    "For similar issues, please contact support@trendytech.in or raise a support ticket, "
    "and the team will resolve it for you.'\n"
    "- ONLY include steps/instructions that are EXPLICITLY written in the original agent reply.\n\n"
    "- Respond ONLY with valid JSON in this exact format:\n"
    '{"question": "the rephrased question", "answer": "the detailed rephrased answer"}\n'
    "- No markdown, no extra text, ONLY the JSON object"
)


# ───────────────────────────────────────────────────────────────
# Function: Rephrase a full ticket (round-robin across all APIs)
# ───────────────────────────────────────────────────────────────
def rephrase_ticket(
    subject: str,
    description: str,
    question_text: str,
    answer_text: str,
    question_captions: list = None,
    answer_captions: list = None,
) -> dict:
    """
    Send the entire ticket context to an LLM (round-robin across providers)
    and get back a clean, well-structured question and comprehensive answer.

    Returns:
        {"question": "clean rephrased question", "answer": "clean comprehensive answer"}
    Falls back to originals if all LLMs fail.
    """
    if not PROVIDERS:
        return {"question": question_text, "answer": answer_text}

    # Build context
    context_parts = [f"TICKET SUBJECT: {subject}"]
    if description:
        context_parts.append(f"TICKET DESCRIPTION: {description}")
    context_parts.append(f"STUDENT'S QUESTION/MESSAGE:\n{question_text}")
    if question_captions:
        caps = "\n".join([f"  - [Image]: {cap}" for cap in question_captions if cap])
        if caps:
            context_parts.append(f"IMAGES ATTACHED TO QUESTION:\n{caps}")
    context_parts.append(f"AGENT'S ANSWER/REPLY:\n{answer_text}")
    if answer_captions:
        caps = "\n".join([f"  - [Image]: {cap}" for cap in answer_captions if cap])
        if caps:
            context_parts.append(f"IMAGES ATTACHED TO ANSWER:\n{caps}")
    full_context = "\n\n".join(context_parts)

    # Try up to len(PROVIDERS) * 2 times (each provider gets primary + fallback model attempt)
    max_attempts = len(PROVIDERS) * 2
    for attempt in range(max_attempts):
        provider = _get_next_provider()
        if not provider:
            break

        use_fallback = attempt >= len(PROVIDERS)  # After first round, use fallback models

        try:
            result_text = _call_llm(provider, SYSTEM_PROMPT, full_context, use_fallback=use_fallback)

            if not result_text:
                continue

            # Parse JSON response — robust extraction
            parsed = _extract_json(result_text)
            rephrased_q = parsed.get("question", question_text)
            rephrased_a = parsed.get("answer", answer_text)

            if len(rephrased_q.strip()) < 5:
                rephrased_q = question_text
            if len(rephrased_a.strip()) < 5:
                rephrased_a = answer_text

            model_used = provider.get("fallback_model") if use_fallback else provider.get("model")
            print(f"[REPHRASER] ✓ {provider['name']} ({model_used})")
            return {"question": rephrased_q, "answer": rephrased_a}

        except json.JSONDecodeError as e:
            print(f"[REPHRASER] {provider['name']} JSON parse failed, trying next...")
            continue

        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str or "rate limit" in err_str.lower():
                _mark_provider_cooldown(provider, COOLDOWN_SECONDS)
                continue
            elif "401" in err_str or "invalid_api_key" in err_str or "Unauthorized" in err_str:
                _mark_provider_cooldown(provider, 3600)  # Bad key — disable for 1 hour
                print(f"[REPHRASER] ✗ {provider['name']} auth failed — disabled for 1h")
                continue
            else:
                print(f"[REPHRASER] {provider['name']} error: {err_str[:100]}")
                continue

    # All providers failed — return originals
    print("[REPHRASER] ⚠ All providers failed, returning originals")
    return {"question": question_text, "answer": answer_text}


# ───────────────────────────────────────────────────────────────
# Function: Rephrase just a question (standalone, round-robin)
# ───────────────────────────────────────────────────────────────
def rephrase_question(question_text: str) -> str:
    """Rephrase a single question using round-robin. Falls back to original."""
    if not PROVIDERS or not question_text.strip():
        return question_text

    sys_prompt = (
        "Rephrase this student question into a clear, complete, well-written question. "
        "Fix grammar and typos. Keep the original meaning. "
        "Reply with ONLY the rephrased question, nothing else."
    )

    for attempt in range(len(PROVIDERS)):
        provider = _get_next_provider()
        if not provider:
            break
        try:
            result = _call_llm(provider, sys_prompt, question_text)
            if result and len(result) >= 5:
                return result
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str:
                _mark_provider_cooldown(provider)
            continue

    return question_text


# ───────────────────────────────────────────────────────────────
# Function: Rephrase just an answer (standalone, round-robin)
# ───────────────────────────────────────────────────────────────
def rephrase_answer(answer_text: str) -> str:
    """Rephrase a single answer using round-robin. Falls back to original."""
    if not PROVIDERS or not answer_text.strip():
        return answer_text

    sys_prompt = (
        "Rephrase this support agent answer into a clear, comprehensive, "
        "well-structured response. Keep all technical details. "
        "Reply with ONLY the rephrased answer, nothing else."
    )

    for attempt in range(len(PROVIDERS)):
        provider = _get_next_provider()
        if not provider:
            break
        try:
            result = _call_llm(provider, sys_prompt, answer_text)
            if result and len(result) >= 5:
                return result
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str:
                _mark_provider_cooldown(provider)
            continue

    return answer_text
