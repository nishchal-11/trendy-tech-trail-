"""
api.py — Main FastAPI application for the student Q&A system.

Endpoints:
  POST /ask         — Student submits a question (text + optional images)
  GET  /dashboard   — Review dashboard UI
  GET  /             — Student-facing Q&A UI
  GET  /api/reviews  — List pending reviews (JSON)
  POST /api/reviews/{id}/approve  — Approve answer 👍
  POST /api/reviews/{id}/correct  — Correct answer 👎
  GET  /api/stats    — Review queue stats

Full pipeline:
  Layer 2: OCR + Query reformulation
  Layer 3: Qdrant retrieval + Cohere reranking
  Layer 4: Answer generation (Groq LLaMA 3.3 70B)
  Layer 5: Review dashboard + student frontend
"""

import os
import sys
import json
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional
from pydantic import BaseModel

# Add parent dir for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import ocr_handler
import query_reformulator
import retriever
import reranker
import answer_generator
import review_queue
from feedback import feedback_handler, failure_log

# ─── App Setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="TrendyTech Student Q&A",
    description="Ask questions, get answers from our knowledge base",
    version="2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (CSS/JS)
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Auto-send threshold: above this confidence, answer can go directly
AUTO_SEND_THRESHOLD = 0.92


# ─── Startup: Pre-load models
@app.on_event("startup")
async def startup():
    print("[API] Pre-loading EasyOCR model...")
    ocr_handler.preload()
    print("[API] Ready — all layers active!")


# ─── Student Frontend ─────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def student_page():
    html_path = os.path.join(TEMPLATES_DIR, "student.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


# ─── Dashboard Frontend ───────────────────────────────────────────────────────
@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page():
    html_path = os.path.join(TEMPLATES_DIR, "dashboard.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


# ─── Full Pipeline: /ask ──────────────────────────────────────────────────────
@app.post("/ask")
async def ask_question(
    question: Optional[str] = Form(None),
    images: list[UploadFile] = File(default=[]),
    llm_enabled: Optional[str] = Form("false"),
):
    """
    Full pipeline:
      L2: OCR images → combine → reformulate question
      L3: Retrieve from Qdrant (hybrid) → rerank with Cohere
      L4: Generate answer with Groq LLaMA 3.3 70B
      L5: Store in review queue
    """

    # ── Layer 2: OCR + Reformulation ──────────────────────────────────────────
    ocr_texts = []
    if images:
        for img in images:
            if img.filename:
                img_bytes = await img.read()
                if img_bytes:
                    text = ocr_handler.extract_text_from_image(img_bytes, img.filename)
                    if text:
                        ocr_texts.append(text)

    raw_question = (question or "").strip()

    if ocr_texts:
        ocr_combined = " | ".join(ocr_texts)
        if raw_question:
            raw_question = f"{raw_question}\n[From image: {ocr_combined}]"
        else:
            raw_question = f"[From image: {ocr_combined}]"

    if not raw_question:
        return {"success": False, "error": "Please provide a question (text or image)."}

    reformulated = query_reformulator.reformulate(raw_question)
    clean_q = reformulated["reformulated_question"]

    # ── Layer 3: Retrieval + Reranking ────────────────────────────────────────
    candidates = retriever.retrieve(clean_q)
    reranked = reranker.rerank(clean_q, candidates)

    top_results     = reranked["top_results"]
    confidence_score = reranked["confidence_score"]
    confidence_flag  = reranked["confidence_flag"]

    # ── Layer 4: Answer Generation ────────────────────────────────────────────
    answer = answer_generator.generate(
        clean_q, top_results, confidence_flag,
        confidence_score=confidence_score,
    )
    answer_text = answer["text"]
    llm_mode = answer["mode"]
    not_in_kb = answer.get("not_in_kb", False)

    # ── Layer 5: Store in review queue ────────────────────────────────────────
    sources_for_storage = []
    for r in top_results:
        payload = r.get("payload", {})
        q_data = payload.get("question", {})
        a_data = payload.get("answer", {})
        src_answer = a_data.get("text", a_data.get("full_text", "")) if isinstance(a_data, dict) else str(a_data)
        sources_for_storage.append({
            "id": r.get("id"),
            "ticket_id": str(payload.get("ticket_id", "")),
            "rerank_score": r.get("rerank_score", 0),
            "question_text": q_data.get("text", q_data.get("full_text", ""))[:200],
            "answer_text": src_answer[:300],
        })

    review_id = review_queue.add_review(
        original_question=question or "",
        reformulated_question=clean_q,
        subject=reformulated["subject"],
        topic=reformulated["topic"],
        ocr_texts=ocr_texts,
        confidence_score=confidence_score,
        confidence_flag=confidence_flag,
        sources=sources_for_storage,
        generated_answer=answer_text,
    )

    auto_sent = confidence_score >= AUTO_SEND_THRESHOLD
    if auto_sent:
        review_queue.approve(review_id)

    # ── Response ──────────────────────────────────────────────────────────────
    return {
        "success": True,
        "review_id": review_id,
        "original_question": question or "",
        "reformulated_question": clean_q,
        "subject": reformulated["subject"],
        "topic": reformulated["topic"],
        "ocr_texts": ocr_texts,
        "confidence_score": round(confidence_score, 3),
        "confidence_flag": confidence_flag,
        "answer": answer_text,
        "mode": llm_mode,
        "llm_mode": llm_mode,
        "not_in_kb": not_in_kb,
        "auto_approved": auto_sent,
        "sources": [
            {
                "question": s["question_text"],
                "score": round(s["rerank_score"], 3),
                "ticket_id": s["ticket_id"],
            }
            for s in sources_for_storage
        ],
    }


# ─── LLM-Only Search ──────────────────────────────────────────────────────────
@app.post("/ask-llm")
async def ask_llm_only(question: str = Form(...)):
    """
    LLM-only answer — uses full LLaMA training knowledge.
    Called when 'Search with LLM' button is clicked (question not in KB).
    """
    if not question.strip():
        return {"success": False, "error": "No question provided."}

    result = answer_generator.generate_llm_only(question.strip())
    return {
        "success": True,
        "answer": result["text"],
        "llm_mode": result["mode"],
    }


# ─── Dashboard API Routes ────────────────────────────────────────────────────
@app.get("/api/reviews")
async def list_reviews(status: Optional[str] = None, limit: int = 50):
    """List reviews — filter by status: pending, approved, corrected, or all."""
    if status == "pending":
        items = review_queue.get_pending(limit=limit)
    else:
        items = review_queue.get_all(limit=limit)
        if status and status != "all":
            items = [i for i in items if i["status"] == status]
    return {"reviews": items}


@app.get("/api/reviews/{review_id}")
async def get_review(review_id: int):
    item = review_queue.get_by_id(review_id)
    if not item:
        return {"error": "Not found"}
    return item


@app.post("/api/reviews/{review_id}/approve")
async def approve_review(review_id: int):
    review_data = review_queue.get_by_id(review_id)
    ok = review_queue.approve(review_id)
    if ok and review_data:
        try:
            feedback_handler.handle_like(review_id, review_data)
        except Exception as e:
            print(f"[FEEDBACK] Like logging failed (non-blocking): {e}")
    return {"success": ok}


class CorrectionRequest(BaseModel):
    corrected_answer: str


@app.post("/api/reviews/{review_id}/correct")
async def correct_review(review_id: int, body: CorrectionRequest):
    review_data = review_queue.get_by_id(review_id)
    ok = review_queue.correct(review_id, body.corrected_answer)
    if ok and review_data:
        try:
            result = feedback_handler.handle_dislike(review_id, review_data, body.corrected_answer)
            return {"success": ok, "feedback": result}
        except Exception as e:
            print(f"[FEEDBACK] Dislike processing failed (non-blocking): {e}")
    return {"success": ok}


@app.get("/api/stats")
async def stats():
    review_stats = review_queue.get_stats()
    try:
        fb_stats = failure_log.get_feedback_stats()
        review_stats.update(fb_stats)
    except Exception:
        pass
    return review_stats


@app.get("/api/feedback/stats")
async def feedback_stats():
    return failure_log.get_feedback_stats()


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
