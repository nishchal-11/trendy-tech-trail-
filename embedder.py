"""
embedder.py — Generate embeddings using sentence-transformers BAAI/bge-m3 LOCALLY.

Runs on GPU if available, falls back to CPU.
Model is downloaded once (~2GB) and cached permanently.
Output dimension: 1024-dimensional vectors.
"""

import os
import threading
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_ID = "BAAI/bge-m3"
MAX_WORDS = 512

# Thread lock — model isn't always thread-safe for concurrent calls
_embed_lock = threading.Lock()

# Load model once at module import (downloads if not cached)
_device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[EMBEDDER] Loading {MODEL_ID} locally on {_device.upper()} (downloads once if not cached)...")
_model = None
try:
    kwargs = {}
    if _device == "cuda":
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    _model = SentenceTransformer(MODEL_ID, device=_device, **kwargs)
except Exception as e:
    print(f"[EMBEDDER ERROR] Failed to load model: {e}")

if _model is not None:
    vram_info = ""
    if _device == "cuda":
        used = torch.cuda.memory_allocated() / 1024**2
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        vram_info = f" VRAM: {used:.0f}/{total:.0f} MB."
    print(f"[EMBEDDER] Model loaded OK. Device: {_device.upper()}.{vram_info} Dim: {_model.get_sentence_embedding_dimension()}")


def _truncate(text: str) -> str:
    words = text.split()
    return " ".join(words[:MAX_WORDS]) if len(words) > MAX_WORDS else text


def get_embedding(text: str) -> list:
    """
    Get 1024-dim embedding vector for a text string using local BAAI/bge-m3.
    Thread-safe. Returns list of floats, or [0.0]*1024 on failure.
    """
    try:
        if _model is None:
            return [0.0] * 1024
        if not text or not text.strip():
            return [0.0] * 1024

        text = _truncate(text)
        with _embed_lock:
            vec = _model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    except Exception as e:
        print(f"[EMBEDDER ERROR] get_embedding failed: {e}")
        return [0.0] * 1024


def get_embeddings_batch(texts_list: list) -> list:
    """
    Get embeddings for a list of texts in one batched call (faster than one-by-one).
    Returns list of vectors (same order as input).
    """
    if not texts_list:
        return []
    if _model is None:
        return [[0.0] * 1024] * len(texts_list)

    try:
        truncated = [_truncate(t) if t and t.strip() else "" for t in texts_list]
        with _embed_lock:
            vecs = _model.encode(truncated, normalize_embeddings=True, batch_size=8, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    except Exception as e:
        print(f"[EMBEDDER ERROR] get_embeddings_batch failed: {e}")
        return [[0.0] * 1024] * len(texts_list)
