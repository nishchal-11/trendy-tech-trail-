"""
ocr_handler.py — Extract text from student-uploaded images using EasyOCR.

Reuses the same EasyOCR engine from the ingestion pipeline (GPU-accelerated).
Handles: screenshots, typed text, code, math expressions.
Limitation: hand-drawn diagrams with no text won't extract much.
"""

import os
import sys
import tempfile
import warnings

# Add parent dir so we can import image_captioner from ingestion pipeline
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import image_captioner


def extract_text_from_image(image_bytes: bytes, filename: str = "upload.png") -> str:
    """
    Extract text from uploaded image bytes using EasyOCR (GPU).
    
    Args:
        image_bytes: raw bytes of the uploaded image
        filename: original filename (used for extension detection)
    
    Returns:
        Extracted text string, or empty string if nothing readable.
    """
    if not image_bytes:
        return ""

    # Determine extension from filename
    ext = os.path.splitext(filename)[1].lower() or ".png"
    if ext not in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"}:
        ext = ".png"

    # Write to temp file for EasyOCR
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False, dir=tempfile.gettempdir()) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        text = image_captioner.caption_image(tmp_path)
        return text.strip()

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def extract_text_from_multiple(images: list) -> list:
    """
    Extract text from multiple uploaded images.
    
    Args:
        images: list of (image_bytes, filename) tuples
    
    Returns:
        list of extracted text strings
    """
    results = []
    for img_bytes, fname in images:
        results.append(extract_text_from_image(img_bytes, fname))
    return results


def preload():
    """Pre-load EasyOCR model for faster first request."""
    image_captioner.preload()
