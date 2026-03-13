"""
image_captioner.py — Extract text from images using EasyOCR (local, no API).

Strategy:
  Zoho support tickets contain screenshots of errors, terminals, code, UI.
  We use OCR (Optical Character Recognition) to extract the ACTUAL TEXT
  written inside those screenshots — not a visual description of the image.

  EasyOCR is used: pure Python, no external binary, GPU-accelerated.
  Falls back to empty string if image has no readable text.

  OPTIMIZATIONS:
  - GPU enabled (CUDA) for 5-10x faster OCR vs CPU
  - Images resized to max 1600px width before OCR (2-3x further speedup)
"""

import os
import warnings
import threading

# Fix OpenMP conflict on Windows (harmless)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Suppress noisy warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*no accelerator.*")

_reader = None
_lock   = threading.Lock()
_loaded = False

MAX_WIDTH = 1600  # resize images wider than this before OCR (2-3x speedup)


def _load_reader():
    """Load EasyOCR reader once. Thread-safe."""
    global _reader, _loaded
    if _loaded:
        return
    print("[CAPTIONER] Loading EasyOCR (GPU mode)...")
    try:
        import torch
        import easyocr
        use_gpu = torch.cuda.is_available()
        _reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
        _loaded = True
        gpu_name = torch.cuda.get_device_name(0) if use_gpu else "N/A"
        print(f"[CAPTIONER] EasyOCR loaded ✓  GPU={'YES — ' + gpu_name if use_gpu else 'NO (falling back to CPU)'}")
    except Exception as e:
        print(f"[CAPTIONER ERROR] Failed to load EasyOCR: {e}")
        _loaded = False


def _resize_if_needed(image_path: str) -> str:
    """
    Resize large images to MAX_WIDTH before OCR for speed.
    Returns path to (possibly resized) image. Modifies file in-place (temp file anyway).
    """
    try:
        from PIL import Image
        img = Image.open(image_path)
        w, h = img.size
        if w <= MAX_WIDTH:
            return image_path
        ratio = MAX_WIDTH / w
        new_h = int(h * ratio)
        img = img.resize((MAX_WIDTH, new_h), Image.LANCZOS)
        img.save(image_path)
        return image_path
    except Exception:
        return image_path  # if resize fails, OCR the original


def preload():
    """Pre-load EasyOCR model. Call before processing starts to avoid lazy-load delay."""
    with _lock:
        _load_reader()


# ───────────────────────────────────────────────────────────────
# Function: OCR a single image → return extracted text
# ───────────────────────────────────────────────────────────────
def caption_image(image_path: str) -> str:
    """
    Run OCR on an image and return all detected text joined into one string.
    This extracts the ACTUAL TEXT from screenshots (errors, code, output, UI).
    Returns extracted text, or empty string if nothing readable found.
    """
    try:
        if not image_path or not os.path.exists(image_path):
            return ""

        with _lock:
            _load_reader()
            if not _loaded:
                return ""

        # Resize large images before OCR → 2-3x faster, same text quality
        _resize_if_needed(image_path)

        results = _reader.readtext(image_path, detail=0, paragraph=True)
        text    = " ".join(str(r).strip() for r in results if str(r).strip())
        text    = " ".join(text.split())  # collapse whitespace

        if not text:
            return ""

        preview = text[:100].replace("\n", " ")
        print(f"[CAPTIONER] {os.path.basename(image_path)} → {preview}")
        return text

    except Exception as e:
        print(f"[CAPTIONER ERROR] {image_path}: {e}")
        return ""


# ───────────────────────────────────────────────────────────────
# Function: OCR a list of images
# ───────────────────────────────────────────────────────────────
def caption_images_list(image_paths_list: list) -> list:
    """
    OCR multiple images. Returns list of extracted text strings (same order).
    Skips None/empty paths.
    """
    if not image_paths_list:
        return []

    results = []
    for path in image_paths_list:
        if path:
            results.append(caption_image(path))
    return results
