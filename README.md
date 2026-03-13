# Zoho → Qdrant Ingestion Pipeline

Automated pipeline that fetches support tickets from Zoho Desk, processes them through LLMs for cleaning, captions images, generates embeddings, and stores everything in Qdrant vector database.

## Architecture

```
Zoho Desk API
      │
      ▼
  Fetch Tickets (async batch, 10 concurrent)
      │
      ▼
  Extract Q&A from comment threads
      │
      ▼
  Download image attachments
      │
      ▼
  Caption images (Gemini 1.5 Flash)
      │
      ▼
  Rephrase Q&A (Groq LLaMA 3.3 70B)
      │
      ▼
  Embed questions (BAAI/bge-m3 via HuggingFace)
      │
      ▼
  Deduplicate (cosine similarity ≥ 0.92)
      │
      ▼
  Store in Qdrant (1024-dim vectors, cosine distance)
```

## Project Structure

```
zoho-qdrant-ingestion/
  ├── .env                  # API keys and credentials
  ├── requirements.txt      # Python dependencies
  ├── setup_db.py           # SQLite database initializer
  ├── zoho_auth.py          # Zoho OAuth2 flow + token refresh
  ├── zoho_fetcher.py       # Fetch tickets (async batch for speed)
  ├── image_captioner.py    # Gemini 1.5 Flash image captioning
  ├── rephraser.py          # Groq LLM for cleaning questions/answers
  ├── embedder.py           # BAAI/bge-m3 embeddings via HuggingFace
  ├── qdrant_helper.py      # Qdrant collection management
  ├── deduplicator.py       # Near-duplicate detection (threshold 0.92)
  ├── ingestion_log.py      # SQLite tracker for resumable ingestion
  ├── main.py               # Master pipeline script
  └── temp_images/          # Temporary image downloads (auto-cleaned)
```

## Setup

### 1. Install Dependencies

```bash
pip install qdrant-client sentence-transformers requests pillow python-dotenv google-generativeai huggingface_hub groq aiohttp
```

### 2. Configure `.env`

Fill in your credentials in the `.env` file:

```env
ZOHO_CLIENT_ID=1000.xxxxx
ZOHO_CLIENT_SECRET=xxxxxxxxxx
ZOHO_REDIRECT_URI=http://127.0.0.1:5000/zoho/oauth/
ZOHO_ORG_ID=xxxxxxxxxx
GEMINI_API_KEY=your_key
HF_TOKEN=your_token
GROQ_API_KEY=your_key
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=qa_production
```

## Run Order

### Step 1 — Get Zoho Tokens (one time only)

```bash
python zoho_auth.py
```

Browser will open → login to Zoho → accept permissions → tokens saved automatically to `.env`.

### Step 2 — Start Qdrant via Docker

```bash
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

### Step 3 — Run Ingestion

```bash
python main.py
```

### Resuming After a Crash

If the script crashes midway, just run `python main.py` again. It will:
- Skip already processed tickets (tracked in SQLite)
- Continue from where it stopped
- Show progress stats on startup

## Key Features

| Feature | Details |
|---------|---------|
| **Fast Fetching** | Async batch fetching with `aiohttp` — 10 concurrent requests |
| **LLM Rephrasing** | Groq (LLaMA 3.3 70B) cleans up messy student questions and agent answers |
| **Image Captioning** | Gemini 1.5 Flash provides detailed image descriptions |
| **Embeddings** | BAAI/bge-m3 (1024-dim) via HuggingFace Inference API |
| **Deduplication** | Cosine similarity ≥ 0.92 triggers update instead of insert |
| **Version History** | Old answers are preserved in a `history` array when duplicates are updated |
| **Resumable** | SQLite log tracks every ticket — crash-safe, re-runnable |
| **Error Tolerant** | One bad ticket never stops the pipeline — errors are logged and skipped |

## Data Schema in Qdrant

Each point in the `qa_production` collection:

```json
{
  "ticket_id": "123456",
  "version": 1,
  "created_at": "2024-01-15T10:30:00Z",
  "updated_at": "2024-01-16T08:00:00Z",
  "question": {
    "text": "Clean rephrased question",
    "original_text": "Original messy question",
    "image_captions": ["Detailed caption of attached image"],
    "full_text": "Question + image captions combined"
  },
  "answer": {
    "text": "Clean rephrased answer",
    "original_text": "Original agent reply",
    "image_captions": [],
    "full_text": "Answer + image captions combined"
  },
  "metadata": {
    "confidence_score": 1.0,
    "upvotes": 0,
    "downvotes": 0,
    "source": "zoho"
  },
  "history": []
}
```
