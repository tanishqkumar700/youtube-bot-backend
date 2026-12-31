# YouTube Bot Backend (FastAPI + FAISS + Groq)

Modular FastAPI RAG backend for the **YT AI Assistant** Chrome Side Panel extension.

## Architecture

```text
youtube-bot-backend/
├── app/
│   ├── main.py                  # FastAPI app & CORS setup
│   ├── config.py                # Environment & model configuration
│   ├── api/routes.py            # /api/health, /api/video/*, /api/chat
│   ├── models/schemas.py        # Pydantic request/response schemas
│   ├── services/
│   │   ├── transcript_service.py # YouTube transcript extraction with [MM:SS] timestamps
│   │   ├── embedding_service.py  # Cached HuggingFace embeddings (all-MiniLM-L6-v2)
│   │   ├── vector_store.py       # Per-video in-memory FAISS index
│   │   ├── chatbot_service.py    # Transcript-grounded Groq Q&A
│   │   └── summarizer.py         # Short & detailed timestamped summaries
│   └── utils/helpers.py         # Timestamp formatting helpers
├── tests/test_api.py            # Automated API unit tests
├── .env.example
├── requirements.txt
└── Procfile
```

## Setup & Run (Local)

```bash
python -m venv .venv
.\.venv\Scripts\activate      # Windows
pip install -r requirements.txt
copy .env.example .env        # Add your GROQ_API_KEY
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

## API Endpoints

- `GET /api/health` — Backend health check
- `GET /api/video/{video_id}/status` — Check if a video is indexed
- `POST /api/video/process` — Fetch transcript & build FAISS index (`{ "video_id": "...", "force": false }`)
- `POST /api/chat` — Ask transcript-grounded questions (`{ "video_id": "...", "question": "..." }`)
- `POST /api/video/summarize` — Generate `short` or `detailed` summary (`{ "video_id": "...", "style": "short" }`)

## Run Tests

```bash
python -m unittest discover -s tests -v
```
