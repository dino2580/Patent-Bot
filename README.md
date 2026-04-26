# Patent Bot

Patent Bot ingests scanned patent PDFs, runs OCR and structure extraction, indexes the results, and answers questions with evidence-backed chat.

## What It Runs

- `POST /documents` to upload a patent PDF
- `GET /documents/{document_id}/status` to watch ingestion
- `POST /chat/sessions` to start a chat on a completed document
- `POST /chat/sessions/{session_id}/messages` to ask questions
- `GET /chat/responses/{response_id}` to fetch a saved answer
- `GET /health` for a simple readiness check
- `GET /ui` for the web UI

## Requirements

- Python 3.12
- `tesseract`
- `ghostscript`
- `qpdf`
- `poppler-utils`
- Optional but recommended: `ocrmypdf` binary

On Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr ghostscript qpdf poppler-utils
```

## Install

From the repository root:

```bash
python -m venv .venv'
source .venv/bin/activate
pip install -e ".[dev]"
```

If you are setting up a fresh machine, make sure the runtime packages declared in `pyproject.toml` are installed too. The current app also expects:

- `sse-starlette`
- `surya-ocr`

Those are included in the project dependencies now, so `pip install -e ".[dev]"` should pull them in.

## Configuration

The app uses environment variables. The important ones are:

- `PATENT_BOT_STORAGE_DIR` - storage root, default `storage`
- `PATENT_BOT_DB_URL` - database URL, default `sqlite:///storage/patent_bot.db`
- `PATENT_BOT_MAX_UPLOAD_BYTES` - upload limit, default `104857600`
- `PATENT_BOT_RUN_BACKGROUND_INGESTION` - `true` or `false`, default `true`
- `PATENT_BOT_OPENAI_ENABLED` - `true` or `false`, default `false`
- `OPENAI_API_KEY` - required if OpenAI is enabled
- `PATENT_BOT_OPENAI_VISION_MODEL` - default `gpt-5-nano`
- `PATENT_BOT_OPENAI_CHAT_MODEL` - default `gpt-5-nano`
- `PATENT_BOT_OPENAI_TIMEOUT_SECONDS` - default `60`
- `PATENT_BOT_OCR_CONFIDENCE_THRESHOLD` - default `0.85`

Example local setup:

```bash
export PATENT_BOT_STORAGE_DIR="$PWD/storage"
export PATENT_BOT_DB_URL="sqlite:///$PWD/storage/patent_bot.db"
export PATENT_BOT_RUN_BACKGROUND_INGESTION=true
export PATENT_BOT_OPENAI_ENABLED=false
```

To enable OpenAI vision or chat models:

```bash
export PATENT_BOT_OPENAI_ENABLED=true
export OPENAI_API_KEY="your-key"
```

## Run The App

```bash
source .venv/bin/activate
uvicorn app.main:app --reload
```

Open:

- `http://127.0.0.1:8000/ui`
- `http://127.0.0.1:8000/health`

## Ingest A PDF

Use the upload form in the UI, or call the API directly:

```bash
curl -X POST "http://127.0.0.1:8000/documents" \
  -F "file=@/path/to/patent.pdf;type=application/pdf" \
  -F "processing_profile=low_cost" \
  -F "language_hint=eng" \
  -F "max_openai_pages=10"
```

The response returns a `document_id` and a status URL. Poll:

```bash
curl "http://127.0.0.1:8000/documents/<document_id>/status"
```

## Chat Flow

Once a document is `completed` and `ready` or `needs_review`, create a session:

```bash
curl -X POST "http://127.0.0.1:8000/chat/sessions" \
  -H "Content-Type: application/json" \
  -d '{"document_id":"<document_id>","title":"My patent"}'
```

Then ask a question:

```bash
curl -X POST "http://127.0.0.1:8000/chat/sessions/<session_id>/messages" \
  -H "Content-Type: application/json" \
  -d '{"message":"What are the claims present?","max_evidence":5}'
```

## Run Tests

```bash
pytest -q
ruff check .
mypy app
```

`pytest -q` is currently green. `mypy app` still reports unrelated pre-existing type errors in the chat/indexing layer; use targeted mypy checks on touched files if you need a clean local verification pass.

## Notes

- The database is created automatically on startup.
- Background ingestion is on by default. Set `PATENT_BOT_RUN_BACKGROUND_INGESTION=false` if you want uploads to stay queued for manual inspection.
- OCR and chat are local-first. If OpenAI is disabled, the system still answers from indexed evidence.
- Current storage is local filesystem plus SQLite.
