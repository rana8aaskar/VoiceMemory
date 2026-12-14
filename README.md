---
title: VoiceMemory API
emoji: ???
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---
# VoiceMemory

VoiceMemory is a voice-memory assistant: upload recordings, transcribe them with timestamps, index them for semantic search, and ask grounded questions with citations that link back to the exact moment in the audio.

It is built as a full-stack app with a FastAPI backend and a React frontend, with Google sign-in, per-user data isolation, hybrid retrieval, reranking, optional speaker diarization, and a public read-only demo mode.

---

## Live deployment

- Backend: [https://voicememory-1.onrender.com](https://voicememory-1.onrender.com)
- Frontend: [https://voicememory-cyan.vercel.app](https://voicememory-cyan.vercel.app)

---

## Project stats

- 24 commits
- 59 tracked files
- 27,877 lines

---

## Why this project stands out

Most voice/RAG demos stop at "upload + ask". VoiceMemory goes further:

- **Per-user data isolation** — recordings, transcripts, chunks, and vectors are scoped to the signed-in user.
- **Hybrid retrieval** — vector search + BM25 keyword search merged with Reciprocal Rank Fusion (RRF).
- **Cross-encoder reranking** — improves top result ordering.
- **Evaluation metrics included** — vector vs hybrid vs hybrid + rerank, with Hit Rate and MRR.
- **Timestamped citations** — answers cite the recording and time range.
- **Click-to-play audio** — citations play the exact clipped segment (FFmpeg trim on demand).
- **Optional speaker diarization** — pyannote labels speakers (`Speaker 1`, `Speaker 2`, …).
- **Background upload jobs** — long uploads no longer block the UI; status is polled from the API.
- **Public read-only demo** — no sign-in required, using a configured demo user.
- **Security guardrails** — JWT auth, rate limiting, CORS from env, security headers, upload validation, prompt-injection hardening.

---

## Architecture

```text
React UI (Vite)
    |
    |  Bearer app JWT / public demo endpoints
    v
FastAPI API
    |
    +--> Google ID token verification -> app JWT
    |
    +--> Upload
    |      -> save original audio (per user)
    |      -> background job
    |      -> FFmpeg convert/compress
    |      -> Groq Whisper transcription
    |      -> optional pyannote diarization
    |      -> chunk transcript
    |      -> embeddings (OpenAI API in deployed mode; local sentence-transformers by default)
    |      -> pgvector index in Postgres (user_id, timestamps, speakers)
    |
    +--> Ask
           -> hybrid retrieval (pgvector vector search + BM25 + RRF)
           -> optional cross-encoder rerank
           -> Groq LLM grounded answer
           -> citations + audio clip range
```

### Data flow summary

1. User signs in with Google.
2. Backend verifies the Google ID token and issues an app JWT.
3. Upload is saved under `data/users/<user_id>/raw/`.
4. A background job transcribes, optionally diarizes, chunks, embeds, and indexes.
5. `/ask` retrieves only that user's chunks, optionally within a date/time range.
6. The LLM answers using retrieved sources only.
7. The UI shows the answer and citations; clicking a citation plays that audio segment.

---

## Tech stack

| Layer | Tools |
|---|---|
| Frontend | React 19, Vite, Framer Motion |
| Backend | FastAPI, Uvicorn, Pydantic |
| Auth | Google Identity Services, Google ID token verification, JWT |
| Speech-to-text | Groq Whisper (`whisper-large-v3-turbo`) |
| Answer LLM | Groq chat model (`GROQ_MODEL`) |
| Embeddings | OpenAI `text-embedding-3-small` (deployed) or `sentence-transformers/all-MiniLM-L6-v2` (local) |
| Vector DB | Postgres + `pgvector` (Supabase), ChromaDB as local fallback |
| Retrieval | Vector search + BM25 + RRF |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Diarization | `pyannote/speaker-diarization-3.1` (optional) |
| Audio processing | FFmpeg |
| User DB | Postgres (Supabase) with SQLite fallback (`DATA_DIR/app.db`) |
| Storage | Supabase Storage (private buckets) + local cache under `DATA_DIR/users/<user_id>/` |
| Background jobs | In-memory thread job store (demo/local) |

---

## Features

### Core
- Upload audio (`mp3`, `wav`, `m4a`, `mp4`, `ogg`, `flac`)
- Transcribe with timestamps
- Chunk transcripts for retrieval
- Semantic + keyword search
- Grounded Q&A with citations
- Click citation to play the exact audio moment
- Delete a recording and its related transcripts/chunks/vectors

### Accounts and privacy
- Google sign-in (any Google account)
- App JWT session
- Per-user files, and `user_id` scoping in Postgres (users + chunk vectors)
- All user data endpoints require auth
- Public demo is read-only and uses `DEMO_USER_ID`

### Retrieval and quality
- Hybrid retrieval: vector + BM25 + RRF
- Optional cross-encoder reranking
- Date/time interval filtering (`date_from`, `date_to`)
- Speaker-aware chunks when diarization is enabled
- Answers cite only sources referenced by the model
- "Not found" responses return no fallback citations

### Processing
- Large/WAV uploads are compressed to a temporary `.transcribe.mp3` for transcription
- Background job stages:
  - `preparing`
  - `transcribing`
  - `diarizing`
  - `chunking`
  - `indexing`
  - `done` / `failed`
- UI polls `GET /jobs/{job_id}` for status

### Security and guardrails
- Prompt hardening against instruction override / secret leakage
- Question length limit
- Rate limits on auth, upload, ask, and demo endpoints
- Upload filename sanitation and extension/size validation
- CORS origins configured via env
- Security headers middleware
- Google token verification server-side

---

## Project structure

```text
voicememory/
  app/
    api/
      routes.py       # FastAPI routes
      jobs.py         # in-memory background job store
      security.py     # rate limiting, filename sanitization
    answer/
      llm.py          # Groq LLM client
      prompt.py       # grounded prompt + source formatting
    auth/
      db.py           # SQLite user store
      deps.py         # JWT auth dependency
      google.py       # Google ID token verification
      security.py     # JWT create/decode
    index/
      store.py        # vector store factory + chunk indexing
      pgvector.py     # pgvector-backed store (Postgres)
      reindex.py      # rebuild vectors from chunk JSON
    ingest/
      chunk.py        # transcript chunking
      convert.py      # FFmpeg audio conversion
      diarize.py      # pyannote diarization + speaker alignment
      pipeline.py     # ingestion pipeline
      transcribe.py   # Groq Whisper transcription
    retrieve/
      hybrid.py       # vector + BM25 + RRF
      rerank.py       # cross-encoder reranking
    ask.py            # CLI ask script
    delete_recording.py
    main.py           # FastAPI app + startup resource loading
  eval/
    run_eval.py
    questions.json
    questions_no_diarization.json
    questions_diarization.json
  ui/
    src/App.jsx       # main React UI
  data/
    users/<user_id>/
      raw/
      transcripts/
      chunks/
  .env.example
  README.md
```

---

## Prerequisites

- Python **3.12**
- Node.js **18+**
- **FFmpeg** installed and available on `PATH`
- Groq API key
- Google OAuth client ID (for sign-in; not needed for demo mode)
- Optional: Hugging Face token with access to pyannote models (for diarization)

---

## Environment variables

Copy `.env.example` to `.env` and fill in values.

| Variable | Required | Purpose |
|---|---|---|
| `DATA_DIR` | No | Root folder for all persistent data (SQLite, Chroma, user files). Defaults to `./data`. Point at a mounted volume on a server, e.g. `/data`. |
| `DATABASE_URL` | No | Postgres connection string (Supabase session pooler). Empty = local SQLite. |
| `SUPABASE_URL` | No | Supabase project URL (for Storage, next step) |
| `SUPABASE_SERVICE_ROLE_KEY` | No | Supabase secret key, server-side only |
| `GROQ_API_KEY` | Yes | LLM + Whisper transcription |
| `GROQ_MODEL` | No | Chat model for answers |
| `GROQ_WHISPER_MODEL` | No | Whisper model |
| `WHISPER_LANGUAGE` | No | Default language hint |
| `HF_TOKEN` | Optional | pyannote model access |
| `ENABLE_DIARIZATION` | No | Default diarization setting |
| `PYANNOTE_DIARIZATION_MODEL` | No | Diarization model |
| `GOOGLE_CLIENT_ID` | Yes (auth) | Verifies Google ID token |
| `JWT_SECRET` | Yes | Signs app JWT |
| `CORS_ORIGINS` | No | Comma-separated allowed frontend origins |
| `DEMO_USER_ID` | Optional | User whose recordings appear on `/demo` |

Frontend (`ui/.env`):

```env
VITE_GOOGLE_CLIENT_ID=your_google_client_id.apps.googleusercontent.com
```

> Never commit `.env` or `ui/.env`.

---

## Storage layout

All persistent state lives under a single root, `DATA_DIR` (default `./data`):

```text
$DATA_DIR/
  app.db                  # SQLite fallback (used when DATABASE_URL is empty)
  chroma/                 # Chroma fallback (used when DATABASE_URL is empty)
  users/<user_id>/
    raw/                  # original audio
    transcripts/          # timestamped JSON
    chunks/               # chunk JSON for retrieval
```

Every path in the backend derives from `app/config.py`, so relocating storage is a one-line env change:

```env
DATA_DIR=/data
```

This is what makes the app deployable on a host with a mounted volume. With Supabase configured, persistent data lives in Supabase; `DATA_DIR` is used as a local cache/working area.

### Users and vectors: Postgres or local

`app/db.py` and `app/index/store.py` pick the backend at runtime:

| `DATABASE_URL` | Users | Vectors |
|---|---|---|
| set | Supabase Postgres, table `app_users` | Supabase Postgres + pgvector, table `chunks` |
| empty | local SQLite (`DATA_DIR/app.db`) | local ChromaDB (`DATA_DIR/chroma`) |

Check which one is active:

```powershell
python -m app.db
```

Rebuild vectors from the saved chunk JSON (after switching backends, or to repair an index):

```powershell
python -m app.index.reindex
```

On Postgres, `init_db()` enables **RLS** on `app_users`, and the vector store enables it on `chunks`, so Supabase's `anon` / `authenticated` roles cannot read either table. The backend connects as the table owner, which bypasses RLS.

Chunk rows use a **composite key `(user_id, id)`**, so two users with identically named recordings cannot overwrite each other's vectors.

### Embeddings: local, OpenAI, or Hugging Face Inference API

Set `EMBEDDING_BACKEND` to control embeddings:

| `EMBEDDING_BACKEND` | Embeddings | Good for |
|---|---|---|
| `local` (default) | `sentence-transformers` loaded in process | local dev / machines with enough RAM |
| `openai` | OpenAI `text-embedding-3-small` (`OPENAI_API_KEY` required) | low-memory deploys; no torch in app |
| `hf` | Hugging Face Inference API (`HF_TOKEN` required) | only if HF credits/PRO are available |

Important: changing the embedder/model changes the vector dimension (`local` = 384, `openai` = 1536). The `chunks` table must match, and all vectors must be rebuilt.

When switching backends or models, rebuild vectors:

```powershell
python -m app.index.reindex
```

### Audio files: Supabase Storage or local

`app/storage.py` picks the file backend at runtime:

| `SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY` | File storage |
|---|---|
| set | Supabase Storage (private buckets) + local cache under `DATA_DIR/users/...` |
| empty | local files only under `DATA_DIR/users/...` |

Buckets (private):
- `recordings` — original audio (`<user_id>/<filename>`)
- `artifacts` — transcripts/chunks (`<user_id>/transcripts/...`, `<user_id>/chunks/...`)

Check storage and create buckets:

```powershell
python -m app.storage check
python -m app.storage create-buckets
```

Migrate existing local files to Supabase Storage:

```powershell
python -m app.storage migrate
```

Notes:
- The server keeps a local cache because ffmpeg/ingestion need real file paths; Supabase Storage is the durable copy.
- Uploaded filenames are sanitized to safe storage keys.
- The `SUPABASE_SERVICE_ROLE_KEY` is server-side only — never expose it to the browser.

---

## Run locally

### 1) Backend

```powershell
cd E:\voicememory
python -m venv .venv
.\.venv\Scripts\activate

# Local/dev (loads embedding model locally; needs torch)
pip install -r requirements.txt

# Low-memory deploy (uses HF Inference API for embeddings; no torch/sentence-transformers)
# pip install -r requirements.deploy.txt

# Optional: speaker diarization
pip install pyannote.audio torch torchaudio soundfile

copy .env.example .env
# edit .env with real values

uvicorn app.main:app --reload
```

Backend runs at `http://127.0.0.1:8000`.

### 2) Frontend

```powershell
cd E:\voicememory\ui
npm install
# create ui/.env with VITE_GOOGLE_CLIENT_ID
npm run dev
```

Frontend runs at `http://localhost:5173`.

### 3) Google sign-in setup

In Google Cloud Console, create an OAuth Client ID (Web application) and add:

- Authorized JavaScript origin: `http://localhost:5173`
- Authorized JavaScript origin: `http://127.0.0.1:5173` (if used)

Set both:
- root `.env`: `GOOGLE_CLIENT_ID`
- `ui/.env`: `VITE_GOOGLE_CLIENT_ID`

---

## Using the app

1. Open `http://localhost:5173`
2. Sign in with Google
3. Upload a recording
   - optional language
   - optional recorded-at timestamp
   - optional speaker detection (slow on CPU for long audio)
4. Wait for the background job to reach `done`
5. Ask a question
   - optional From/To date range
6. Inspect citations
7. Click **Play from this moment** to hear the cited segment
8. Delete recordings from the library when needed

---

## Demo mode (no sign-in)

The demo is read-only and uses the user configured in `DEMO_USER_ID`.

```env
DEMO_USER_ID=106508624488392521129
```

Open:

- Dev: `http://localhost:5173/?demo=1`
- Prod: `https://your-frontend-domain/demo` (SPA route rewrite required)

Demo mode:
- reads recordings via `/demo/recordings`
- asks via `/demo/ask`
- plays clips via `/demo/audio/{recording_id}`
- hides upload/delete actions

---

## API overview

All user endpoints require:

```http
Authorization: Bearer <app_jwt>
```

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| GET | `/health` | No | Health check |
| POST | `/auth/google` | No | Exchange Google ID token for app JWT |
| GET | `/auth/me` | Yes | Current user |
| POST | `/upload` | Yes | Upload audio; returns `job_id` |
| GET | `/jobs/{job_id}` | Yes | Background job status |
| GET | `/recordings` | Yes | List user's recordings |
| DELETE | `/recordings/{recording_id}` | Yes | Delete recording + related data |
| POST | `/ask` | Yes | Ask a question |
| GET | `/audio/{recording_id}` | Yes | Full audio or clipped segment |
| GET | `/demo/recordings` | No | Demo recordings |
| POST | `/demo/ask` | No | Demo Q&A |
| GET | `/demo/audio/{recording_id}` | No | Demo audio clip |

Audio clip example:

```http
GET /audio/{recording_id}?start=193.2&end=238.4
```

`start` / `end` are seconds. The backend uses FFmpeg to trim the file on demand.

---

## Retrieval and evaluation

Two evaluation sets are included:

- `eval/questions_no_diarization.json` — 3 recordings grouped together:
  - WhatsApp `19.33.23`
  - WhatsApp `19.33.24`
  - IEX Earnings Call
- `eval/questions_diarization.json` — the diarized ShipRocket call (`10048312`)

Run:

```powershell
python -m eval.run_eval 106508624488392521129 eval/questions_no_diarization.json
python -m eval.run_eval 106508624488392521129 eval/questions_diarization.json
```

### Results (current)

**No-diarization group (14 questions)**

| Mode | Hit Rate | MRR |
|---|---:|---:|
| vector | 100.00% | 0.729 |
| hybrid | 100.00% | 0.792 |
| hybrid + rerank | 100.00% | **0.929** |

**Diarization recording (9 questions)**

| Mode | Hit Rate | MRR |
|---|---:|---:|
| vector | 88.89% | 0.750 |
| hybrid | 100.00% | 0.861 |
| hybrid + rerank | 100.00% | **1.000** |

Takeaway: hybrid retrieval fixed the vector-only miss, and reranking consistently improved ranking quality.

You can also create your own question file and run:

```powershell
python -m eval.run_eval <user_id> <questions_file>
```

Question format:

```json
{
  "id": "q1",
  "question": "What was revenue growth?",
  "gold_recording_id": "10048312",
  "gold_keywords": ["35%"],
  "expected_not_found": false
}
```

---

## Speaker diarization

Diarization is optional.

When enabled:
- pyannote detects speaker turns
- segments are labeled with both:
  - `speaker_raw`: original cluster ID (`SPEAKER_00`, `SPEAKER_07`, …)
  - `speaker`: friendly label (`Speaker 1`, `Speaker 2`, …)
- chunks carry speaker labels and show them in the UI citations

Important:
- CPU diarization is **slow** for long audio (a 1-hour call can take many minutes).
- It requires `HF_TOKEN` and accepted access to the pyannote gated model.
- If a transcript already exists, ingestion reuses it; to re-run diarization, delete/re-upload or rename the file.

---

## Security notes

Implemented:
- Google ID token verification
- App JWT with expiry
- Per-user data isolation
- Rate limiting (in-memory)
- Upload extension/size checks
- Filename sanitization
- CORS allowlist via env
- Security headers
- Prompt-injection hardening
- Citation validation / no fallback citations for "not found"
- Read-only demo

Not production-grade yet:
- Rate limiting is per-process/in-memory
- Background jobs are in-memory and lost on restart
- No audit logging/monitoring

Basic tests and CI are present.

Privacy note:
- Audio is sent to Groq for transcription.
- Retrieved text context and the question are sent to Groq for answer generation.
- Google is used for sign-in.

---

## Known limitations

- Free CPU hosting is slow for diarization.
- Background jobs are not persistent across restarts.
- No per-recording filter yet ("summarize only this file").
- Date filters are strict; chunks without timestamps are excluded for interval queries.
- Demo mode is read-only by design.
- UI progress is stage-based, not a precise percentage.

---

## Roadmap

- [x] Upload + transcription + chunking + indexing
- [x] RAG Q&A with citations
- [x] Google sign-in + per-user isolation
- [x] Hybrid retrieval + reranking
- [x] Evaluation script + metrics
- [x] Date/time filtering
- [x] Optional diarization
- [x] Citation click-to-play audio
- [x] Background upload jobs
- [x] Public read-only demo
- [x] Basic security guardrails
- [x] README + evaluation results
- [x] `DATA_DIR` configurable storage
- [x] Users in Supabase Postgres (RLS enabled)
- [x] Vectors in Postgres + pgvector
- [x] Audio files in Supabase Storage (step 2C)
- [x] Automated tests + CI
- [x] Deployment (Render + Vercel)
- [ ] Visual step progress bar + elapsed time
- [ ] Per-recording filter for "summarize this file"
- [ ] Persistent job queue (Redis/RQ/Celery)
- [ ] Production storage/monitoring/audit logging

---

## Status

Working MVP: auth, ingestion, hybrid retrieval, reranking, diarization, citations, audio playback, background jobs, demo mode, and evaluation are implemented.

Current state: tests + CI are in place, and the project is deployed (backend on Render, frontend on Vercel).
