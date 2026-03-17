# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Goal

Local-first **Policy & Product Helper** — a RAG system that ingests markdown policy docs, answers questions with grounded citations, and exposes metrics.

**Stack:** FastAPI · Qdrant · OpenAI (`text-embedding-3-small` + `gpt-4o-mini`) · Next.js 14

---

## Requirement: To run this project, you need:

- OpenAI API key (for real embeddings + LLM; not needed for tests or fallbacks)
   - Set `OPENAI_API_KEY=sk-...` in `.env` (copy from `.env.example`)
- Docker + Docker Compose (for easy local setup with Qdrant)

---

### UI Walkthrough
1. Open **http://localhost:3000**.
2. In **Admin** card, click **Ingest sample docs** and then **Refresh metrics**.
3. In **Chat**, ask questions. Click the **source badges** to expand supporting chunks.

---

## Commands

### Docker (primary workflow)
```bash
cp .env.example .env          # add OPENAI_API_KEY
docker compose up --build     # starts Qdrant + backend + frontend

docker compose run --rm backend pytest -q                                      # all tests
docker compose run --rm backend pytest -q app/tests/test_api.py::test_health  # single test
docker compose run --rm backend black app                                      # format
```

### Local dev (no Docker)
```bash
# Backend — use Python 3.11 or 3.12 (3.13 fails pydantic-core/tiktoken wheel builds)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --app-dir backend

# Tests — no Docker, no Qdrant (uses in-memory store + mocked OpenAI)
PYTHONPATH=backend pytest backend -q
PYTHONPATH=backend pytest backend -q app/tests/test_api.py::test_health  # single

# Frontend
cd frontend && npm install && npm run dev   # http://localhost:3000
cd frontend && npm run type-check
cd frontend && npm run lint
```

### Service URLs
| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend Swagger | http://localhost:8000/docs |
| Qdrant UI | http://localhost:6333 |

---

## Project Layout

```
├─ backend/
│  ├─ app/
│  │  ├─ main.py        FastAPI app, lifespan, SSE streaming endpoint, error handling
│  │  ├─ settings.py    pydantic-settings BaseSettings (reads .env)
│  │  ├─ ingest.py      doc loader · markdown section splitter · tiktoken chunker
│  │  ├─ rag.py         embedders · vector stores · LLMs · RAGEngine orchestrator
│  │  ├─ models.py      Pydantic request/response models
│  │  └─ tests/
│  │     ├─ conftest.py  env overrides + session-scoped mocked OpenAI client
│  │     └─ test_api.py  14 tests (chunking, store, endpoints, filter, idempotent, SSE)
│  ├─ requirements.txt
│  ├─ pytest.ini        asyncio_mode=auto, testpaths=app/tests, pythonpath=.
│  └─ Dockerfile        copies pytest.ini + app/; sets CMD uvicorn
├─ frontend/
│  ├─ app/              Next.js App Router (page.tsx, layout.tsx, globals.css)
│  ├─ components/       Chat.tsx (SSE streaming) · AdminPanel.tsx
│  ├─ lib/api.ts        apiIngest / apiMetrics fetch wrappers + shared types
│  └─ package.json
├─ data/                6 markdown policy docs (RAG source of truth)
├─ docker-compose.yml   no healthcheck on qdrant; depends_on start order only
├─ Makefile             dev / test / fmt targets
├─ .env                 real secrets — gitignored
├─ .env.example         placeholder template
└─ .gitignore
```

---

## Dependencies

### Backend (`backend/requirements.txt`)
| Package | Role |
|---|---|
| `fastapi==0.111.0` + `uvicorn[standard]` | Web framework & ASGI server |
| `pydantic==2.7.4` + `pydantic-settings==2.3.4` | Validation + `.env` config loading |
| `python-dotenv==1.0.1` | Loads `.env` for local dev without Docker |
| `openai==1.37.0` | Chat completions (`gpt-4o-mini`, streaming) + embeddings (`text-embedding-3-small`) |
| `qdrant-client==1.17.1` | Qdrant vector store client — uses `client.query_points()` API |
| `tiktoken==0.7.0` | Token-accurate BPE chunking (`cl100k_base`) |
| `numpy==1.26.4` | Cosine similarity for `InMemoryStore` fallback |
| `httpx==0.27.0` | Async HTTP; used internally by OpenAI SDK |
| `pytest==8.2.2` + `pytest-asyncio==0.23.7` | Test runner + async support |

### Frontend (`frontend/package.json`)
| Package | Role |
|---|---|
| `next==14.2.5` | App Router, standalone output |
| `react==18.3.1` + `react-dom` | UI rendering |
| `typescript==5.5.3` | Type checking (`npm run type-check`) |
| `@types/node`, `@types/react`, `@types/react-dom` | TS type stubs |
| `eslint==8.57.0` + `eslint-config-next` | Linting (`npm run lint`) |

### Infrastructure
| Service | Image | Port |
|---|---|---|
| `qdrant` | `qdrant/qdrant:latest` | 6333 |
| `backend` | Python 3.11-slim (./backend) | 8000 |
| `frontend` | node:20-alpine (./frontend) | 3000 |

`docker-compose.yml` uses `env_file: .env` on the backend service and hard-injects `QDRANT_URL=http://qdrant:6333`.

---

## Backend Architecture

### Request flow
```
POST /api/ingest
  try:
    ingest.load_documents(data_dir)          reads .md / .txt from data/
    ingest._md_sections()                    splits by ## headings
    ingest.chunk_text_by_tokens()            tiktoken cl100k_base, 512 tok / 64 overlap
    RAGEngine.ingest_chunks(chunks)
      → pre-filter by _chunk_hashes          skip already-seen hashes (idempotent)
      → OpenAIEmbedder.embed_batch()         one API call per ≤2048 texts
      → QdrantStore.upsert()                 points keyed by sha256-derived uint64
  except → HTTPException(404 | 503)

POST /api/ask  { query, k=4, filter_titles? }  →  text/event-stream (SSE)
  try:
    RAGEngine.retrieve(query, k, filter_titles)
      → OpenAIEmbedder.embed(query)          1536-dim vector
      → QdrantStore.query_points(query=...)  score_threshold=0.30, optional MatchAny filter
    deduplicate by (title, section)          keep max-score chunk per pair
  except → HTTPException(503)               retrieval errors still get a proper HTTP status

  StreamingResponse(event_stream()):
    for token in RAGEngine.generate_stream(query, contexts):
      yield  data: {"type": "token",  "content": "<token>"}\n\n
    yield    data: {"type": "done",   "citations": [...], "chunks": [...], "metrics": {...}}\n\n
    on error yield data: {"type": "error", "content": "<msg>"}\n\n

GET /api/metrics  → RAGEngine.stats()
GET /api/health   → { status: ok }
```

### SSE event schema
```
token  → { type: "token",  content: str }
done   → { type: "done",   citations: [{title, section}], chunks: [{title, section, text, score}],
                            metrics: {retrieval_ms, generation_ms} }
error  → { type: "error",  content: str }
```

### Module responsibilities

**`settings.py`**
`Settings(BaseSettings)` with `SettingsConfigDict(env_file=".env")`. All config read from env/`.env`. Fields: `openai_api_key`, `qdrant_url`, `embedding_model`, `llm_provider`, `llm_model`, `vector_store`, `collection_name`, `chunk_size`, `chunk_overlap`, `data_dir`.

**`ingest.py`**
- `load_documents(data_dir)` — lists `.md`/`.txt`, calls `_md_sections()` per file
- `_md_sections(text)` — regex-splits on `\n(?=#+\s)`, returns `(section_title, body)` pairs
- `chunk_text_by_tokens(text, max_tokens=512, overlap=64)` — tiktoken `cl100k_base` sliding window; section boundaries are never crossed (chunker is called per section)
- `doc_hash(text)` — SHA-256 hex string used as dedup key

**`rag.py`**
Pluggable classes wired by `RAGEngine.__init__` via settings:

| Class | Selected when |
|---|---|
| `OpenAIEmbedder` | `EMBEDDING_MODEL=text-embedding-3-small` + key present |
| `LocalEmbedder` | fallback — SHA-1 hash → seeded RNG, 384 dims, offline |
| `QdrantStore` | `VECTOR_STORE=qdrant` + Qdrant reachable |
| `InMemoryStore` | `VECTOR_STORE=memory` or Qdrant unreachable (logged warning) |
| `OpenAILLM` | `LLM_PROVIDER=openai` + key present |
| `StubLLM` | fallback — deterministic, no API call |

`RAGEngine` owns: `_chunk_hashes` (dedup set), `_doc_titles`, `_chunk_count`, `Metrics`.
Both `OpenAILLM` and `StubLLM` expose `generate()` (full string) and `generate_stream()` (token iterator).

**`models.py`**
- `AskRequest`: `query`, `k=4`, `filter_titles: Optional[List[str]]`
- `Chunk`: `title`, `section`, `text`, `score: float`
- `IngestResponse`, `MetricsResponse` used by their respective endpoints

**`main.py`**
- `RAGEngine` singleton at module level; lifespan logs active store/embedder/LLM on startup
- `/api/ingest`: `HTTPException(404)` if data dir missing, `HTTPException(503)` on failure
- `/api/ask`: retrieval runs synchronously (errors → HTTP 503); generation runs inside `event_stream()` generator yielding SSE; generation timing captured in generator and added to `engine.metrics` after stream completes

---

## RAG & Semantic Search Strategy

### Embedding — `OpenAIEmbedder`
- Model: `text-embedding-3-small` (1536 dims, L2-normalised — cosine = dot product)
- **Ingest**: single batched `openai.embeddings.create(input=[...all chunk texts...])` call (≤ 2048/req) — minimises API round-trips
- **Query**: single `embed()` call wraps `embed_batch([text])`
- **Fallback**: `LocalEmbedder` — SHA-1 hash → seeded NumPy RNG → L2-normalised 384-dim vector. Fully deterministic, no API key needed

### Vector Store — `QdrantStore`
```
Collection  : settings.collection_name  ("policy_helper")
Vector cfg  : size=1536, distance=COSINE
Point ID    : int.from_bytes(sha256(text)[:8], "big")  → uint64, deterministic
Payload     : { hash, title, section, text, chunk_index }
Indexes     : KEYWORD on "title" and "section"  — created BEFORE first upsert
Client      : qdrant-client==1.17.1
Search API  : client.query_points(query=list[float], query_filter=...) → QueryResponse.points
Filter      : qm.Filter(must=[FieldCondition(key="title", match=MatchAny(any=[...]))])
Threshold   : score_threshold=0.30
```

Key behaviours:
- `_ensure_collection()` checks `collection_exists()` first; only calls `create_collection()` on missing or dim-mismatch.
- Dim guard: if stored collection dim ≠ current embedder dim → delete + recreate (logged).
- Payload indexes created immediately after collection creation, before any upsert — per Qdrant best practice.
- Fallback: `InMemoryStore` (numpy cosine) if Qdrant is unreachable; warning is logged.

### Ingest deduplication (two layers)
1. **RAGEngine level** — `_chunk_hashes` set: novel chunks pre-filtered before embedding, so `_chunk_count` never double-increments and embed API is not called for re-ingested content
2. **Store level** — `InMemoryStore` skips same-hash vectors; `QdrantStore` upserts by deterministic point ID (idempotent by nature)

### LLM — `OpenAILLM` (streaming)
Two-message prompt shared by `generate()` and `generate_stream()`, built by `_build_messages()`:
```
System: "You are a company policy assistant.
         Answer ONLY using the numbered sources provided.
         Always cite sources inline as [Title — Section].
         If the sources do not contain enough information, say so clearly."

User:   "[1] Returns_and_Refunds.md — Refund Window
         <chunk text>
         ---
         [2] Warranty_Policy.md — Electronics
         <chunk text>
         ---
         Question: Can a customer return a damaged blender after 20 days?"
```
`generate_stream()` calls `openai.chat.completions.create(stream=True)` and yields each `chunk.choices[0].delta.content`.
Both methods return a graceful no-results message when `contexts` is empty.

### Retrieval + streaming pipeline
```
POST /api/ask
  embed(query)  →  query_points(score_threshold=0.30, filter?)
  →  deduplicate by (title, section), keep max-score per pair
  →  StreamingResponse: token events → done event (citations, chunks, metrics)

Frontend (Chat.tsx):
  fetch POST /api/ask
  →  ReadableStream reader  →  split on "\n\n"  →  parse "data: {...}"
  →  type=token  : append to last assistant message
  →  type=done   : attach citations + chunks to last message
  →  type=error  : mark last message as error
```

### Key numbers
| Parameter | Value | Reason |
|---|---|---|
| Embedding model | `text-embedding-3-small` | Best cost/quality, 1536 dims |
| Chat model | `gpt-4o-mini` | Fast + cheap for policy Q&A |
| Chunk size | 512 tokens | 4 chunks fit comfortably in context |
| Chunk overlap | 64 tokens | ~12% overlap preserves sentence boundaries |
| Top-k | 4 | Sufficient context, stays within prompt budget |
| Score threshold | 0.30 | Filters noise without over-restricting |

---

## Issues Found & Fixed

### 1. Dockerfile COPY paths used wrong build context
Both Dockerfiles originally referenced `backend/` or `frontend/` prefixes, but `build: ./backend` and `build: ./frontend` set those directories as the build context — no subdirectory prefix exists inside.
**Fix**: `COPY requirements.txt .` / `COPY app ./app` (backend); `COPY package.json ./` / `COPY . .` (frontend). Also added `COPY pytest.ini .` so the test config is present in the image.

### 2. `pytest.ini` missing from Docker image; `app` module not resolvable
`pytest.ini` was not copied into the backend image, so `testpaths` and `pythonpath` settings were absent. Tests could not import `from app.xxx` because `/app` was not on `sys.path`.
**Fix**: Added `COPY pytest.ini .` to the backend Dockerfile; added `pythonpath = .` to `pytest.ini`.

### 3. `conftest.py` DATA_DIR resolves to `/data` in Docker
`../../../data` from `/app/app/tests/` overshoots to `/data` (doesn't exist). Locally the same expression correctly reaches the project-root `data/` directory.
**Fix**: Calculate both candidates; use whichever directory exists:
```python
_local  = os.path.abspath(os.path.join(_TESTS_DIR, "../../../data"))
_docker = os.path.abspath(os.path.join(_TESTS_DIR, "../../data"))
_DATA_DIR = _local if os.path.isdir(_local) else _docker
```

### 4. `@/` path alias not configured in tsconfig.json
`page.tsx` imports `@/components/...` but tsconfig had no `baseUrl` or `paths`, so webpack could not resolve the alias.
**Fix**: Added `"baseUrl": "."` and `"paths": { "@/*": ["./*"] }` to `frontend/tsconfig.json`.

### 5. Qdrant healthcheck fails — no `curl`/`wget` in the image
`qdrant/qdrant:latest` is a minimal image; the `CMD curl -f ...` health check always failed, blocking backend and frontend (`depends_on: condition: service_healthy`).
**Fix**: Removed healthcheck entirely; changed backend `depends_on` to start-order only (`- qdrant`).

### 6. `_chunk_count` double-incremented on re-ingest
`ingest_chunks()` incremented counters for every input chunk regardless of dedup status. `InMemoryStore` deduplicates at the storage level but the engine-level counters had no guard.
**Fix**: Added `_chunk_hashes: set` to `RAGEngine`. `ingest_chunks()` pre-filters already-seen hashes before embedding; only novel chunks increment counters.

### 7. `embed_batch()` mock returned 1 item for N inputs (zip truncation)
Test conftest used `return_value` with a single-item `resp.data` list, so `zip(novel, vectors)` silently truncated to 1 chunk per ingest call.
**Fix**: Conftest uses `side_effect` that dynamically builds `resp.data` with one item per input text. Same pattern extended to handle `stream=True` for `chat.completions.create`.

### 8. `AskRequest` did not expose `filter_titles`
`filter_titles` was wired internally but never surfaced in the request model.
**Fix**: Added `filter_titles: Optional[List[str]] = None` to `AskRequest`; `main.py` forwards it.

### 9. No error handling on endpoints / no startup logging
Unhandled exceptions produced raw 500s; silent startup made active config unverifiable.
**Fix**: `HTTPException(404/503)` on both endpoints; lifespan logs `store=`, `embedder=`, `llm=`; fallbacks log `logger.warning`.

---

## Tests (14 total — `backend/app/tests/test_api.py`)

| Test | What it verifies |
|---|---|
| `test_chunk_text_by_tokens_basic` | 600-word text produces ≥ 2 tiktoken chunks |
| `test_chunk_text_by_tokens_short` | Short text → exactly 1 chunk |
| `test_chunk_overlap` | Adjacent chunks share boundary tokens |
| `test_filter_titles_in_memory_store` | `InMemoryStore.search(filter_titles=[...])` scopes results |
| `test_filter_titles_empty_list_returns_all` | `filter_titles=[]` (falsy) = no filter |
| `test_health` | `GET /api/health` → `{"status": "ok"}` |
| `test_metrics_shape` | `GET /api/metrics` returns all required fields |
| `test_ingest_returns_counts` | `POST /api/ingest` → `indexed_docs`, `indexed_chunks` present |
| `test_ingest_idempotent` | Re-ingesting same docs does not grow `total_chunks` |
| `test_ask_empty_contexts_graceful` | `StubLLM.generate(query, [])` returns friendly no-results message |
| `test_ask_shape_after_ingest` | SSE stream yields tokens; done event has `citations`, `chunks` with `score: float` |
| `test_ask_citations_present` | Done event has ≥ 1 citation with `title` field |
| `test_ask_filter_titles_via_api` | `filter_titles` in request body scopes returned chunk titles |
| `test_ask_chunk_index_in_payload` | Retrieved metadata contains `chunk_index` |

**Test infrastructure** (`conftest.py`):
- Env vars set at module level before any app import: `DATA_DIR` (path-fallback for local/Docker), `VECTOR_STORE=memory`, `LLM_PROVIDER=openai`, `OPENAI_API_KEY=sk-test-mock`
- `mock_openai` (session-scoped): patches `openai.OpenAI`; `embeddings.create` uses `side_effect` returning N items for N input texts; `chat.completions.create` uses `side_effect` — returns canned `iter([chunk])` when `stream=True`, or normal response otherwise
- `client` fixture imports `app.main` inside the fixture (after patch is active)

**SSE helper** (`test_api.py`):
```python
def _collect_sse(r):
    answer, done = "", {}
    for block in r.text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data: "): continue
        evt = json.loads(block[6:])
        if evt["type"] == "token": answer += evt["content"]
        elif evt["type"] == "done": done = evt
    return answer, done
```

---

## Env Variables Reference

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required for real embeddings + LLM |
| `LLM_PROVIDER` | `stub` | `openai` \| `stub` |
| `LLM_MODEL` | `gpt-4o-mini` | Any OpenAI chat model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | `text-embedding-3-small` \| `local-384` |
| `VECTOR_STORE` | `qdrant` | `qdrant` \| `memory` |
| `QDRANT_URL` | `http://qdrant:6333` | Qdrant service URL (overridden by compose) |
| `COLLECTION_NAME` | `policy_helper` | Qdrant collection name |
| `CHUNK_SIZE` | `512` | Tokens per chunk (tiktoken) |
| `CHUNK_OVERLAP` | `64` | Token overlap between chunks |
| `NEXT_PUBLIC_API_BASE` | `http://localhost:8000` | Frontend → backend base URL |

---

## Acceptance Checks

1. `docker compose up --build` → all three services start.
2. Admin tab → **Ingest sample docs** → no errors; metrics show `total_chunks > 0`.
3. *"Can a customer return a damaged blender after 20 days?"* → answer streams token-by-token; cites `Returns_and_Refunds.md` + `Warranty_Policy.md`.
4. *"What's the shipping SLA to East Malaysia for bulky items?"* → cites `Delivery_and_Shipping.md`.
5. Expand a citation chip → chunk text + score visible.
6. `docker compose run --rm backend pytest -q` → **14 passed**.
