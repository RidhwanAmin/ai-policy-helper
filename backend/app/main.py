import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .ingest import load_documents
from .models import AskRequest, IngestResponse, MetricsResponse
from .rag import RAGEngine, build_chunks_from_docs
from .settings import settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

engine = RAGEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Startup — store=%s  embedder=%s  llm=%s  data_dir=%s",
        type(engine.store).__name__,
        type(engine.embedder).__name__,
        engine.llm_name,
        settings.data_dir,
    )
    yield
    logger.info("Shutdown.")


app = FastAPI(title="AI Policy & Product Helper", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/metrics", response_model=MetricsResponse)
def metrics():
    return MetricsResponse(**engine.stats())


@app.post("/api/ingest", response_model=IngestResponse)
def ingest():
    try:
        docs = load_documents(settings.data_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Data directory not found: {settings.data_dir}")

    if not docs:
        raise HTTPException(status_code=422, detail="No .md or .txt files found in data directory.")

    try:
        chunks = build_chunks_from_docs(docs, settings.chunk_size, settings.chunk_overlap)
        new_docs, new_chunks = engine.ingest_chunks(chunks)
    except Exception as exc:
        logger.exception("Ingest failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"Ingest failed: {exc}")

    return IngestResponse(indexed_docs=new_docs, indexed_chunks=new_chunks)


@app.post("/api/ask")
def ask(req: AskRequest):
    # Retrieval runs synchronously so errors still get a proper HTTP 503.
    try:
        raw = engine.retrieve(req.query, k=req.k or 4, filter_titles=req.filter_titles)
    except Exception as exc:
        logger.exception("Retrieval failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"Retrieval failed: {exc}")

    # Deduplicate: keep highest-scoring chunk per (title, section) pair.
    seen: dict = {}
    for score, meta in raw:
        key = (meta.get("title"), meta.get("section"))
        if key not in seen or score > seen[key][0]:
            seen[key] = (score, meta)

    contexts = [meta for _score, meta in seen.values()]
    scores_map = {key: s for key, (s, _meta) in seen.items()}
    ret_ms = engine.metrics.t_retrieval[-1] if engine.metrics.t_retrieval else 0.0

    citations = [
        {"title": k[0], "section": k[1]}
        for k in seen.keys()
        if k[0] is not None
    ]
    chunks = [
        {
            "title": c.get("title"),
            "section": c.get("section"),
            "text": c.get("text", ""),
            "score": round(scores_map.get((c.get("title"), c.get("section")), 0.0), 4),
        }
        for c in contexts
    ]

    def event_stream():
        t_gen = time.time()
        try:
            for token in engine.generate_stream(req.query, contexts):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except Exception as exc:
            logger.exception("Generation failed: %s", exc)
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"
            return

        gen_ms = (time.time() - t_gen) * 1000.0
        engine.metrics.add_generation(gen_ms)
        done_payload = {
            "type": "done",
            "citations": citations,
            "chunks": chunks,
            "metrics": {"retrieval_ms": round(ret_ms, 2), "generation_ms": round(gen_ms, 2)},
        }
        yield f"data: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
