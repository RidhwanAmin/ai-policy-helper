import json as _json

import numpy as np
import pytest

from app.ingest import chunk_text_by_tokens
from app.rag import InMemoryStore


def _collect_sse(r):
    """Parse an SSE /api/ask response → (answer: str, done_event: dict)."""
    answer, done = "", {}
    for block in r.text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data: "):
            continue
        evt = _json.loads(block[6:])
        if evt["type"] == "token":
            answer += evt["content"]
        elif evt["type"] == "done":
            done = evt
    return answer, done


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def test_chunk_text_by_tokens_basic():
    text = " ".join([f"word{i}" for i in range(600)])
    chunks = chunk_text_by_tokens(text, max_tokens=512, overlap=64)
    assert len(chunks) >= 2, "600-word text should produce at least 2 chunks"
    for ch in chunks:
        assert isinstance(ch, str) and len(ch) > 0


def test_chunk_text_by_tokens_short():
    text = "Short document."
    chunks = chunk_text_by_tokens(text, max_tokens=512, overlap=64)
    assert len(chunks) == 1
    assert "Short document." in chunks[0]


def test_chunk_overlap():
    """Overlapping chunks should share tokens at boundaries."""
    text = " ".join([f"tok{i}" for i in range(200)])
    chunks = chunk_text_by_tokens(text, max_tokens=100, overlap=20)
    assert len(chunks) >= 2
    end_words = set(chunks[0].split()[-25:])
    start_words = set(chunks[1].split()[:25])
    assert end_words & start_words, "Overlapping chunks should share boundary tokens"


# ---------------------------------------------------------------------------
# InMemoryStore — filter_titles (mirrors Qdrant FieldCondition / MatchAny)
# ---------------------------------------------------------------------------

def test_filter_titles_in_memory_store():
    store = InMemoryStore(dim=4)
    rng = np.random.default_rng(0)
    v1 = rng.random(4).astype("float32")
    v2 = rng.random(4).astype("float32")
    store.upsert(
        [v1, v2],
        [
            {"hash": "aaa", "title": "Returns_and_Refunds.md", "section": "Refund Window", "text": "..."},
            {"hash": "bbb", "title": "Warranty_Policy.md",     "section": "Electronics",   "text": "..."},
        ],
    )

    all_results = store.search(v1, k=4, score_threshold=0.0)
    assert len(all_results) == 2

    filtered = store.search(v1, k=4, score_threshold=0.0, filter_titles=["Returns_and_Refunds.md"])
    assert len(filtered) == 1
    assert filtered[0][1]["title"] == "Returns_and_Refunds.md"


def test_filter_titles_empty_list_returns_all(client):
    """Passing filter_titles=[] (falsy) must behave identically to no filter."""
    store = InMemoryStore(dim=4)
    rng = np.random.default_rng(1)
    v = rng.random(4).astype("float32")
    store.upsert([v], [{"hash": "x", "title": "Doc.md", "section": "S", "text": "."}])
    results_no_filter = store.search(v, k=4, score_threshold=0.0)
    results_empty_filter = store.search(v, k=4, score_threshold=0.0, filter_titles=[])
    assert len(results_no_filter) == len(results_empty_filter)


# ---------------------------------------------------------------------------
# API — health / metrics
# ---------------------------------------------------------------------------

def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metrics_shape(client):
    r = client.get("/api/metrics")
    assert r.status_code == 200
    data = r.json()
    for field in ("total_docs", "total_chunks", "avg_retrieval_latency_ms",
                  "avg_generation_latency_ms", "embedding_model", "llm_model"):
        assert field in data


# ---------------------------------------------------------------------------
# API — ingest
# ---------------------------------------------------------------------------

def test_ingest_returns_counts(client):
    r = client.post("/api/ingest")
    assert r.status_code == 200
    data = r.json()
    assert "indexed_docs" in data
    assert "indexed_chunks" in data
    assert data["indexed_chunks"] >= 0


def test_ingest_idempotent(client):
    """Re-running ingest should not double-count docs."""
    client.post("/api/ingest")
    r1 = client.get("/api/metrics").json()
    client.post("/api/ingest")
    r2 = client.get("/api/metrics").json()
    # Chunk count should not grow on second ingest (same hashes → upsert dedup)
    assert r2["total_chunks"] == r1["total_chunks"]


# ---------------------------------------------------------------------------
# API — ask
# ---------------------------------------------------------------------------

def test_ask_empty_contexts_graceful():
    """StubLLM and OpenAILLM both return a friendly message when contexts is empty."""
    from app.rag import StubLLM
    stub = StubLLM()
    result = stub.generate("anything", [])
    assert isinstance(result, str) and len(result) > 0
    assert "No relevant content" in result


def test_ask_shape_after_ingest(client):
    """After ingest, /api/ask SSE stream must yield tokens and a done event with citations/chunks."""
    client.post("/api/ingest")
    r = client.post("/api/ask", json={"query": "What is the refund window for small appliances?"})
    assert r.status_code == 200
    answer, done = _collect_sse(r)
    assert isinstance(answer, str) and len(answer) > 0
    assert isinstance(done.get("citations"), list)
    assert isinstance(done.get("chunks"), list)
    for chunk in done["chunks"]:
        assert "score" in chunk
        assert isinstance(chunk["score"], float)


def test_ask_citations_present(client):
    client.post("/api/ingest")
    r = client.post("/api/ask", json={"query": "return policy for damaged items"})
    assert r.status_code == 200
    _, done = _collect_sse(r)
    assert len(done.get("citations", [])) > 0
    for c in done["citations"]:
        assert "title" in c


def test_ask_filter_titles_via_api(client):
    """filter_titles in the request body must be forwarded to the store."""
    client.post("/api/ingest")
    r = client.post("/api/ask", json={
        "query": "refund policy",
        "filter_titles": ["Returns_and_Refunds.md"],
    })
    assert r.status_code == 200
    _, done = _collect_sse(r)
    for chunk in done.get("chunks", []):
        assert chunk["title"] == "Returns_and_Refunds.md"


def test_ask_chunk_index_in_payload(client):
    """Each ingested chunk must carry a chunk_index field in its payload."""
    client.post("/api/ingest")
    r = client.post("/api/ask", json={"query": "shipping SLA East Malaysia"})
    assert r.status_code == 200
    from app.main import engine
    results = engine.retrieve("shipping SLA East Malaysia", k=4)
    for _, meta in results:
        assert "chunk_index" in meta
