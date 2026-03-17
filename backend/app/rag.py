import hashlib
import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .ingest import chunk_text_by_tokens, doc_hash
from .settings import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedders
# ---------------------------------------------------------------------------

class LocalEmbedder:
    """Offline, deterministic hash-based pseudo-embedder (no API key needed)."""

    dim = 384

    def embed(self, text: str) -> np.ndarray:
        h = hashlib.sha1(text.encode("utf-8")).digest()
        seed = int.from_bytes(h[:8], "big") % (2**32 - 1)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.dim).astype("float32")
        return v / (np.linalg.norm(v) + 1e-9)

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        return [self.embed(t) for t in texts]


class OpenAIEmbedder:
    """Real semantic embeddings via OpenAI text-embedding-3-small (1536 dims)."""

    dim = 1536
    _BATCH = 2048  # OpenAI max inputs per request

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        results: List[np.ndarray] = []
        for i in range(0, len(texts), self._BATCH):
            batch = texts[i : i + self._BATCH]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            for item in resp.data:
                results.append(np.array(item.embedding, dtype="float32"))
        return results


# ---------------------------------------------------------------------------
# Vector stores
# ---------------------------------------------------------------------------

class InMemoryStore:
    """Numpy cosine similarity fallback — no persistence."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.vecs: List[np.ndarray] = []
        self.meta: List[Dict] = []
        self._hashes: set = set()

    def upsert(self, vectors: List[np.ndarray], metadatas: List[Dict]) -> None:
        for v, m in zip(vectors, metadatas):
            h = m.get("hash")
            if h and h in self._hashes:
                continue
            self.vecs.append(v.astype("float32"))
            self.meta.append(m)
            if h:
                self._hashes.add(h)

    def search(
        self,
        query: np.ndarray,
        k: int = 4,
        score_threshold: float = 0.0,
        filter_titles: Optional[List[str]] = None,
    ) -> List[Tuple[float, Dict]]:
        if not self.vecs:
            return []
        A = np.vstack(self.vecs)
        q = query.reshape(1, -1)
        norms = np.linalg.norm(A, axis=1) * (np.linalg.norm(q) + 1e-9) + 1e-9
        sims = (A @ q.T).ravel() / norms
        idx = np.argsort(-sims)
        return [
            (float(sims[i]), self.meta[i])
            for i in idx
            if float(sims[i]) >= score_threshold
            and (not filter_titles or self.meta[i].get("title") in filter_titles)
        ][:k]


class QdrantStore:
    """Qdrant-backed vector store with deterministic uint64 point IDs."""

    def __init__(self, collection: str, dim: int, qdrant_url: str):
        self.client = QdrantClient(url=qdrant_url, timeout=10.0)
        self.collection = collection
        self.dim = dim
        self._ensure_collection()

    def _hash_to_id(self, hash_hex: str) -> int:
        """Convert first 8 bytes of a sha256 hex string to a uint64."""
        return int.from_bytes(bytes.fromhex(hash_hex[:16]), "big")

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            existing_dim = info.config.params.vectors.size
            if existing_dim != self.dim:
                # Dim mismatch (e.g. switched from local-384 to OpenAI-1536): recreate.
                logger.warning(
                    "Collection '%s' has dim=%d but embedder dim=%d — recreating.",
                    self.collection, existing_dim, self.dim,
                )
                self.client.delete_collection(self.collection)
            else:
                return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
        )
        # Per Qdrant best practice: create payload indexes BEFORE uploading data.
        self.client.create_payload_index(
            collection_name=self.collection,
            field_name="title",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
        self.client.create_payload_index(
            collection_name=self.collection,
            field_name="section",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
        logger.info("Created Qdrant collection '%s' (dim=%d).", self.collection, self.dim)

    def upsert(self, vectors: List[np.ndarray], metadatas: List[Dict]) -> None:
        points = [
            qm.PointStruct(
                id=self._hash_to_id(m["hash"]),
                vector=v.tolist(),
                payload=m,
            )
            for v, m in zip(vectors, metadatas)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(
        self,
        query: np.ndarray,
        k: int = 4,
        score_threshold: float = 0.30,
        filter_titles: Optional[List[str]] = None,
    ) -> List[Tuple[float, Dict]]:
        # Build a Filter when callers want results scoped to specific documents.
        # Uses MatchAny so multiple titles can be passed in a single query.
        query_filter: Optional[qm.Filter] = None
        if filter_titles:
            query_filter = qm.Filter(
                must=[
                    qm.FieldCondition(
                        key="title",
                        match=qm.MatchAny(any=filter_titles),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection,
            query=query.tolist(),
            query_filter=query_filter,
            limit=k,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [(float(p.score), dict(p.payload)) for p in response.points]


# ---------------------------------------------------------------------------
# LLM providers
# ---------------------------------------------------------------------------

class StubLLM:
    def generate(self, query: str, contexts: List[Dict]) -> str:
        if not contexts:
            return "[Stub] No relevant content found in the knowledge base for this query."
        sources = "\n".join(
            f"- {c.get('title')} — {c.get('section') or 'Body'}" for c in contexts
        )
        excerpt = " ".join(c.get("text", "") for c in contexts)[:600]
        return f"[Stub] Sources consulted:\n{sources}\n\nExcerpt:\n{excerpt}"

    def generate_stream(self, query: str, contexts: List[Dict]):
        for word in self.generate(query, contexts).split(" "):
            yield word + " "


class OpenAILLM:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def _build_messages(self, query: str, contexts: List[Dict]) -> list:
        system = (
            "You are a company policy assistant. "
            "Answer ONLY using the numbered sources provided. "
            "Always cite sources inline as [Title — Section]. "
            "If the sources do not contain enough information, say so clearly."
        )
        source_blocks = "\n---\n".join(
            f"[{i+1}] {c.get('title')} — {c.get('section') or 'Body'}\n{c.get('text', '')}"
            for i, c in enumerate(contexts)
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Sources:\n{source_blocks}\n\nQuestion: {query}"},
        ]

    def generate(self, query: str, contexts: List[Dict]) -> str:
        if not contexts:
            return "I could not find relevant information in the knowledge base to answer this question."
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=self._build_messages(query, contexts),
            temperature=0.1,
        )
        return resp.choices[0].message.content

    def generate_stream(self, query: str, contexts: List[Dict]):
        if not contexts:
            yield "I could not find relevant information in the knowledge base to answer this question."
            return
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=self._build_messages(query, contexts),
            temperature=0.1,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class Metrics:
    def __init__(self):
        self.t_retrieval: List[float] = []
        self.t_generation: List[float] = []

    def add_retrieval(self, ms: float) -> None:
        self.t_retrieval.append(ms)

    def add_generation(self, ms: float) -> None:
        self.t_generation.append(ms)

    def summary(self) -> Dict:
        avg_r = sum(self.t_retrieval) / len(self.t_retrieval) if self.t_retrieval else 0.0
        avg_g = sum(self.t_generation) / len(self.t_generation) if self.t_generation else 0.0
        return {
            "avg_retrieval_latency_ms": round(avg_r, 2),
            "avg_generation_latency_ms": round(avg_g, 2),
        }


# ---------------------------------------------------------------------------
# RAG orchestrator
# ---------------------------------------------------------------------------

class RAGEngine:
    def __init__(self):
        # Embedder
        if settings.embedding_model.startswith("text-embedding") and settings.openai_api_key:
            self.embedder: LocalEmbedder | OpenAIEmbedder = OpenAIEmbedder(
                api_key=settings.openai_api_key,
                model=settings.embedding_model,
            )
        else:
            self.embedder = LocalEmbedder()

        # Vector store
        dim = self.embedder.dim
        if settings.vector_store == "qdrant":
            try:
                self.store: InMemoryStore | QdrantStore = QdrantStore(
                    collection=settings.collection_name,
                    dim=dim,
                    qdrant_url=settings.qdrant_url,
                )
            except Exception as exc:
                logger.warning(
                    "Qdrant unavailable (%s) — falling back to InMemoryStore.", exc
                )
                self.store = InMemoryStore(dim=dim)
        else:
            self.store = InMemoryStore(dim=dim)

        # LLM
        if settings.llm_provider == "openai" and settings.openai_api_key:
            try:
                self.llm: StubLLM | OpenAILLM = OpenAILLM(
                    api_key=settings.openai_api_key, model=settings.llm_model
                )
                self.llm_name = f"openai:{settings.llm_model}"
            except Exception as exc:
                logger.warning("OpenAILLM init failed (%s) — using StubLLM.", exc)
                self.llm = StubLLM()
                self.llm_name = "stub"
        else:
            self.llm = StubLLM()
            self.llm_name = "stub"

        self.metrics = Metrics()
        self._doc_titles: set = set()
        self._chunk_hashes: set = set()   # dedup guard: mirrors store-level dedup
        self._chunk_count: int = 0

        logger.info(
            "RAGEngine ready — embedder=%s store=%s llm=%s",
            type(self.embedder).__name__,
            type(self.store).__name__,
            self.llm_name,
        )

    # -- Ingest --------------------------------------------------------------

    def ingest_chunks(self, chunks: List[Dict]) -> Tuple[int, int]:
        doc_titles_before = set(self._doc_titles)

        # Resolve hashes first so we can skip already-seen chunks before embedding.
        novel: List[tuple] = []  # (hash, chunk_dict)
        for ch in chunks:
            h = doc_hash(ch["text"])
            if h not in self._chunk_hashes:
                novel.append((h, ch))

        if not novel:
            return 0, 0

        # Contextual embedding: prepend document title + section so sparse chunks
        # (e.g. "Couriers: GDex, Pos Laju, J&T.") carry retrieval context.
        # Stored payload always holds the original text for display.
        embed_texts = [
            " ".join(filter(None, [ch.get("title"), ch.get("section"), ch["text"]]))
            for _, ch in novel
        ]
        vectors = self.embedder.embed_batch(embed_texts)

        metas = []
        for idx, ((h, ch), v) in enumerate(zip(novel, vectors)):
            metas.append({
                "hash": h,
                "title": ch["title"],
                "section": ch.get("section"),
                "text": ch["text"],
                "chunk_index": idx,
            })
            self._doc_titles.add(ch["title"])
            self._chunk_hashes.add(h)
            self._chunk_count += 1

        self.store.upsert(vectors, metas)
        new_docs = len(self._doc_titles) - len(doc_titles_before)
        logger.info("Ingested %d chunks across %d new doc(s).", len(metas), new_docs)
        return new_docs, len(metas)

    # -- Retrieve ------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: int = 4,
        filter_titles: Optional[List[str]] = None,
    ) -> List[Tuple[float, Dict]]:
        t0 = time.time()
        qv = self.embedder.embed(query)
        results = self.store.search(qv, k=k, score_threshold=settings.score_threshold, filter_titles=filter_titles)
        self.metrics.add_retrieval((time.time() - t0) * 1000.0)
        return results  # List[(score, metadata)]

    # -- Generate ------------------------------------------------------------

    def generate(self, query: str, contexts: List[Dict]) -> str:
        t0 = time.time()
        answer = self.llm.generate(query, contexts)
        self.metrics.add_generation((time.time() - t0) * 1000.0)
        return answer

    def generate_stream(self, query: str, contexts: List[Dict]):
        """Yield tokens one at a time. Caller is responsible for timing metrics."""
        yield from self.llm.generate_stream(query, contexts)

    # -- Stats ---------------------------------------------------------------

    def stats(self) -> Dict:
        return {
            "total_docs": len(self._doc_titles),
            "total_chunks": self._chunk_count,
            "embedding_model": settings.embedding_model,
            "llm_model": self.llm_name,
            **self.metrics.summary(),
        }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def build_chunks_from_docs(docs: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    out = []
    for d in docs:
        for ch in chunk_text_by_tokens(d["text"], max_tokens=chunk_size, overlap=overlap):
            out.append({"title": d["title"], "section": d["section"], "text": ch})
    return out
