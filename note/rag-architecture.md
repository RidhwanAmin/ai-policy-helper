# RAG Architecture — Policy & Product Helper

---

## Current Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INGEST PIPELINE                             │
│                                                                     │
│  data/*.md / *.txt                                                  │
│       │                                                             │
│       ▼                                                             │
│  load_documents()  ──►  _md_sections()   ──►  chunk_by_tokens()    │
│                         split on ## headings   512 tok / 64 overlap │
│                                  │                                  │
│                                  ▼                                  │
│                         RAGEngine.ingest_chunks()                   │
│                           │                                         │
│                           ├─ deduplicate via _chunk_hashes set      │
│                           │                                         │
│                           ├─ contextual embedding                   │
│                           │  embed: "{title} {section} {text}"      │
│                           │  store: original text only              │
│                           │                                         │
│                           ▼                                         │
│                    OpenAIEmbedder                                   │
│                    text-embedding-3-small                           │
│                    1536-dim batched API call                        │
│                           │                                         │
│                           ▼                                         │
│                       QdrantStore                                   │
│                  upsert(vectors, payloads)                          │
│             {hash, title, section, text, chunk_index}               │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         QUERY PIPELINE                              │
│                                                                     │
│  User question (Chat UI)                                            │
│       │                                                             │
│       ▼                                                             │
│  POST /api/ask  { query, k=4, filter_titles? }                      │
│       │                                                             │
│       ├─ OpenAIEmbedder.embed(query)  ──►  1536-dim query vector    │
│       │                                                             │
│       ├─ QdrantStore.query_points()                                 │
│       │     score_threshold=0.20  (env: SCORE_THRESHOLD)            │
│       │     optional MatchAny filter on title                       │
│       │     returns top-4 ScoredPoint                               │
│       │                                                             │
│       ├─ deduplicate by (title, section)                            │
│       │  keep highest-score chunk per pair                          │
│       │                                                             │
│       ▼                                                             │
│  StreamingResponse  ──►  SSE event_stream()                        │
│       │                                                             │
│       ├─ OpenAILLM.generate_stream()  stream=True                  │
│       │     system: policy assistant role + cite sources            │
│       │     user:   numbered source blocks + question               │
│       │     temperature=0.1                                         │
│       │                                                             │
│       ├─ yield  data: {type:token,  content:"..."}   per token      │
│       └─ yield  data: {type:done,   citations, chunks, metrics}     │
│                                                                     │
│  Frontend (Chat.tsx)                                                │
│       │                                                             │
│       ├─ fetch POST  ──►  ReadableStream reader                     │
│       ├─ split '\n\n'  ──►  parse data: JSON                        │
│       ├─ token  → append to assistant message in-place              │
│       └─ done   → attach citation badges + chunk cards              │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Why This Approach Was Chosen

### Contextual embedding (current)
- Sparse chunks like `"Couriers: GDex, Pos Laju, J&T."` lose their meaning when embedded in isolation
- At ingest, each chunk is embedded as `"{title} {section} {text}"` so the model understands what document and topic the chunk belongs to
- The stored payload always holds the original text — only the vector carries the context prefix
- This closes vocabulary gaps (e.g. "semenanjung" → "West Malaysia shipping SLA") without any extra API calls or index complexity

### Dense vector retrieval (current)
- Single embedding model handles both ingest and query — no separate index to maintain
- OpenAI `text-embedding-3-small` offers strong semantic understanding at low cost
- Qdrant provides persistent storage, COSINE distance, and payload filtering with one service

### Score threshold (current: 0.20, configurable)
- Lowered from 0.30 after contextual embedding was introduced — richer vectors raise average similarity scores, so the tighter threshold was filtering out valid results
- Exposed as `SCORE_THRESHOLD` env var so it can be tuned without a code change

### Token-window chunking (current)
- tiktoken gives token-accurate boundaries — avoids embedding truncation on long sections
- 512-token chunks with 64-token overlap fits 4 chunks comfortably in the LLM context window
- Per-section chunking (never cross `##` headings) keeps each chunk topically coherent

### Streaming SSE (current)
- Eliminates blank-screen wait on long answers — first token appears within ~300 ms
- Retrieval (CPU-bound, fast) runs synchronously so HTTP errors still get proper status codes
- Single `fetch` + `ReadableStream` on the frontend — no `EventSource` limitation on POST

---

## All RAG Method Options

### 1. Retrieval strategies

| Method | How it works | Best for | Trade-off vs current |
|---|---|---|---|
| **Dense vector (current)** | Embed query + docs; cosine similarity | Semantic / paraphrase queries | Miss exact keyword matches |
| **BM25 / keyword** | TF-IDF inverted index | Exact terms, product codes, IDs | Miss paraphrase; needs separate index |
| **Hybrid (dense + BM25)** | Both scores fused via RRF | General-purpose (best recall) | +complexity, +latency |
| **Sparse + dense (SPLADE)** | Learned sparse vectors alongside dense | Keyword + semantic in one index | Requires SPLADE model |
| **Multi-vector (ColBERT)** | Per-token vectors; late interaction | High-precision long documents | 10-100× storage cost |
| **Graph RAG** | Build knowledge graph from docs; traverse edges | Multi-hop reasoning, relationships | Very high build cost |
| **HyDE** | LLM generates hypothetical answer; embed that | Vague / short queries | Extra LLM call per query |

### 2. Chunking strategies

| Method | How it works | Best for | Trade-off vs current |
|---|---|---|---|
| **Token window (current)** | Sliding window, fixed token count | Uniform coverage | May split mid-sentence |
| **Sentence splitter** | Split on `.` / `?` / `!` boundaries | Preserves sentence meaning | Chunks vary widely in size |
| **Semantic chunking** | Split where embedding distance spikes | Topically coherent chunks | Slower; needs extra embed calls |
| **Paragraph / heading** | Split on blank lines or `##` | Structured policy docs (fits this project well) | Very uneven chunk sizes |
| **Recursive character** | Prefer `\n\n` → `\n` → `.` → ` ` | General text | Similar to current in practice |
| **Agentic (proposition)** | LLM rewrites each chunk as a self-contained fact | Dense factual docs | High LLM cost at ingest |

### 3. Reranking

| Method | How it works | Gain | Trade-off |
|---|---|---|---|
| **None (current)** | Top-k by cosine score directly to LLM | — | Less precise ordering |
| **Cross-encoder reranker** | Small bi-encoder rescores top-N pairs | +precision, especially for long queries | +50-150 ms; needs local model |
| **Cohere Rerank API** | Hosted reranker | Zero infra | API cost per query |
| **LLM reranker** | Prompt LLM to score relevance | Best precision | High latency + cost |

### 4. Generation / prompting

| Method | How it works | Best for | Trade-off vs current |
|---|---|---|---|
| **Fixed two-message prompt (current)** | System role + numbered sources | Consistent policy answers | No conversation history |
| **Conversational (multi-turn)** | Append prior turns to user message | Follow-up questions | Context window grows; cost rises |
| **Query decomposition** | LLM breaks complex question into sub-queries; merge results | Multi-policy questions | Extra LLM call |
| **Step-back prompting** | LLM generalises question before retrieving | Abstract / indirect queries | Extra LLM call |
| **RAG-fusion** | Generate N paraphrased queries; retrieve each; fuse results | Ambiguous queries | N × embedding + retrieval calls |

### 5. Embedding models

| Model | Dims | Cost | Semantic quality |
|---|---|---|---|
| **`text-embedding-3-small` (current)** | 1536 | Low | High |
| `text-embedding-3-large` | 3072 | 5× | Slightly higher |
| `text-embedding-ada-002` | 1536 | Low | Lower than 3-small |
| `bge-m3` (local) | 1024 | Free | Strong multilingual |
| `nomic-embed-text` (local) | 768 | Free | Good English |
| SPLADE (local) | sparse | Free | Keyword-hybrid |

---

## Why Current Choices

| Decision | Chosen | Reason |
|---|---|---|
| Retrieval | Dense vector only | Simple, effective for prose policy docs; no exact-ID queries in demo data |
| Chunking | Token window 512/64 | Deterministic, fast, fits LLM context; policy sections are short enough |
| Embedding enrichment | Contextual (title+section prefix) | Closes vocabulary gap for sparse/short chunks with zero extra API calls |
| Score threshold | 0.20 (env-configurable) | Contextual embedding raises vector quality, allowing a lower threshold without noise |
| Reranking | None | top-4 cosine score is adequate for single-domain Q&A; avoids local model dependency |
| Embedding | `text-embedding-3-small` | Best quality/cost ratio; 1536 dims well-supported by Qdrant |
| LLM | `gpt-4o-mini` streaming | Fast, cheap, accurate; streaming eliminates perceived latency |
| Store | Qdrant | Persistent, COSINE native, keyword payload indexes, Docker-ready |
| Fallback | `InMemoryStore` + `LocalEmbedder` | Tests and offline dev work without API keys or Docker |

---

## Next Steps & Improvements (RAG-focused)

### High impact, low effort

**1. Persist `_chunk_hashes` on startup**
On `RAGEngine.__init__`, scroll existing Qdrant collection and populate `_chunk_hashes` + `_doc_titles` from stored payloads. Container restarts no longer trigger re-embedding.
```python
for point in self.store.scroll_all():
    self._chunk_hashes.add(point["hash"])
    self._doc_titles.add(point["title"])
```

**2. Hybrid search (BM25 + dense, RRF fusion)**
Qdrant 1.17 supports sparse vectors natively. Add a BM25 sparse vector alongside each dense embed at ingest time. At query time, use `FusionQuery(RRF)` to merge both ranked lists. Improves recall for exact-term queries (SKU codes, clause numbers) with no external reranker.
```
Ingest: embed_dense(chunk) + bm25_sparse(chunk) → upsert both vectors
Query:  query_points(query=FusionQuery(RRF, [dense_query, sparse_query]))
```

**3. Cross-encoder reranking**
After retrieving top-10 by vector score, pass all (query, chunk) pairs to a small cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and re-sort. Pass only top-4 to the LLM. Precision gain with ~80 ms overhead; runs on CPU.

### Medium impact, medium effort

**4. Conversation history**
`Chat.tsx` already holds the full `messages` array. Serialise the last N turns into the `/api/ask` request body. In `_build_messages()`, prepend prior assistant/user turns before the sources block.

**5. Query expansion via HyDE**
Before embedding the user query, prompt the LLM to generate a short hypothetical policy excerpt that would answer it. Embed that instead of the raw query. Significantly improves recall for vague or short queries where the query vector is far from chunk vectors.

**6. Evaluation pipeline**
Add a `pytest` fixture with golden Q&A pairs:
```python
GOLDEN = [
    ("Can a customer return a damaged blender after 20 days?", "Returns_and_Refunds.md"),
    ("Shipping SLA East Malaysia bulky items?", "Delivery_and_Shipping.md"),
    ("Ship from semenanjung to sabah, what are the courier options?", "Delivery_and_Shipping.md"),
]
def test_retrieval_golden(client):
    for query, expected_title in GOLDEN:
        _, done = _collect_sse(client.post("/api/ask", json={"query": query}))
        titles = {c["title"] for c in done["citations"]}
        assert expected_title in titles
```
Catches retrieval regressions before deploy.

### Lower priority

**7. Document upload API**
`POST /api/upload` accepting `multipart/form-data` `.md`/`.txt` files; write to `DATA_DIR`; trigger ingest. Removes the need to rebuild the container to add new policies.

**8. Metadata-enriched retrieval**
Store document metadata (effective date, category, jurisdiction) in Qdrant payloads. Expose additional filter fields in the UI alongside `filter_titles` — e.g., filter by category or date range.

**9. Chunk-level citation links**
Current citations are deduplicated at `(title, section)` level. Store byte-offset or line-number in the payload to link directly to the exact paragraph in the source document.
