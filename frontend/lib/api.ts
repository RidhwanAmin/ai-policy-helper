export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000';

// ── Response types (mirror backend Pydantic models) ────────────────────────

export interface Citation {
  title: string;
  section?: string;
}

export interface Chunk {
  title: string;
  section?: string;
  text: string;
  score: number;
}

export interface AskResponse {
  query: string;
  answer: string;
  citations: Citation[];
  chunks: Chunk[];
  metrics: { retrieval_ms: number; generation_ms: number };
}

export interface IngestResponse {
  indexed_docs: number;
  indexed_chunks: number;
}

export interface MetricsResponse {
  total_docs: number;
  total_chunks: number;
  avg_retrieval_latency_ms: number;
  avg_generation_latency_ms: number;
  embedding_model: string;
  llm_model: string;
}

// ── Shared error handler — surfaces backend HTTPException detail ───────────

async function handleResponse<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let detail = `HTTP ${r.status}`;
    try {
      const body = await r.json();
      if (body.detail) detail = String(body.detail);
    } catch { /* ignore parse error */ }
    throw new Error(detail);
  }
  return r.json() as Promise<T>;
}

// ── API calls ──────────────────────────────────────────────────────────────

export async function apiAsk(
  query: string,
  k = 4,
  filter_titles?: string[],
): Promise<AskResponse> {
  const body: Record<string, unknown> = { query, k };
  if (filter_titles && filter_titles.length > 0) body.filter_titles = filter_titles;

  const r = await fetch(`${API_BASE}/api/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return handleResponse<AskResponse>(r);
}

export async function apiIngest(): Promise<IngestResponse> {
  const r = await fetch(`${API_BASE}/api/ingest`, { method: 'POST' });
  return handleResponse<IngestResponse>(r);
}

export async function apiMetrics(): Promise<MetricsResponse> {
  const r = await fetch(`${API_BASE}/api/metrics`);
  return handleResponse<MetricsResponse>(r);
}
