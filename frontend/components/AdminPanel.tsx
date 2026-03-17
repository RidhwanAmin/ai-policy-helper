'use client';
import React from 'react';
import { apiIngest, apiMetrics, MetricsResponse } from '@/lib/api';

export default function AdminPanel() {
  const [metrics, setMetrics] = React.useState<MetricsResponse | null>(null);
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [ingestResult, setIngestResult] = React.useState<string | null>(null);

  const refresh = async () => {
    setError(null);
    try {
      setMetrics(await apiMetrics());
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Could not reach backend.');
    }
  };

  const ingest = async () => {
    setBusy(true);
    setError(null);
    setIngestResult(null);
    try {
      const res = await apiIngest();
      setIngestResult(`Indexed ${res.indexed_docs} doc(s) · ${res.indexed_chunks} chunk(s)`);
      await refresh();
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Ingest failed.');
    } finally {
      setBusy(false);
    }
  };

  React.useEffect(() => { refresh(); }, []);

  return (
    <div className="card">
      <h2 style={{ marginTop: 0 }}>Admin</h2>

      <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
        <button className="btn" onClick={ingest} disabled={busy}>
          {busy ? 'Indexing…' : 'Ingest sample docs'}
        </button>
        <button className="btn btn-outline" onClick={refresh}>
          Refresh metrics
        </button>
      </div>

      {ingestResult && (
        <p className="status-ok">&#10003; {ingestResult}</p>
      )}
      {error && (
        <p className="status-err">&#9888; {error}</p>
      )}

      {metrics && (
        <div className="metrics-grid">
          <MetricCard label="Documents" value={metrics.total_docs} />
          <MetricCard label="Chunks" value={metrics.total_chunks} />
          <MetricCard label="Avg retrieval" value={`${metrics.avg_retrieval_latency_ms} ms`} />
          <MetricCard label="Avg generation" value={`${metrics.avg_generation_latency_ms} ms`} />
          <MetricCard label="Embeddings" value={metrics.embedding_model} small />
          <MetricCard label="LLM" value={metrics.llm_model} small />
        </div>
      )}
    </div>
  );
}

function MetricCard({ label, value, small }: { label: string; value: string | number; small?: boolean }) {
  return (
    <div className="metric-card">
      <div className="metric-label">{label}</div>
      <div className={small ? 'metric-value-sm' : 'metric-value'}>{value}</div>
    </div>
  );
}
