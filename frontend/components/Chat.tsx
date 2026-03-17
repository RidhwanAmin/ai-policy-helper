'use client';
import React from 'react';
import { API_BASE, Citation, Chunk } from '@/lib/api';

interface Message {
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  chunks?: Chunk[];
  isError?: boolean;
}

export default function Chat() {
  const [messages, setMessages] = React.useState<Message[]>([]);
  const [query, setQuery] = React.useState('');
  const [loading, setLoading] = React.useState(false);
  const [filterInput, setFilterInput] = React.useState('');
  const [showFilter, setShowFilter] = React.useState(false);
  const bottomRef = React.useRef<HTMLDivElement>(null);

  React.useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const send = async () => {
    const q = query.trim();
    if (!q) return;

    const filterTitles = filterInput
      .split(',')
      .map(s => s.trim())
      .filter(Boolean);

    // Add user message + empty assistant placeholder immediately
    setMessages(m => [...m, { role: 'user', content: q }]);
    setMessages(m => [...m, { role: 'assistant', content: '' }]);
    setLoading(true);
    setQuery('');

    try {
      const res = await fetch(`${API_BASE}/api/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: q,
          k: 4,
          ...(filterTitles.length && { filter_titles: filterTitles }),
        }),
      });

      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try { const body = await res.json(); if (body.detail) detail = body.detail; } catch { /* ignore */ }
        setMessages(m => [...m.slice(0, -1), { role: 'assistant', content: detail, isError: true }]);
        return;
      }

      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buf += decoder.decode(value, { stream: true });
        const blocks = buf.split('\n\n');
        buf = blocks.pop() ?? '';

        for (const block of blocks) {
          const line = block.trim();
          if (!line.startsWith('data: ')) continue;
          const evt = JSON.parse(line.slice(6));

          if (evt.type === 'token') {
            setMessages(m => m.map((msg, i) =>
              i === m.length - 1 ? { ...msg, content: msg.content + evt.content } : msg
            ));
          } else if (evt.type === 'done') {
            setMessages(m => m.map((msg, i) =>
              i === m.length - 1
                ? { ...msg, citations: evt.citations, chunks: evt.chunks }
                : msg
            ));
          } else if (evt.type === 'error') {
            setMessages(m => m.map((msg, i) =>
              i === m.length - 1 ? { ...msg, content: evt.content, isError: true } : msg
            ));
          }
        }
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Unknown error';
      setMessages(m => [...m.slice(0, -1), { role: 'assistant', content: msg, isError: true }]);
    } finally {
      setLoading(false);
    }
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  };

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h2 style={{ margin: 0 }}>Chat</h2>
        <button
          className="btn btn-outline"
          style={{ fontSize: 12, padding: '4px 10px' }}
          onClick={() => setShowFilter(f => !f)}
        >
          {showFilter ? 'Hide filter' : 'Filter docs'}
        </button>
      </div>

      {showFilter && (
        <div style={{ margin: '10px 0 4px' }}>
          <label style={{ fontSize: 12, color: '#555', display: 'block', marginBottom: 4 }}>
            Restrict search to specific docs (comma-separated filenames):
          </label>
          <input
            className="filter-input"
            placeholder="e.g. Returns_and_Refunds.md, Warranty_Policy.md"
            value={filterInput}
            onChange={e => setFilterInput(e.target.value)}
          />
        </div>
      )}

      {/* Message list */}
      <div className="chat-log">
        {messages.length === 0 && (
          <p style={{ color: '#aaa', fontSize: 13, textAlign: 'center', margin: '24px 0' }}>
            Ingest docs, then ask a question.
          </p>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`chat-msg chat-msg-${m.role}`}>
            <div className="chat-role">{m.role === 'user' ? 'You' : 'Assistant'}</div>
            <div className={m.isError ? 'status-err' : undefined} style={{ whiteSpace: 'pre-wrap' }}>
              {m.content}
              {/* Blinking cursor while streaming the last assistant message */}
              {loading && i === messages.length - 1 && m.role === 'assistant' && !m.isError && (
                <span style={{ opacity: 0.4, animation: 'blink 1s step-end infinite' }}>▌</span>
              )}
            </div>

            {/* Citation badges */}
            {m.citations && m.citations.length > 0 && (
              <div style={{ marginTop: 8, display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                {m.citations.map((c, idx) => (
                  <span key={idx} className="badge" title={c.section || ''}>
                    {c.title}{c.section ? ` — ${c.section}` : ''}
                  </span>
                ))}
              </div>
            )}

            {/* Expandable chunks with scores */}
            {m.chunks && m.chunks.length > 0 && (
              <details style={{ marginTop: 8 }}>
                <summary style={{ cursor: 'pointer', fontSize: 13, color: '#555' }}>
                  View {m.chunks.length} supporting chunk{m.chunks.length > 1 ? 's' : ''}
                </summary>
                {m.chunks.map((c, idx) => (
                  <div key={idx} className="chunk-card">
                    <div className="chunk-header">
                      <span style={{ fontWeight: 600 }}>
                        {c.title}{c.section ? ` — ${c.section}` : ''}
                      </span>
                      <span className="score-badge">score {c.score.toFixed(3)}</span>
                    </div>
                    <div style={{ whiteSpace: 'pre-wrap', fontSize: 13, marginTop: 6 }}>
                      {c.text}
                    </div>
                  </div>
                ))}
              </details>
            )}
          </div>
        ))}

        {/* Thinking dots — only before first token arrives (last message still user) */}
        {loading && messages[messages.length - 1]?.role === 'user' && (
          <div className="chat-msg chat-msg-assistant">
            <div className="chat-role">Assistant</div>
            <div className="thinking-dots"><span /><span /><span /></div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input row */}
      <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
        <input
          className="chat-input"
          placeholder="Ask about policy or products…"
          value={query}
          onChange={e => setQuery(e.target.value)}
          onKeyDown={onKey}
          disabled={loading}
        />
        <button className="btn" onClick={send} disabled={loading || !query.trim()}>
          {loading ? 'Thinking…' : 'Send'}
        </button>
      </div>
    </div>
  );
}
