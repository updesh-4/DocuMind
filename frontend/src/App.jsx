import React, { useEffect, useRef, useState } from 'react';
import { api } from './api.js';

export default function App() {
  const [docs, setDocs] = useState([]);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [health, setHealth] = useState(null);
  const [error, setError] = useState('');
  const fileRef = useRef(null);
  const endRef = useRef(null);

  const refresh = async () => {
    try {
      const [h, d] = await Promise.all([api.health(), api.listDocuments()]);
      setHealth(h);
      setDocs(d.documents);
    } catch (e) {
      setError('Cannot reach the backend. Is it running on :8000?');
    }
  };

  useEffect(() => { refresh(); }, []);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, busy]);

  const onUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError('');
    try {
      const res = await api.upload(file);
      await refresh();
      setMessages((m) => [
        ...m,
        { role: 'system', text: `Indexed “${res.filename}” — ${res.chunks} chunks ready.` },
      ]);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  const onDelete = async (docId) => {
    try {
      await api.deleteDocument(docId);
      await refresh();
    } catch (err) {
      setError(err.message);
    }
  };

  const onSend = async (e) => {
    e?.preventDefault();
    const q = input.trim();
    if (!q || busy) return;
    setInput('');
    setError('');
    setMessages((m) => [...m, { role: 'user', text: q }]);
    setBusy(true);
    try {
      const res = await api.chat(q);
      setMessages((m) => [...m, { role: 'assistant', text: res.answer, sources: res.sources }]);
    } catch (err) {
      setMessages((m) => [...m, { role: 'assistant', text: `⚠️ ${err.message}`, isError: true }]);
    } finally {
      setBusy(false);
    }
  };

  const ready = health?.gemini_configured;

  return (
    <div className="app">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="brand">
          <div className="logo">◆</div>
          <div>
            <h1>DocuMind</h1>
            <span>RAG document chat</span>
          </div>
        </div>

        <button
          className="upload-btn"
          onClick={() => fileRef.current?.click()}
          disabled={uploading}
        >
          {uploading ? 'Indexing…' : '＋ Upload document'}
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".pdf,.txt,.md,.markdown"
          onChange={onUpload}
          hidden
        />
        <p className="hint">PDF, TXT, or Markdown</p>

        <div className="doc-list">
          {docs.length === 0 && <p className="empty">No documents yet.</p>}
          {docs.map((d) => (
            <div className="doc" key={d.doc_id}>
              <div className="doc-info">
                <span className="doc-name" title={d.filename}>{d.filename}</span>
                <span className="doc-meta">{d.chunks} chunks</span>
              </div>
              <button className="doc-del" onClick={() => onDelete(d.doc_id)} title="Remove">✕</button>
            </div>
          ))}
        </div>

        <div className={`status ${ready ? 'ok' : 'warn'}`}>
          <span className="dot" />
          {ready ? `Gemini · ${health?.chat_model}` : 'API key not configured'}
        </div>
      </aside>

      {/* Chat */}
      <main className="chat">
        <div className="messages">
          {messages.length === 0 && (
            <div className="welcome">
              <h2>Chat with your documents</h2>
              <p>Upload a PDF and ask anything. Answers are grounded in your files and include citations.</p>
              <div className="examples">
                <span>“Summarize the key points”</span>
                <span>“What does it say about pricing?”</span>
                <span>“List the main conclusions”</span>
              </div>
            </div>
          )}

          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role}`}>
              <div className="bubble">
                <div className="text">{m.text}</div>
                {m.sources?.length > 0 && (
                  <div className="sources">
                    <div className="sources-title">Sources</div>
                    {m.sources.map((s) => (
                      <div className="source" key={s.n}>
                        <span className="src-n">[{s.n}]</span>
                        <span className="src-file">{s.filename}</span>
                        <span className="src-score">{(s.score * 100).toFixed(0)}%</span>
                        <p className="src-snip">{s.snippet}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}

          {busy && (
            <div className="msg assistant">
              <div className="bubble">
                <div className="typing"><span /><span /><span /></div>
              </div>
            </div>
          )}
          <div ref={endRef} />
        </div>

        {error && <div className="error-bar">{error}</div>}

        <form className="composer" onSubmit={onSend}>
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={docs.length ? 'Ask about your documents…' : 'Upload a document to begin…'}
            disabled={busy}
          />
          <button type="submit" disabled={busy || !input.trim()}>Send</button>
        </form>
      </main>
    </div>
  );
}
