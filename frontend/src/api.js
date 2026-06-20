// Thin API client. In dev, Vite proxies /api -> http://localhost:8000.
const BASE = '/api';

async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => fetch(`${BASE}/health`).then(handle),

  listDocuments: () => fetch(`${BASE}/documents`).then(handle),

  upload: (file) => {
    const form = new FormData();
    form.append('file', file);
    return fetch(`${BASE}/upload`, { method: 'POST', body: form }).then(handle);
  },

  deleteDocument: (docId) =>
    fetch(`${BASE}/documents/${docId}`, { method: 'DELETE' }).then(handle),

  chat: (question) =>
    fetch(`${BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    }).then(handle),
};
