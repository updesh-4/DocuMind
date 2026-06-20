# DocuMind

> **Chat with your documents.** Upload PDFs (or text/markdown), ask questions in natural language, and get answers that are **grounded in your files** — with inline citations and an explicit "I couldn't find that" when the answer isn't in the docs.

DocuMind is a from-scratch **Retrieval-Augmented Generation (RAG)** application: it parses documents, chunks them, embeds each chunk into a vector space, retrieves the most relevant passages for a question, and asks an LLM to answer **only** from that retrieved context — the core technique behind modern, hallucination-resistant AI assistants.

---

## Why this project

Most "AI chatbots" just forward your prompt to an LLM. DocuMind demonstrates the real engineering behind document AI:

- **Embeddings & semantic search** — questions are matched to passages by *meaning*, not keywords
- **Grounding & citations** — every answer cites the source passages it used
- **Anti-hallucination** — the model is instructed to refuse when the context lacks the answer
- **Clean, swappable architecture** — vector store, embedder, and LLM are isolated modules

---

## How it works (RAG pipeline)

```
        ┌─────────── INGESTION ───────────┐         ┌─────────── QUERY ───────────┐
PDF ──▶ extract ──▶ chunk ──▶ embed ──▶ store   question ──▶ embed ──▶ similarity
                                  │                                        │
                                  ▼                                        ▼
                            vector index  ◀───────── top-k retrieve ───────┘
                                                                           │
                                                          context + question ──▶ LLM ──▶ cited answer
```

1. **Extract** text from the upload (`pypdf` for PDFs)
2. **Chunk** into overlapping windows so context isn't lost at boundaries
3. **Embed** each chunk with Gemini `text-embedding-004` (asymmetric document/query embeddings)
4. **Store** vectors in a persistent NumPy cosine-similarity index
5. **Retrieve** the top-k most similar chunks for the question
6. **Generate** an answer with `gemini-1.5-flash`, grounded in the retrieved chunks, with `[1][2]` citations

---

## Tech Stack

| Layer | Tech |
|-------|------|
| Backend | Python, FastAPI, httpx, pypdf, NumPy |
| AI | Google Gemini — embeddings + chat |
| Retrieval | Custom persistent vector store (cosine similarity) |
| Frontend | React, Vite (proxy to API) |

---

## Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+
- A free Gemini API key → https://aistudio.google.com/apikey

### 1. Backend
```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env          # then paste your GEMINI_API_KEY
uvicorn main:app --reload --port 8000
```
API docs available at `http://localhost:8000/docs`.

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. The Vite dev server proxies `/api` to the backend automatically.

---

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/api/health` | Service + config status |
| `POST` | `/api/upload` | Ingest a document (multipart `file`) |
| `GET`  | `/api/documents` | List ingested documents |
| `DELETE` | `/api/documents/{id}` | Remove a document |
| `POST` | `/api/chat` | `{ "question": "..." }` → grounded answer + sources |

---

## Scaling up (production roadmap)

The vector store is intentionally a clean, dependency-free module so it can be swapped without touching the rest of the app:

- **Vector DB:** replace `vectorstore.py` with Chroma, Qdrant, Pinecone, or `pgvector`
- **Reranking:** add a cross-encoder reranker after retrieval for higher precision
- **Streaming:** stream tokens from Gemini to the UI
- **Auth & multi-tenant:** per-user document collections
- **Evaluation:** add a RAG eval harness (faithfulness, answer relevance)

---

## Author

**Updesh Bajaj** — [Portfolio](https://updesh-4.github.io/Portfolio/) · [GitHub](https://github.com/updesh-4) · [LinkedIn](https://linkedin.com/in/updesh-bajaj)
