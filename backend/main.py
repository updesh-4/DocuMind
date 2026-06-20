"""DocuMind API — a RAG document chatbot.

Endpoints:
  GET    /api/health            -> service + config status
  POST   /api/upload            -> ingest a document (PDF/TXT/MD)
  GET    /api/documents         -> list ingested documents
  DELETE /api/documents/{id}    -> remove a document
  POST   /api/chat              -> ask a question, get a grounded answer + sources
"""
from __future__ import annotations

import uuid
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import settings
from ingest import extract_text, chunk_text
from embeddings import embed_texts, embed_query
from llm import generate_answer
from vectorstore import store

app = FastAPI(title="DocuMind API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten to your frontend origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "gemini_configured": settings.configured,
        "documents": len(store.list_documents()),
        "chat_model": settings.CHAT_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    if not settings.configured:
        raise HTTPException(503, "Server missing GEMINI_API_KEY. See backend/.env.example.")

    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty file.")

    try:
        text = extract_text(raw, file.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))

    chunks = chunk_text(text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    if not chunks:
        raise HTTPException(400, "No readable text found in the document.")

    try:
        vectors = await embed_texts(chunks)
    except httpx.HTTPStatusError as e:
        raise HTTPException(502, f"Embedding API error: {e.response.text[:200]}")

    doc_id = str(uuid.uuid4())
    n = store.add(doc_id, file.filename, chunks, vectors)
    return {"doc_id": doc_id, "filename": file.filename, "chunks": n}


@app.get("/api/documents")
def list_documents():
    return {"documents": store.list_documents()}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    removed = store.delete(doc_id)
    if not removed:
        raise HTTPException(404, "Document not found.")
    return {"deleted": doc_id, "chunks_removed": removed}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "Question is empty.")
    if not settings.configured:
        raise HTTPException(503, "Server missing GEMINI_API_KEY. See backend/.env.example.")
    if not store.list_documents():
        raise HTTPException(400, "No documents uploaded yet. Upload a file first.")

    try:
        q_vec = await embed_query(question)
        contexts = store.search(q_vec, settings.TOP_K)
        answer = await generate_answer(question, contexts)
    except httpx.HTTPStatusError as e:
        raise HTTPException(502, f"Gemini API error: {e.response.text[:200]}")

    sources = [
        {
            "n": i + 1,
            "filename": c["filename"],
            "snippet": (c["text"][:240] + "…") if len(c["text"]) > 240 else c["text"],
            "score": round(c["score"], 3),
        }
        for i, c in enumerate(contexts)
    ]
    return {"answer": answer, "sources": sources}


@app.get("/")
def root():
    return {"name": "DocuMind API", "docs": "/docs", "health": "/api/health"}
