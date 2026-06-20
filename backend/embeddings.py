"""Embeddings via Google Gemini (text-embedding-004)."""
from __future__ import annotations

import httpx
from config import settings


async def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Return an embedding vector for each input text.

    Uses Gemini's batchEmbedContents endpoint, chunked to stay within limits.
    task_type is RETRIEVAL_DOCUMENT for stored chunks and RETRIEVAL_QUERY for
    user questions — this asymmetric embedding improves retrieval quality.
    """
    if not settings.configured:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")

    model = f"models/{settings.EMBEDDING_MODEL}"
    url = f"{settings.GEMINI_BASE}/{model}:batchEmbedContents?key={settings.GEMINI_API_KEY}"

    out: list[list[float]] = []
    batch_size = 100
    async with httpx.AsyncClient(timeout=60) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            payload = {
                "requests": [
                    {
                        "model": model,
                        "content": {"parts": [{"text": t}]},
                        "taskType": task_type,
                    }
                    for t in batch
                ]
            }
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            out.extend(e["values"] for e in data["embeddings"])
    return out


async def embed_query(text: str) -> list[float]:
    vecs = await embed_texts([text], task_type="RETRIEVAL_QUERY")
    return vecs[0]
