"""Answer generation via Gemini, grounded strictly in retrieved context."""
from __future__ import annotations

import httpx
from config import settings

SYSTEM_PROMPT = """You are DocuMind, a careful document assistant.
Answer the user's question using ONLY the numbered context passages provided.
Rules:
- Cite the passages you use with bracketed numbers like [1], [2].
- If the answer is not contained in the context, say: "I couldn't find that in the uploaded documents." Do not invent facts.
- Be concise and accurate. Quote short phrases when helpful.
"""


def _build_prompt(question: str, contexts: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(contexts, start=1):
        blocks.append(f"[{i}] (from {c['filename']}):\n{c['text']}")
    context_text = "\n\n".join(blocks) if blocks else "(no context retrieved)"
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"=== CONTEXT ===\n{context_text}\n\n"
        f"=== QUESTION ===\n{question}\n\n"
        f"=== ANSWER ==="
    )


async def generate_answer(question: str, contexts: list[dict]) -> str:
    if not settings.configured:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")

    model = f"models/{settings.CHAT_MODEL}"
    url = f"{settings.GEMINI_BASE}/{model}:generateContent?key={settings.GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": _build_prompt(question, contexts)}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
    }
    async with httpx.AsyncClient(timeout=90) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError):
        return "I couldn't generate an answer. Please try rephrasing your question."
