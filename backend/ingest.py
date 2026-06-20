"""Document ingestion: extract text from uploaded files and split into chunks."""
from __future__ import annotations

import io
import re
from pypdf import PdfReader


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from a PDF, TXT, or Markdown file."""
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    if name.endswith((".txt", ".md", ".markdown")):
        return file_bytes.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {filename}. Use PDF, TXT, or MD.")


def _clean(text: str) -> str:
    # Collapse excessive whitespace while keeping paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping word-based chunks.

    Overlap preserves context across chunk boundaries so retrieval doesn't
    lose information split mid-sentence.
    """
    text = _clean(text)
    if not text:
        return []

    words = text.split(" ")
    # Approximate words-per-chunk from a character budget (~5 chars/word + space).
    words_per_chunk = max(50, chunk_size // 6)
    overlap_words = max(0, overlap // 6)
    step = max(1, words_per_chunk - overlap_words)

    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + words_per_chunk]).strip()
        if chunk:
            chunks.append(chunk)
        if start + words_per_chunk >= len(words):
            break
    return chunks
