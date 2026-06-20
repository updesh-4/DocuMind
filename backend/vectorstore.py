"""A lightweight persistent vector store using NumPy cosine similarity.

Kept dependency-free on purpose so it runs anywhere. The interface (add /
search / delete / list) mirrors a real vector DB, so swapping in Chroma,
Qdrant, or pgvector later is a drop-in change — see README "Scaling up".
"""
from __future__ import annotations

import json
import os
import uuid
import threading
import numpy as np

from config import settings


class VectorStore:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self._vec_path = os.path.join(data_dir, "vectors.npy")
        self._meta_path = os.path.join(data_dir, "meta.json")
        self._lock = threading.Lock()

        self.vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.meta: list[dict] = []   # parallel to rows of self.vectors
        self._load()

    # ----- persistence -----
    def _load(self) -> None:
        if os.path.exists(self._vec_path) and os.path.exists(self._meta_path):
            self.vectors = np.load(self._vec_path)
            with open(self._meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)

    def _save(self) -> None:
        np.save(self._vec_path, self.vectors)
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False)

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return m / norms

    # ----- operations -----
    def add(self, doc_id: str, filename: str, chunks: list[str], embeddings: list[list[float]]) -> int:
        with self._lock:
            new = np.array(embeddings, dtype=np.float32)
            if self.vectors.size == 0:
                self.vectors = new
            else:
                self.vectors = np.vstack([self.vectors, new])
            for idx, text in enumerate(chunks):
                self.meta.append({
                    "id": str(uuid.uuid4()),
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunk_index": idx,
                    "text": text,
                })
            self._save()
            return len(chunks)

    def search(self, query_embedding: list[float], k: int) -> list[dict]:
        with self._lock:
            if self.vectors.size == 0:
                return []
            q = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
            mat = self._normalize(self.vectors)
            qn = self._normalize(q)
            scores = (mat @ qn.T).ravel()
            top = np.argsort(-scores)[:k]
            results = []
            for i in top:
                item = dict(self.meta[int(i)])
                item["score"] = float(scores[int(i)])
                results.append(item)
            return results

    def list_documents(self) -> list[dict]:
        with self._lock:
            docs: dict[str, dict] = {}
            for m in self.meta:
                d = docs.setdefault(m["doc_id"], {
                    "doc_id": m["doc_id"],
                    "filename": m["filename"],
                    "chunks": 0,
                })
                d["chunks"] += 1
            return list(docs.values())

    def delete(self, doc_id: str) -> int:
        with self._lock:
            keep = [i for i, m in enumerate(self.meta) if m["doc_id"] != doc_id]
            removed = len(self.meta) - len(keep)
            if removed:
                self.vectors = self.vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
                self.meta = [self.meta[i] for i in keep]
                self._save()
            return removed


store = VectorStore(settings.DATA_DIR)
