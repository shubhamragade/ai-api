"""
rag/vector_store.py
FAISS vector store wrapper with cosine-similarity search, persistence, and metadata.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

logger = logging.getLogger(__name__)

DIMENSION = 384  # all-MiniLM-L6-v2 output dimension


class FAISSVectorStore:
    """
    A thin wrapper around a FAISS IndexFlatIP index that:
    - Normalises embeddings for cosine-similarity search
    - Stores raw text chunks alongside the index
    - Supports disk persistence (save / load)
    """

    def __init__(self, dimension: int = DIMENSION) -> None:
        self.dimension = dimension
        # IndexFlatIP = exact inner-product search (cosine after L2 normalisation)
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self.chunks: list[str] = []

    # ── Mutators ────────────────────────────────────────────────────────────────

    def add(self, embeddings: np.ndarray, chunks: list[str]) -> None:
        """
        Add embeddings and their corresponding text chunks to the store.
        Embeddings are L2-normalised in-place before being added to the index.
        """
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        # Copy so the caller's array isn't mutated
        embs = np.copy(embeddings)
        faiss.normalize_L2(embs)
        self.index.add(embs)
        self.chunks.extend(chunks)
        logger.debug("Added %d vectors; total: %d", len(chunks), self.index.ntotal)

    # ── Search ──────────────────────────────────────────────────────────────────

    def search(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> list[dict]:
        """
        Search for the top-k most similar chunks.

        Args:
            query_embedding: shape (1, D) float32 array.
            top_k: number of results to return.

        Returns:
            List of dicts: [{"chunk": str, "score": float, "index": int}]
        """
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)
        q = np.copy(query_embedding).reshape(1, -1)
        faiss.normalize_L2(q)

        actual_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                results.append(
                    {"chunk": self.chunks[idx], "score": float(score), "index": int(idx)}
                )
        return results

    # ── Persistence ─────────────────────────────────────────────────────────────

    def save(self, index_path: Path, chunks_path: Path) -> None:
        """Persist FAISS index and chunks to disk."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)
        logger.info("Saved index (%d vectors) → %s", self.index.ntotal, index_path)

    @classmethod
    def load(cls, index_path: Path, chunks_path: Path) -> "FAISSVectorStore":
        """Load a previously saved FAISS index and chunks from disk."""
        store = cls()
        store.index = faiss.read_index(str(index_path))
        with open(chunks_path, "r", encoding="utf-8") as f:
            store.chunks = json.load(f)
        # Infer dimension from loaded index
        store.dimension = store.index.d
        logger.info(
            "Loaded index: %d vectors, dimension=%d", store.index.ntotal, store.dimension
        )
        return store

    # ── Properties ──────────────────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self.index.ntotal

    @property
    def is_empty(self) -> bool:
        return self.index.ntotal == 0
