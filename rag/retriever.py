"""
rag/retriever.py
Retriever class: embeds queries with sentence-transformers and searches the FAISS index.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from rag.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)

BASE_DIR    = Path(__file__).parent.parent
INDEX_PATH  = BASE_DIR / "data" / "faiss_index.bin"
CHUNKS_PATH = BASE_DIR / "data" / "chunks.json"


class Retriever:
    """
    Loads the persisted FAISS index and sentence-transformers model,
    then retrieves the top-k most relevant chunks for any query.
    """

    def __init__(self, index_path: Path = INDEX_PATH, chunks_path: Path = CHUNKS_PATH) -> None:
        self._model = None          # lazy-loaded
        self._store: FAISSVectorStore | None = None
        self._index_path = index_path
        self._chunks_path = chunks_path

    # ── Initialization ─────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load the sentence-transformer model and the FAISS index."""
        from sentence_transformers import SentenceTransformer

        logger.info("Loading sentence-transformers model …")
        self._model = SentenceTransformer("all-MiniLM-L6-v2")

        logger.info("Loading FAISS index from %s …", self._index_path)
        self._store = FAISSVectorStore.load(self._index_path, self._chunks_path)
        logger.info(
            "Retriever ready — %d chunks available", self._store.total_vectors
        )

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """
        Return the top-k most relevant text chunks for the given query.

        Args:
            query: User question string.
            top_k: Number of chunks to retrieve.

        Returns:
            List of raw text chunk strings, ordered by relevance (best first).
        """
        if self._model is None or self._store is None:
            raise RuntimeError("Retriever not initialized. Call load() first.")

        # Embed query
        embedding = self._model.encode([query], normalize_embeddings=False)
        embedding = np.array(embedding, dtype=np.float32)

        # Search
        results = self._store.search(embedding, top_k=top_k)
        chunks = [r["chunk"] for r in results]

        logger.debug(
            "Query '%s' → %d chunks (top score=%.3f)",
            query[:60], len(results), results[0]["score"] if results else 0.0,
        )
        return chunks

    def retrieve_with_scores(self, query: str, top_k: int = 3) -> list[dict]:
        """Same as retrieve() but returns dicts with chunk + similarity score."""
        if self._model is None or self._store is None:
            raise RuntimeError("Retriever not initialized. Call load() first.")

        embedding = self._model.encode([query], normalize_embeddings=False)
        embedding = np.array(embedding, dtype=np.float32)
        return self._store.search(embedding, top_k=top_k)

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._store is not None

    @property
    def total_chunks(self) -> int:
        return self._store.total_vectors if self._store else 0
