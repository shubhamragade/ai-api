"""
rag/build_index.py
One-time (or on-startup) script that:
  1. Extracts text from the Fluid AI PDF
  2. Splits it into overlapping chunks
  3. Encodes chunks with sentence-transformers (all-MiniLM-L6-v2)
  4. Builds a FAISS index
  5. Persists the index + chunks to disk
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

# Allow running as a script from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
PDF_PATH   = BASE_DIR / "knowledge" / "Fluid_AI_Knowledge_Base.pdf"
INDEX_PATH = BASE_DIR / "data"      / "faiss_index.bin"
CHUNKS_PATH= BASE_DIR / "data"      / "chunks.json"

# ── Chunking config ────────────────────────────────────────────────────────────
CHUNK_SIZE    = 500   # characters per chunk
CHUNK_OVERLAP = 100   # characters of overlap between consecutive chunks
MIN_CHUNK_LEN = 60    # discard chunks shorter than this


# ── Helpers ────────────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract all text from the PDF using pypdf."""
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
        logger.debug("Page %d: %d chars", i + 1, len(text))
    full_text = "\n\n".join(pages)
    logger.info("Extracted %d characters from %d pages", len(full_text), len(pages))
    return full_text


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping fixed-size character chunks.
    Chunks shorter than MIN_CHUNK_LEN are discarded.
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if len(chunk) >= MIN_CHUNK_LEN:
            chunks.append(chunk)
        start += size - overlap
    logger.info("Created %d chunks (size=%d, overlap=%d)", len(chunks), size, overlap)
    return chunks


def embed_chunks(chunks: list[str]) -> np.ndarray:
    """
    Encode chunks with sentence-transformers all-MiniLM-L6-v2.
    Downloads the model on first run (~80 MB).
    """
    from sentence_transformers import SentenceTransformer
    logger.info("Loading sentence-transformers model (all-MiniLM-L6-v2) …")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    logger.info("Encoding %d chunks …", len(chunks))
    embeddings = model.encode(
        chunks,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=False,   # FAISSVectorStore normalises internally
    )
    return np.array(embeddings, dtype=np.float32)


# ── Main builder ───────────────────────────────────────────────────────────────

def build_index(force: bool = False) -> FAISSVectorStore:
    """
    Build and save the FAISS index.

    Args:
        force: If True, rebuild even when the index already exists on disk.

    Returns:
        The populated FAISSVectorStore instance.
    """
    if not force and INDEX_PATH.exists() and CHUNKS_PATH.exists():
        logger.info("Index already exists — loading from disk (pass force=True to rebuild).")
        return FAISSVectorStore.load(INDEX_PATH, CHUNKS_PATH)

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge base PDF not found at: {PDF_PATH}\n"
            "Place the PDF at: knowledge/Fluid_AI_Knowledge_Base.pdf"
        )

    logger.info("Building index from: %s", PDF_PATH)

    # Step 1: Extract text
    text = extract_text_from_pdf(PDF_PATH)
    if not text.strip():
        raise ValueError("No text could be extracted from the PDF. Check the file.")

    # Step 2: Chunk
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No chunks generated. The document may be empty or too short.")

    # Step 3: Embed
    embeddings = embed_chunks(chunks)

    # Step 4: Build FAISS index
    store = FAISSVectorStore(dimension=embeddings.shape[1])
    store.add(embeddings, chunks)

    # Step 5: Persist
    store.save(INDEX_PATH, CHUNKS_PATH)
    logger.info("✅ Index built and saved — %d vectors", store.total_vectors)

    return store


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    parser = argparse.ArgumentParser(description="Build the Fluid AI FAISS knowledge index.")
    parser.add_argument(
        "--force", action="store_true", help="Rebuild index even if it already exists."
    )
    args = parser.parse_args()

    store = build_index(force=args.force)
    print(f"\n✅ Done — {store.total_vectors} vectors indexed.")
    print(f"   Index:  {INDEX_PATH}")
    print(f"   Chunks: {CHUNKS_PATH}")
