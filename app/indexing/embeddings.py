"""Semantic embedding index for patent evidence chunks.

Uses sentence-transformers (all-MiniLM-L6-v2) for dense retrieval.
Embeddings are stored as numpy .npy files alongside the SQLite DB.

Hybrid scoring combines BM25 FTS5 rank (keyword) with cosine similarity
(semantic), inspired by Verba's hybrid search architecture.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_MODEL: "SentenceTransformer | None" = None  # noqa: F821
_MODEL_NAME = "all-MiniLM-L6-v2"


def _get_model():
    """Lazy-load the sentence-transformers model (thread-safe)."""
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model %s...", _MODEL_NAME)
                    _MODEL = SentenceTransformer(_MODEL_NAME)
                    logger.info("Embedding model loaded.")
                except Exception as exc:
                    logger.warning(
                        "sentence-transformers unavailable (%s). "
                        "Semantic search disabled.",
                        exc,
                    )
                    return None
    return _MODEL


def embed_texts(texts: list[str]) -> np.ndarray | None:
    """Encode a list of texts into L2-normalised embeddings.

    Returns shape (N, D) float32 array, or None if model unavailable.
    """
    model = _get_model()
    if model is None or not texts:
        return None
    try:
        embeddings = model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)
    except Exception as exc:
        logger.warning("Embedding encode failed: %s", exc)
        return None


def embed_query(query: str) -> np.ndarray | None:
    """Encode a single query string. Returns (D,) float32 or None."""
    result = embed_texts([query])
    if result is None:
        return None
    return result[0]


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def _index_path(storage_dir: Path, document_id: str) -> Path:
    return storage_dir / "embeddings" / f"{document_id}.npy"


def _meta_path(storage_dir: Path, document_id: str) -> Path:
    return storage_dir / "embeddings" / f"{document_id}.meta.npy"


def save_embeddings(
    storage_dir: Path,
    document_id: str,
    chunk_ids: list[int],
    embeddings: np.ndarray,
) -> None:
    """Persist embeddings and their chunk_id mapping to disk."""
    idx_path = _index_path(storage_dir, document_id)
    meta_path = _meta_path(storage_dir, document_id)
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(idx_path), embeddings)
    np.save(str(meta_path), np.array(chunk_ids, dtype=np.int64))
    logger.debug(
        "Saved %d embeddings for document %s", len(chunk_ids), document_id
    )


def load_embeddings(
    storage_dir: Path, document_id: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load (embeddings, chunk_ids) for a document, or None if missing."""
    idx_path = _index_path(storage_dir, document_id)
    meta_path = _meta_path(storage_dir, document_id)
    if not idx_path.exists() or not meta_path.exists():
        return None
    try:
        embeddings = np.load(str(idx_path))
        chunk_ids = np.load(str(meta_path))
        return embeddings, chunk_ids
    except Exception as exc:
        logger.warning("Failed to load embeddings for %s: %s", document_id, exc)
        return None


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def cosine_search(
    query_embedding: np.ndarray,
    doc_embeddings: np.ndarray,
    chunk_ids: np.ndarray,
    top_k: int = 50,
) -> list[tuple[int, float]]:
    """Return top-k (chunk_id, cosine_score) pairs.

    Embeddings must be L2-normalised, so cosine = dot product.
    """
    if doc_embeddings.ndim != 2 or len(chunk_ids) == 0:
        return []
    scores = doc_embeddings @ query_embedding  # (N,)
    k = min(top_k, len(scores))
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    return [(int(chunk_ids[i]), float(scores[i])) for i in top_indices]


def semantic_search(
    query: str,
    storage_dir: Path,
    document_id: str,
    top_k: int = 50,
) -> list[tuple[int, float]]:
    """High-level semantic search for a document.

    Returns list of (chunk_id, cosine_score) sorted descending.
    Returns empty list if embeddings unavailable.
    """
    query_emb = embed_query(query)
    if query_emb is None:
        return []
    result = load_embeddings(storage_dir, document_id)
    if result is None:
        return []
    doc_emb, chunk_ids = result
    return cosine_search(query_emb, doc_emb, chunk_ids, top_k=top_k)


# ---------------------------------------------------------------------------
# Hybrid score fusion (inspired by Verba's hybrid search)
# ---------------------------------------------------------------------------

def hybrid_merge(
    fts_results: list[tuple[int, float]],
    semantic_results: list[tuple[int, float]],
    alpha: float = 0.6,
) -> list[tuple[int, float]]:
    """Merge FTS5 BM25 scores and semantic cosine scores.

    Uses min-max normalisation on each list then weighted sum:
        hybrid = alpha * semantic + (1 - alpha) * bm25

    Inspired by Verba's hybrid search weighting pattern.
    alpha=0.6 favours semantic over keyword by default.
    """
    def _normalise(results: list[tuple[int, float]]) -> dict[int, float]:
        if not results:
            return {}
        scores = [s for _, s in results]
        mn, mx = min(scores), max(scores)
        rng = mx - mn or 1.0
        return {cid: (s - mn) / rng for cid, s in results}

    sem_norm = _normalise(semantic_results)
    fts_norm = _normalise(fts_results)

    all_ids = set(sem_norm) | set(fts_norm)
    merged: list[tuple[int, float]] = []
    for cid in all_ids:
        score = alpha * sem_norm.get(cid, 0.0) + (1 - alpha) * fts_norm.get(cid, 0.0)
        merged.append((cid, score))

    merged.sort(key=lambda x: x[1], reverse=True)
    return merged
