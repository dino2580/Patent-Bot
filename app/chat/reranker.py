"""Cross-encoder reranker for two-stage retrieval.

Implements the two-stage retrieval pattern from PaperQA's gather_evidence flow:
  Stage 1: Broad retrieval (hybrid BM25 + semantic) → top 50 candidates
  Stage 2: Cross-encoder reranking → top K precise results

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - ~80MB, runs on CPU in <200ms for 50 candidates
  - Fine-tuned on MS-MARCO for passage relevance ranking

Graceful degradation: if the model is unavailable, falls back to the
original scores from Stage 1.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_RERANKER_LOCK = threading.Lock()
_RERANKER = None
_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_RERANKER_AVAILABLE: bool | None = None  # None = untested


def _get_reranker():
    """Lazy-load the cross-encoder (thread-safe)."""
    global _RERANKER, _RERANKER_AVAILABLE
    if _RERANKER_AVAILABLE is False:
        return None
    if _RERANKER is None:
        with _RERANKER_LOCK:
            if _RERANKER is None:
                try:
                    from sentence_transformers import CrossEncoder

                    logger.info("Loading cross-encoder reranker %s...", _RERANKER_MODEL)
                    _RERANKER = CrossEncoder(_RERANKER_MODEL, max_length=512)
                    _RERANKER_AVAILABLE = True
                    logger.info("Cross-encoder reranker loaded.")
                except Exception as exc:
                    logger.warning(
                        "Cross-encoder unavailable (%s). Reranking disabled.", exc
                    )
                    _RERANKER_AVAILABLE = False
                    return None
    return _RERANKER


@dataclass
class RankedCandidate:
    chunk_id: int
    score: float          # Cross-encoder score (or fallback hybrid score)
    reranked: bool = False


def rerank(
    query: str,
    candidates: list[tuple[int, str, float]],
    top_k: int = 10,
) -> list[RankedCandidate]:
    """Rerank candidates using cross-encoder.

    Args:
        query: The user question string.
        candidates: List of (chunk_id, text, hybrid_score) tuples from Stage 1.
        top_k: Number of results to return after reranking.

    Returns:
        List of RankedCandidate sorted by score descending.

    This implements the PaperQA two-stage pattern:
        gather_evidence → [rerank] → generate_answer
    """
    if not candidates:
        return []

    reranker = _get_reranker()

    if reranker is None:
        # Graceful fallback: use hybrid scores from Stage 1
        logger.debug("Reranker unavailable, using Stage-1 scores as fallback.")
        sorted_cands = sorted(candidates, key=lambda x: x[2], reverse=True)
        return [
            RankedCandidate(chunk_id=cid, score=score, reranked=False)
            for cid, _, score in sorted_cands[:top_k]
        ]

    try:
        pairs = [[query, text] for _, text, _ in candidates]
        scores = reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [
            RankedCandidate(chunk_id=cid, score=float(score), reranked=True)
            for (cid, _, _), score in ranked[:top_k]
        ]
    except Exception as exc:
        logger.warning("Cross-encoder predict failed (%s), using Stage-1 fallback.", exc)
        sorted_cands = sorted(candidates, key=lambda x: x[2], reverse=True)
        return [
            RankedCandidate(chunk_id=cid, score=score, reranked=False)
            for cid, _, score in sorted_cands[:top_k]
        ]
