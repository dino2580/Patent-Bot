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
import re
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_RERANKER_LOCK = threading.Lock()
_RERANKER = None
_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_RERANKER_AVAILABLE: bool | None = None  # None = untested
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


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
        # Graceful fallback: use lightweight lexical heuristics on top of Stage-1 scores.
        logger.debug("Reranker unavailable, using heuristic Stage-1 fallback.")
        sorted_cands = sorted(
            candidates,
            key=lambda item: _fallback_score(query, item[1], item[2]),
            reverse=True,
        )
        return [
            RankedCandidate(
                chunk_id=cid,
                score=_fallback_score(query, text, stage1_score),
                reranked=False,
            )
            for cid, text, stage1_score in sorted_cands[:top_k]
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
        sorted_cands = sorted(
            candidates,
            key=lambda item: _fallback_score(query, item[1], item[2]),
            reverse=True,
        )
        return [
            RankedCandidate(
                chunk_id=cid,
                score=_fallback_score(query, text, stage1_score),
                reranked=False,
            )
            for cid, text, stage1_score in sorted_cands[:top_k]
        ]


def _fallback_score(query: str, text: str, stage1_score: float) -> float:
    """Blend Stage-1 score with cheap lexical signals when the model is unavailable."""
    score = float(stage1_score)
    query_lower = query.lower()
    text_lower = text.lower()
    query_tokens = {
        token.lower()
        for token in _TOKEN_RE.findall(query_lower)
        if len(token) > 1
    }
    text_tokens = {
        token.lower()
        for token in _TOKEN_RE.findall(text_lower)
        if len(token) > 1
    }
    overlap = len(query_tokens & text_tokens)
    score += overlap * 0.35
    if "claim" in query_lower and "claim" in text_lower:
        score += 2.5
    if "figure" in query_lower or "fig" in query_lower or "drawing" in query_lower:
        if any(term in text_lower for term in ("figure", "drawing", "reference numeral")):
            score += 1.5
    if any(term in query_lower for term in ("reaction", "chemistry", "equation", "formula")):
        if any(term in text_lower for term in ("reaction", "equation", "formula", "rwgs")):
            score += 1.5
    return score
