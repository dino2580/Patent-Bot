"""Two-stage evidence retrieval pipeline.

Stage 1: Hybrid retrieval (FTS5 BM25 + semantic cosine) → top 50 candidates
Stage 2: Cross-encoder reranking (ms-marco) → top K for synthesis

Inspired by:
  - PaperQA's gather_evidence agentic tool (two-pass evidence collection)
  - Verba's hybrid search (BM25 + semantic with configurable alpha weighting)
  - The original route_question bonuses are preserved as a signal injected
    into the final merged score.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.chat.reranker import rerank
from app.db.models import EvidenceChunkRow
from app.indexing.embeddings import hybrid_merge, semantic_search

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class EvidenceCandidate:
    chunk_id: int
    document_id: str
    page_number: int
    section: str | None
    block_type: str
    text: str
    bbox: list[float] | None
    confidence: float | None
    source: str
    score: float = 0.0

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.chunk_id,
            "page_number": self.page_number,
            "section": self.section,
            "block_type": self.block_type,
            "text": self.text,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "source": self.source,
            "score": round(self.score, 4),
        }


def route_question(question: str) -> list[str]:
    lowered = question.lower()
    routes: list[str] = []
    if any(term in lowered for term in ("claim", "limitation", "dependent", "independent")):
        routes.append("claims")
    if any(term in lowered for term in ("fig", "figure", "drawing", "reference numeral")):
        routes.append("drawings")
    if re.search(r"\b\d{2,5}\b", question):
        routes.append("reference_numerals")
    if any(term in lowered for term in ("compare", "difference", "versus", " vs ")):
        routes.append("comparison")
    if any(term in lowered for term in ("abstract", "summary", "background", "description")):
        routes.append("specification")
    if any(
        term in lowered
        for term in (
            "reaction",
            "reactant",
            "product",
            "equation",
            "formula",
            "chemistry",
            "rwgs",
            "syngas",
            "methanol",
            "fischer-tropsch",
        )
    ):
        routes.append("chemistry")
    if not routes:
        routes.append("general")
    return list(dict.fromkeys(routes))


class HybridEvidenceRetriever:
    """Two-stage retrieval: hybrid FTS5+semantic → cross-encoder reranking.

    Stage 1 (broad): candidates via FTS5 BM25 + semantic cosine (Verba-style hybrid)
    Stage 2 (precise): cross-encoder reranking (PaperQA gather_evidence pattern)
    """

    # Stage 1: pull up to this many candidates before reranking
    STAGE1_K = 50

    def retrieve(
        self,
        session: Session,
        *,
        document_id: str,
        question: str,
        max_evidence: int,
        storage_dir: Path | None = None,
        stage1_k: int | None = None,
        use_semantic: bool = True,
        use_reranker: bool = True,
    ) -> list[EvidenceCandidate]:
        """Run full two-stage retrieval pipeline."""
        routes = route_question(question)
        stage1_limit = stage1_k or self.STAGE1_K

        # ── Stage 1a: FTS5 keyword search ─────────────────────────────────
        fts_results = self._fts_search(session, document_id, question, limit=stage1_limit)

        # ── Stage 1b: Semantic cosine search ──────────────────────────────
        sem_results: list[tuple[int, float]] = []
        if storage_dir and use_semantic:
            try:
                sem_results = semantic_search(
                    question, storage_dir, document_id, top_k=stage1_limit
                )
            except Exception as exc:
                logger.warning("Semantic search failed: %s", exc)

        # ── Stage 1c: Hybrid merge (Verba-style weighted fusion) ──────────
        if sem_results:
            merged = hybrid_merge(fts_results, sem_results, alpha=0.6)
        else:
            # Pure FTS fallback (original behaviour)
            merged = fts_results

        # Apply route bonuses to Stage 1 scores
        merged = self._apply_route_bonuses(session, merged, routes, document_id)

        # Trim to Stage 1 pool
        merged = merged[: stage1_limit]

        if "chemistry" in routes:
            chemistry_results = self._chemistry_scan(session, document_id, question, limit=stage1_limit)
            merged = self._merge_ranked_lists(merged, chemistry_results)

        if not merged:
            return []

        if not use_reranker:
            rows_by_id = self._load_rows(session, [cid for cid, _ in merged[:max_evidence]])
            results: list[EvidenceCandidate] = []
            for cid, score in merged[:max_evidence]:
                row = rows_by_id.get(cid)
                if row:
                    results.append(_candidate_from_row(row, score=score))
            return results

        # ── Stage 2: Cross-encoder reranking (PaperQA pattern) ────────────
        chunk_ids = [cid for cid, _ in merged]
        rows_by_id = self._load_rows(session, chunk_ids)

        stage2_input = [
            (
                cid,
                " ".join(
                    part
                    for part in (
                        rows_by_id[cid].section,
                        rows_by_id[cid].block_type,
                        rows_by_id[cid].text,
                    )
                    if part
                ),
                score,
            )
            for cid, score in merged
            if cid in rows_by_id
        ]

        ranked = rerank(question, stage2_input, top_k=max_evidence)

        # Build final EvidenceCandidate list
        results: list[EvidenceCandidate] = []
        for rc in ranked:
            row = rows_by_id.get(rc.chunk_id)
            if row:
                results.append(_candidate_from_row(row, score=rc.score))

        return results

    def _chemistry_scan(
        self,
        session: Session,
        document_id: str,
        question: str,
        limit: int,
    ) -> list[tuple[int, float]]:
        rows = list(
            session.scalars(
                select(EvidenceChunkRow).where(
                    EvidenceChunkRow.document_id == document_id
                )
            )
        )
        scored: list[tuple[int, float]] = []
        for row in rows:
            text = row.text.lower()
            score = 0.0
            if any(term in text for term in ("formula", "equation", "reaction", "rwgs")):
                score += 4.0
            if any(term in text for term in ("co2", "h2", "co", "h2o", "methanol", "syngas", "dme")):
                score += 3.0
            if any(term in text for term in ("reactant", "product")):
                score += 2.0
            if re.search(r"(→|->|⇌|<=>|=)", row.text):
                score += 2.0
            if row.section and row.section.lower() in {"claims", "detailed description", "summary"}:
                score += 1.0
            if score > 0:
                scored.append((row.id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def _merge_ranked_lists(
        self,
        primary: list[tuple[int, float]],
        secondary: list[tuple[int, float]],
    ) -> list[tuple[int, float]]:
        merged: dict[int, float] = {}
        for cid, score in primary:
            merged[cid] = score
        for cid, score in secondary:
            merged[cid] = max(merged.get(cid, score), score)
        return sorted(merged.items(), key=lambda x: x[1], reverse=True)

    def rank(
        self,
        question: str,
        candidates: list[EvidenceCandidate],
    ) -> list[EvidenceCandidate]:
        """Rank a provided list of candidates (for test compatibility)."""
        from dataclasses import replace
        
        stage2_input = [
            (
                c.chunk_id,
                " ".join(
                    part
                    for part in (c.section, c.block_type, c.text)
                    if part
                ),
                c.score or 0.0,
            )
            for c in candidates
        ]
        # Use Stage 2 reranker directly
        ranked = rerank(question, stage2_input, top_k=len(candidates))
        
        cands_by_id = {c.chunk_id: c for c in candidates}
        results = []
        for rc in ranked:
            c = cands_by_id.get(rc.chunk_id)
            if c:
                results.append(replace(c, score=rc.score))
        return results

    # ------------------------------------------------------------------
    # Stage 1a — FTS5 keyword search
    # ------------------------------------------------------------------

    def _fts_search(
        self, session: Session, document_id: str, question: str, limit: int
    ) -> list[tuple[int, float]]:
        """BM25 via SQLite FTS5 virtual table."""
        try:
            # SQLite FTS5 bm25() returns negative score so we negate
            stmt = text(
                "SELECT chunk_id, -bm25(evidence_fts) AS bm25_score "
                "FROM evidence_fts "
                "WHERE evidence_fts MATCH :q AND document_id = :doc_id "
                "ORDER BY bm25_score DESC "
                "LIMIT :k"
            )
            rows = session.execute(
                stmt,
                {"q": _fts_query(question), "doc_id": document_id, "k": limit},
            ).fetchall()
            return [(r[0], float(r[1])) for r in rows]
        except Exception as exc:
            logger.warning("FTS5 search failed (%s), falling back to full scan.", exc)
            return self._fallback_scan(session, document_id, question, limit=limit)

    def _fallback_scan(
        self, session: Session, document_id: str, question: str, limit: int
    ) -> list[tuple[int, float]]:
        """Full-scan keyword fallback when FTS5 is unavailable."""
        rows = list(
            session.scalars(
                select(EvidenceChunkRow).where(
                    EvidenceChunkRow.document_id == document_id
                )
            )
        )
        qtoks = _tokens(question)
        scored = []
        for row in rows:
            etoks = _tokens(row.text)
            overlap = len(qtoks & etoks)
            if overlap:
                scored.append((row.id, float(overlap)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: limit]

    # ------------------------------------------------------------------
    # Route bonuses (preserved from original, applied after merge)
    # ------------------------------------------------------------------

    def _apply_route_bonuses(
        self,
        session: Session,
        merged: list[tuple[int, float]],
        routes: list[str],
        document_id: str,
    ) -> list[tuple[int, float]]:
        """Boost route-matched chunks in the Stage 1 pool."""
        if not merged:
            return merged
        chunk_ids = [cid for cid, _ in merged]
        rows = self._load_rows(session, chunk_ids)
        result = []
        for cid, score in merged:
            row = rows.get(cid)
            bonus = _route_bonus(routes, row) if row else 0.0
            result.append((cid, score + bonus * 0.1))  # small weight to not drown semantic
        result.sort(key=lambda x: x[1], reverse=True)
        return result

    def _load_rows(
        self, session: Session, chunk_ids: list[int]
    ) -> dict[int, EvidenceChunkRow]:
        if not chunk_ids:
            return {}
        rows = list(
            session.scalars(
                select(EvidenceChunkRow).where(EvidenceChunkRow.id.in_(chunk_ids))
            )
        )
        return {row.id: row for row in rows}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fts_query(question: str) -> str:
    """Convert free-text question to FTS5 match expression."""
    terms = [t for t in TOKEN_PATTERN.findall(question) if len(t) > 2]
    if not terms:
        return question
    # Use OR so partial matches still surface
    return " OR ".join(f'"{t}"' for t in terms[:20])


def _candidate_from_row(row: EvidenceChunkRow, score: float = 0.0) -> EvidenceCandidate:
    return EvidenceCandidate(
        chunk_id=row.id,
        document_id=row.document_id,
        page_number=row.page_number,
        section=row.section,
        block_type=row.block_type,
        text=row.text,
        bbox=json.loads(row.bbox_json) if row.bbox_json else None,
        confidence=row.confidence,
        source=row.source,
        score=score,
    )


def _tokens(text: str) -> set[str]:
    return {
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
        if (len(token) > 1 or token.isdigit()) and token.lower() not in STOPWORDS
    }


def _route_bonus(routes: list[str], row: EvidenceChunkRow | None) -> float:
    if not row:
        return 0.0
    section = (row.section or "").lower()
    block_type = row.block_type.lower()
    text = row.text.lower()
    bonus = 0.0
    if "claims" in routes and ("claim" in section or "claim" in block_type):
        bonus += 4.0
    section_and_type = f"{section} {block_type}"
    if "drawings" in routes and any(
        term in section_and_type for term in ("drawing", "figure")
    ):
        bonus += 3.0
    specification_sections = {"abstract", "summary", "background", "description"}
    if "specification" in routes and section in specification_sections:
        bonus += 2.0
    if "chemistry" in routes and any(
        term in f"{section_and_type} {text}"
        for term in (
            "formula",
            "reaction",
            "rwgs",
            "equation",
            "reactant",
            "product",
            "syngas",
            "methanol",
            "fischer-tropsch",
        )
    ):
        bonus += 4.0
    return bonus


STOPWORDS = {
    "about", "after", "also", "and", "are", "does", "for", "from",
    "has", "how", "into", "say", "says", "the", "this", "what",
    "where", "with", "that", "they", "have", "will", "was", "its",
    "can", "not", "but", "all", "one", "each", "may", "such",
}
