from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.audit.service import AuditLogger
from app.core.config import get_settings
from app.db.models import (
    Document,
    DocumentPage,
    EvidenceChunkRow,
    IngestionJob,
    IngestionStageRun,
    LayoutBlockRow,
    OcrResultRow,
    OpenAIUsageEvent,
    PageArtifact,
    PatentSectionRow,
    ReadinessCheckRow,
    utc_now,
)
from app.db.session import new_session
from app.documents.store import DocumentStore
from app.indexing.embeddings import embed_texts, save_embeddings
from app.indexing.sqlite_fts import SqliteFtsIndexer
from app.ingestion.chunker import PatentChunker
from app.ingestion.docling_parser import DoclingParser
from app.ingestion.ocr_service import OcrService
from app.ingestion.pdf_analyzer import PdfAnalyzer
from app.ingestion.pipeline import IngestionPipeline, PipelineResult
from app.ingestion.vision_service import VisionFallbackService
from app.patents.parser import PatentParser
from app.verification.readiness import ReadinessVerifier

logger = logging.getLogger(__name__)


def run_ingestion_for_document(document_id: str) -> None:
    settings = get_settings()
    with new_session() as session:
        document = session.get(Document, document_id)
        if document is None:
            return
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.document_id == document_id)
            .order_by(IngestionJob.id.desc())
        )
        if job is None:
            return

        document.status = "processing"
        job.status = "running"
        job.started_at = utc_now()
        session.commit()

        store = DocumentStore(settings.storage_dir)
        artifact_dir = store.artifact_dir(document_id)
        indexer = SqliteFtsIndexer(artifact_dir / "evidence.sqlite")
        pipeline = IngestionPipeline(
            pdf_analyzer=PdfAnalyzer(),
            docling_parser=DoclingParser(),
            ocr_service=OcrService(language_hint=document.language_hint),
            vision_service=VisionFallbackService(settings),
            patent_parser=PatentParser(),
            indexer=indexer,
            readiness_verifier=ReadinessVerifier(settings.ocr_confidence_threshold),
            audit_logger=AuditLogger(session),
            stage_callback=_stage_callback(session, document, job),
        )

        try:
            result = pipeline.run(
                document_id=document_id,
                pdf_path=Path(document.storage_path),
                artifact_dir=artifact_dir,
                max_openai_pages=document.max_openai_pages,
            )
            _persist_pipeline_result(session, document, result, artifact_dir)
            document.status = (
                "completed" if result.readiness in {"ready", "needs_review"} else "failed"
            )
            document.readiness = result.readiness
            job.status = document.status
            job.finished_at = utc_now()
            session.commit()

            # ── Build semantic embedding index (after commit, non-blocking) ──
            _build_embedding_index(session, document_id, artifact_dir)

        except Exception as exc:
            document.status = "failed"
            document.readiness = "failed"
            document.last_error = str(exc)
            job.status = "failed"
            job.error_summary = str(exc)
            job.finished_at = utc_now()
            session.commit()


def _update_stage(
    session: Session,
    document: Document,
    job: IngestionJob,
    name: str,
    status: str,
    payload: dict[str, Any] | None,
) -> None:
    stage = session.scalar(
        select(IngestionStageRun).where(
            IngestionStageRun.job_id == job.id,
            IngestionStageRun.name == name,
        )
    )
    if stage is None:
        return
    now = utc_now()
    stage.status = status
    if status == "running":
        stage.started_at = stage.started_at or now
        job.current_stage = name
    if status in {"completed", "failed"}:
        stage.finished_at = now
    if payload:
        stage.pages_total = int(payload.get("pages_total", stage.pages_total) or stage.pages_total)
        stage.pages_done = int(payload.get("pages_done", stage.pages_done) or stage.pages_done)
        if "error" in payload:
            stage.error_json = json.dumps({"message": payload["error"]})
            document.last_error = str(payload["error"])
    session.commit()


def _persist_pipeline_result(
    session: Session, document: Document, result: PipelineResult, artifact_dir: Path
) -> None:
    document.page_count = result.page_count
    document.vision_pages_processed = result.vision_result.processed_pages
    document.indexed_chunks = result.indexed_chunks
    document.sections_detected = len(result.patent_result.sections)
    document.claims_detected = len(result.patent_result.claims)
    document.figures_detected = len(result.patent_result.figures)
    confidences = [
        ocr_page.confidence
        for ocr_page in result.ocr_result.pages
        if ocr_page.confidence is not None
    ]
    document.ocr_mean_confidence = sum(confidences) / len(confidences) if confidences else None
    document.last_error = None if result.readiness != "failed" else "Readiness verification failed."

    _replace_document_rows(session, DocumentPage, document.id)
    _replace_document_rows(session, PageArtifact, document.id)
    _replace_document_rows(session, OcrResultRow, document.id)
    _replace_document_rows(session, LayoutBlockRow, document.id)
    _replace_document_rows(session, PatentSectionRow, document.id)
    _replace_document_rows(session, EvidenceChunkRow, document.id)
    _replace_document_rows(session, OpenAIUsageEvent, document.id)
    _replace_document_rows(session, ReadinessCheckRow, document.id)

    for analyzed_page in result.analyzed_pages:
        session.add(
            DocumentPage(
                document_id=document.id,
                page_number=analyzed_page.page_number,
                classification=analyzed_page.classification,
                width=analyzed_page.width,
                height=analyzed_page.height,
                has_native_text=analyzed_page.has_native_text,
            )
        )

    session.add(
        PageArtifact(
            document_id=document.id,
            page_number=None,
            artifact_type="docling_json",
            path=str(result.docling_result.artifact_path),
        )
    )
    session.add(
        PageArtifact(
            document_id=document.id,
            page_number=None,
            artifact_type="searchable_pdf",
            path=str(result.ocr_result.searchable_pdf_path),
        )
    )

    for ocr_page in result.ocr_result.pages:
        session.add(
            OcrResultRow(
                document_id=document.id,
                page_number=ocr_page.page_number,
                engine=ocr_page.source,
                text=ocr_page.text,
                confidence=ocr_page.confidence,
                error=ocr_page.error,
            )
        )

    chunker = PatentChunker()
    block_dicts = [
        {
            "text": block.text,
            "page_number": block.page_number,
            "section": block.section,
            "block_type": block.block_type,
        }
        for block in result.blocks
    ]
    patent_chunks = chunker.chunk_document(block_dicts)

    for block in result.blocks:
        bbox_json = json.dumps(block.bbox) if block.bbox is not None else None
        session.add(
            LayoutBlockRow(
                document_id=document.id,
                page_number=block.page_number,
                block_type=block.block_type,
                text=block.text,
                bbox_json=bbox_json,
                confidence=block.confidence,
                source=block.source,
            )
        )

    # Insert patent-aware chunks as EvidenceChunkRows
    for chunk in patent_chunks:
        session.add(
            EvidenceChunkRow(
                document_id=document.id,
                page_number=chunk.page_number,
                section=chunk.section,
                block_type=chunk.block_type,
                text=chunk.contextual_text,  # contextual prefix for better retrieval
                bbox_json=None,
                confidence=None,
                source="chunker",
            )
        )

    for section in result.patent_result.sections:
        session.add(
            PatentSectionRow(
                document_id=document.id,
                section_type=str(section["type"]),
                heading=str(section["heading"]),
                page_number=int(section["page_number"]),
                text=str(section["text"]),
            )
        )

    for event in result.vision_result.usage_events:
        session.add(
            OpenAIUsageEvent(
                document_id=document.id,
                stage="vision_fallback",
                model=event.model,
                input_tokens=event.input_tokens,
                output_tokens=event.output_tokens,
                estimated_cost_usd=event.estimated_cost_usd,
                request_id=event.request_id,
            )
        )

    for check in result.readiness_result.checks:
        session.add(
            ReadinessCheckRow(
                document_id=document.id,
                name=str(check["name"]),
                passed=bool(check["passed"]),
                severity=str(check["severity"]),
                details=str(check["details"]),
            )
        )


def _replace_document_rows(session: Session, model: type[Any], document_id: str) -> None:
    for row in session.scalars(select(model).where(model.document_id == document_id)):
        session.delete(row)


def _stage_callback(
    session: Session,
    document: Document,
    job: IngestionJob,
):
    def callback(name: str, status: str, payload: dict[str, Any] | None = None) -> None:
        _update_stage(session, document, job, name, status, payload)

    return callback


def _build_embedding_index(session: Session, document_id: str, artifact_dir: Path) -> None:
    """Embed all EvidenceChunkRows for a document and persist to disk.

    This runs after the main pipeline commit so a failure here won't break
    document ingestion — it only means semantic search falls back to FTS5.
    """
    try:
        rows = list(
            session.scalars(
                select(EvidenceChunkRow).where(EvidenceChunkRow.document_id == document_id)
            )
        )
        if not rows:
            return

        texts = [row.text for row in rows]
        chunk_ids = [row.id for row in rows]

        logger.info(
            "Building embedding index for document %s (%d chunks)...",
            document_id, len(texts),
        )
        embeddings = embed_texts(texts)
        if embeddings is None:
            logger.warning(
                "Embedding model unavailable; semantic search disabled for %s.",
                document_id,
            )
            return

        save_embeddings(
            storage_dir=artifact_dir.parent,
            document_id=document_id,
            chunk_ids=chunk_ids,
            embeddings=embeddings,
        )
        logger.info(
            "Embedding index saved for document %s (%d chunks).",
            document_id, len(chunk_ids),
        )
    except Exception as exc:
        logger.warning(
            "Failed to build embedding index for %s: %s", document_id, exc
        )
