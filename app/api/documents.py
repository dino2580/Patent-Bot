from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import api_error
from app.db.models import (
    ChatMessage,
    ChatResponse,
    ChatResponseEvidence,
    ChatSession,
    Document,
    DocumentPage,
    EvidenceChunkRow,
    LayoutBlockRow,
    IngestionJob,
    IngestionStageRun,
    PageArtifact,
    PatentSectionRow,
    OcrResultRow,
    OpenAIUsageEvent,
    ReadinessCheckRow,
    StepLog,
)
from app.db.session import get_db_session
from app.documents.store import DocumentStore
from app.ingestion.stages import STAGE_NAMES
from app.ingestion.worker import run_ingestion_for_document

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    processing_profile: Annotated[str, Form()] = "low_cost",
    force_reprocess: Annotated[bool, Form()] = False,
    language_hint: Annotated[str, Form()] = "eng",
    max_openai_pages: Annotated[int, Form()] = 10,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    content = await file.read()
    if not _looks_like_pdf(file, content):
        raise api_error(400, "invalid_pdf", "Upload must be a PDF file.")
    if len(content) > settings.max_upload_bytes:
        raise api_error(413, "file_too_large", "Uploaded PDF exceeds the configured size limit.")
    if max_openai_pages < 0:
        raise api_error(422, "invalid_budget", "max_openai_pages must be zero or greater.")

    existing = session.scalar(
        select(Document).where(Document.sha256 == DocumentStore.sha256(content))
    )
    if existing is not None and not force_reprocess:
        return JSONResponse(
            status_code=200,
            content={
                **_upload_response(existing, settings),
                "readiness": existing.readiness,
                "duplicate": True,
            },
        )

    store = DocumentStore(settings.storage_dir)
    document_id = store.new_document_id()
    stored = store.save_original(document_id, file.filename or "document.pdf", content)

    document = Document(
        id=document_id,
        original_filename=file.filename or "document.pdf",
        sha256=stored.sha256,
        storage_path=str(stored.path),
        status="queued",
        readiness="not_ready",
        processing_profile=processing_profile,
        language_hint=language_hint,
        max_openai_pages=max_openai_pages,
    )
    session.add(document)

    job = IngestionJob(
        document_id=document_id,
        status="queued",
        current_stage=None,
        processing_profile=processing_profile,
    )
    session.add(job)
    session.flush()

    for index, stage_name in enumerate(STAGE_NAMES):
        session.add(
            IngestionStageRun(
                job_id=job.id,
                document_id=document_id,
                name=stage_name,
                sort_order=index,
                status="queued",
            )
        )
    session.commit()

    if settings.run_background_ingestion:
        background_tasks.add_task(run_ingestion_for_document, document_id)

    return _upload_response(document, settings)


def _upload_response(document: Document, settings: Settings) -> dict[str, object]:
    return {
        "document_id": document.id,
        "status": document.status,
        "ingestion_status_url": f"/documents/{document.id}/status",
        "model_policy": {
            "vision_model": settings.openai_vision_model,
            "local_first": True,
            "selective_vision_only": True,
        },
    }


@router.get("")
def list_documents(
    session: Session = Depends(get_db_session),
) -> dict[str, object]:
    documents = list(session.scalars(select(Document).order_by(Document.created_at.desc())))
    return {
        "documents": [
            {
                "document_id": doc.id,
                "filename": doc.original_filename,
                "status": doc.status,
                "workflow_status": doc.readiness if doc.status == "completed" else doc.status,
                "readiness": doc.readiness,
                "created_at": doc.created_at.isoformat(),
                "page_count": doc.page_count,
                "message": f"Status: {doc.status}, Readiness: {doc.readiness}",
            }
            for doc in documents
        ]
    }


@router.get("/{document_id}/status")
def document_status(
    document_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    document = session.get(Document, document_id)
    if document is None:
        raise api_error(404, "document_not_found", "Document was not found.")

    stages = list(
        session.scalars(
            select(IngestionStageRun)
            .where(IngestionStageRun.document_id == document_id)
            .order_by(IngestionStageRun.sort_order)
        )
    )
    usage_events = list(
        session.scalars(select(OpenAIUsageEvent).where(OpenAIUsageEvent.document_id == document_id))
    )
    readiness_checks = list(
        session.scalars(
            select(ReadinessCheckRow).where(ReadinessCheckRow.document_id == document_id)
        )
    )
    ocr_rows = list(
        session.scalars(select(OcrResultRow).where(OcrResultRow.document_id == document_id))
    )
    low_confidence = [
        row.page_number
        for row in ocr_rows
        if row.confidence is not None and row.confidence < settings.ocr_confidence_threshold
    ]
    workflow_status = document.readiness if document.status == "completed" else document.status

    return {
        "document_id": document.id,
        "filename": document.original_filename,
        "status": document.status,
        "overall_status": document.status,
        "workflow_status": workflow_status,
        "readiness": document.readiness,
        "message": f"Status: {document.status}, Readiness: {document.readiness}",
        "stages": [
            {
                "name": stage.name,
                "status": stage.status,
                "started_at": stage.started_at.isoformat() if stage.started_at else None,
                "finished_at": stage.finished_at.isoformat() if stage.finished_at else None,
                "pages_total": stage.pages_total,
                "pages_done": stage.pages_done,
                "error": stage.error_json,
            }
            for stage in stages
        ],
        "pages": {
            "total": document.page_count,
            "ocr_completed": len([row for row in ocr_rows if row.text]),
            "vision_reviewed": document.vision_pages_processed,
            "low_confidence": len(low_confidence),
        },
        "ocr": {
            "mean_confidence": document.ocr_mean_confidence,
            "low_confidence_pages": low_confidence,
        },
        "parsing": {
            "sections_detected": document.sections_detected,
            "claims_detected": document.claims_detected,
            "figures_detected": document.figures_detected,
        },
        "indexing": {"chunks_indexed": document.indexed_chunks},
        "verification": {
            "readiness": document.readiness,
            "last_error": document.last_error,
        },
        "readiness_checks": [
            {
                "name": check.name,
                "passed": check.passed,
                "severity": check.severity,
                "details": check.details,
            }
            for check in readiness_checks
        ],
        "cost": {
            "openai_model": usage_events[-1].model if usage_events else None,
            "estimated_usd": round(sum(event.estimated_cost_usd for event in usage_events), 6),
            "vision_pages_used": document.vision_pages_processed,
            "input_tokens": sum(event.input_tokens for event in usage_events),
            "output_tokens": sum(event.output_tokens for event in usage_events),
        },
        "last_error": document.last_error,
    }


@router.get("/{document_id}/logs")
def document_logs(
    document_id: str,
    session: Session = Depends(get_db_session),
) -> dict[str, object]:
    document = session.get(Document, document_id)
    if document is None:
        raise api_error(404, "document_not_found", "Document was not found.")
    logs = list(
        session.scalars(
            select(StepLog)
            .where(StepLog.document_id == document_id)
            .order_by(StepLog.id.asc())
        )
    )
    return {
        "document_id": document_id,
        "logs": [
            {
                "log_id": log.id,
                "component": log.component,
                "step_name": log.step_name,
                "status": log.status,
                "session_id": log.session_id,
                "correlation_id": log.correlation_id,
                "input_json": log.input_json,
                "output_json": log.output_json,
                "error_json": log.error_json,
                "created_at": log.created_at.isoformat(),
                "finished_at": log.finished_at.isoformat() if log.finished_at else None,
            }
            for log in logs
        ],
    }


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> None:
    document = session.get(Document, document_id)
    if document is None:
        raise api_error(404, "document_not_found", "Document was not found.")

    session_ids = list(
        session.scalars(select(ChatSession.id).where(ChatSession.document_id == document_id))
    )
    response_ids = []
    if session_ids:
        response_ids = list(
            session.scalars(
                select(ChatResponse.id).where(ChatResponse.session_id.in_(session_ids))
            )
        )

    session.execute(delete(StepLog).where(StepLog.document_id == document_id))
    session.execute(delete(ReadinessCheckRow).where(ReadinessCheckRow.document_id == document_id))
    session.execute(delete(OpenAIUsageEvent).where(OpenAIUsageEvent.document_id == document_id))
    session.execute(delete(OcrResultRow).where(OcrResultRow.document_id == document_id))
    session.execute(delete(PageArtifact).where(PageArtifact.document_id == document_id))
    session.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
    session.execute(delete(LayoutBlockRow).where(LayoutBlockRow.document_id == document_id))
    session.execute(delete(PatentSectionRow).where(PatentSectionRow.document_id == document_id))
    session.execute(delete(EvidenceChunkRow).where(EvidenceChunkRow.document_id == document_id))
    session.execute(delete(IngestionStageRun).where(IngestionStageRun.document_id == document_id))
    session.execute(delete(IngestionJob).where(IngestionJob.document_id == document_id))

    if response_ids:
        session.execute(
            delete(ChatResponseEvidence).where(ChatResponseEvidence.response_id.in_(response_ids))
        )
        session.execute(delete(ChatResponse).where(ChatResponse.id.in_(response_ids)))
    if session_ids:
        session.execute(delete(ChatMessage).where(ChatMessage.session_id.in_(session_ids)))
        session.execute(delete(ChatSession).where(ChatSession.id.in_(session_ids)))

    session.execute(delete(Document).where(Document.id == document_id))
    session.flush()

    store = DocumentStore(settings.storage_dir)
    store.delete_document(document_id)
    session.commit()


def _looks_like_pdf(file: UploadFile, content: bytes) -> bool:
    filename_ok = (file.filename or "").lower().endswith(".pdf")
    content_type_ok = file.content_type in {None, "", "application/pdf", "application/x-pdf"}
    magic_ok = content.lstrip().startswith(b"%PDF")
    return filename_ok and content_type_ok and magic_ok
