from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import select

from app.audit.service import AuditLogger, get_audit_log_path
from app.db.models import Document, EvidenceChunkRow, StepLog
from app.db.session import get_engine, new_session, reset_engine_for_tests
from app.ingestion.services import (
    CanonicalBlock,
    DoclingParseResult,
    OcrPageResult,
    OcrResult,
    PageAnalysis,
    PatentParseResult,
    PdfAnalysis,
    ReadinessResult,
    VisionResult,
)
from tests.conftest import minimal_pdf_bytes


class _PdfAnalyzer:
    def validate(self, pdf_path: Path) -> PdfAnalysis:
        return PdfAnalysis(page_count=1, encrypted=False, needs_ocr=True)

    def analyze_pages(self, pdf_path: Path) -> list[PageAnalysis]:
        return [PageAnalysis(page_number=1, classification="scanned", width=612, height=792)]


class _DoclingParser:
    def parse(self, pdf_path: Path, artifact_dir: Path) -> DoclingParseResult:
        artifact = artifact_dir / "docling.json"
        artifact.write_text("{}", encoding="utf-8")
        return DoclingParseResult(
            artifact_path=artifact,
            blocks=[
                CanonicalBlock(
                    page_number=1,
                    block_type="paragraph",
                    text="A widget includes a sensor.",
                    bbox=[0.1, 0.1, 0.8, 0.2],
                    confidence=0.9,
                    source="docling",
                )
            ],
        )


class _OcrService:
    def run(self, pdf_path: Path, artifact_dir: Path) -> OcrResult:
        searchable = artifact_dir / "searchable.pdf"
        searchable.write_bytes(pdf_path.read_bytes())
        return OcrResult(
            searchable_pdf_path=searchable,
            pages=[
                OcrPageResult(
                    page_number=1,
                    text="A widget includes a sensor.",
                    confidence=0.95,
                    source="ocrmypdf",
                )
            ],
        )


class _VisionService:
    def run(
        self,
        pdf_path: Path,
        pages: list[PageAnalysis],
        ocr_result: OcrResult,
        artifact_dir: Path,
        max_pages: int,
    ) -> VisionResult:
        return VisionResult(processed_pages=0, budget_exhausted=False, low_confidence_pages=[])


class _PatentParser:
    def parse(self, text_by_page: dict[int, str]) -> PatentParseResult:
        return PatentParseResult(
            sections=[],
            claims=[],
            figures=[],
            reference_numerals=[],
        )


class _Indexer:
    def index_document(self, document_id: str, blocks: list[CanonicalBlock]) -> int:
        return len(blocks)


class _Verifier:
    def verify(
        self,
        *,
        page_count: int,
        analyzed_pages: list[PageAnalysis],
        ocr_result: OcrResult,
        indexed_chunks: int,
        vision_result: VisionResult,
    ) -> ReadinessResult:
        return ReadinessResult(readiness="ready", checks=[{"name": "ok", "passed": True}])


def test_ingestion_pipeline_writes_step_logs(tmp_path: Path) -> None:
    from app.ingestion.pipeline import IngestionPipeline

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(minimal_pdf_bytes())

    with new_session() as session:
        pipeline = IngestionPipeline(
            pdf_analyzer=_PdfAnalyzer(),
            docling_parser=_DoclingParser(),
            ocr_service=_OcrService(),
            vision_service=_VisionService(),
            patent_parser=_PatentParser(),
            indexer=_Indexer(),
            readiness_verifier=_Verifier(),
            audit_logger=AuditLogger(session),
        )

        result = pipeline.run(
            document_id="doc_audit",
            pdf_path=pdf_path,
            artifact_dir=tmp_path / "artifacts",
            max_openai_pages=0,
        )

        assert result.readiness == "ready"
        rows = list(
            session.scalars(
                select(StepLog)
                .where(StepLog.document_id == "doc_audit")
                .order_by(StepLog.id)
            )
        )

    assert [row.component for row in rows] == ["ingestion"] * 8
    assert rows[0].step_name == "validate_pdf"
    assert rows[0].input_json is not None
    assert rows[0].output_json is not None
    assert rows[-1].step_name == "verify_readiness"


def test_chat_flow_writes_step_logs(client) -> None:
    with new_session() as session:
        document_id = "doc_chat_logs"
        session.add(
            Document(
                id=document_id,
                original_filename="widget.pdf",
                sha256="sha-audit",
                storage_path="/tmp/widget.pdf",
                status="completed",
                readiness="ready",
                page_count=1,
                indexed_chunks=1,
            )
        )
        session.add(
            EvidenceChunkRow(
                document_id=document_id,
                page_number=1,
                section="claims",
                block_type="claim",
                text="1. A widget comprising a sensor.",
                bbox_json=None,
                confidence=0.92,
                source="ocrmypdf",
            )
        )
        session.commit()

    session_response = client.post("/chat/sessions", json={"document_id": document_id})
    chat_session_id = session_response.json()["session_id"]
    message_response = client.post(
        f"/chat/sessions/{chat_session_id}/messages",
        json={"message": "What does claim 1 say?", "max_evidence": 3},
    )

    assert message_response.status_code == 200

    with new_session() as session:
        logs = list(
            session.scalars(
                select(StepLog)
                .where(StepLog.component == "chat")
                .where(StepLog.session_id == chat_session_id)
                .order_by(StepLog.id)
            )
        )

    assert len(logs) >= 2
    assert logs[0].step_name == "retrieve_round_1"
    assert logs[1].step_name == "synthesize_round_1"
    assert logs[0].input_json is not None
    assert logs[0].output_json is not None
    assert logs[-1].step_name.startswith("synthesize_round_")


def test_audit_logger_appends_jsonl_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATENT_BOT_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("PATENT_BOT_DB_URL", f"sqlite:///{tmp_path / 'patent_bot.db'}")
    reset_engine_for_tests()

    with new_session() as session:
        row = AuditLogger(session).record_step(
            component="ingestion",
            step_name="validate_pdf",
            status="completed",
            document_id="doc_file_log",
            input_data={"path": "/tmp/input.pdf", "pages": 1},
            output_data={"page_count": 1, "encrypted": False},
        )
        session.commit()

    log_path = get_audit_log_path()
    assert log_path == tmp_path / "storage" / "logs" / "step_logs.jsonl"
    assert log_path.exists()

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["id"] == row.id
    assert record["component"] == "ingestion"
    assert record["step_name"] == "validate_pdf"
    assert record["input"] == {"pages": 1, "path": "/tmp/input.pdf"}
    assert record["output"] == {"encrypted": False, "page_count": 1}


def test_sqlite_engine_uses_wal_and_busy_timeout(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATENT_BOT_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("PATENT_BOT_DB_URL", f"sqlite:///{tmp_path / 'patent_bot.db'}")
    reset_engine_for_tests()

    engine = get_engine()
    with engine.connect() as connection:
        journal_mode = connection.exec_driver_sql("PRAGMA journal_mode").scalar_one()
        busy_timeout = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()

    assert journal_mode.lower() == "wal"
    assert busy_timeout >= 30000
