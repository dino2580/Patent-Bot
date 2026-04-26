from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.audit.service import AuditLogger
from app.ingestion.alignment import merge_ocr_without_dropping_text
from app.ingestion.services import (
    CanonicalBlock,
    DoclingParseResult,
    DoclingParserProtocol,
    IndexerProtocol,
    OcrResult,
    OcrServiceProtocol,
    PageAnalysis,
    PatentParseResult,
    PatentParserProtocol,
    PdfAnalysis,
    PdfAnalyzerProtocol,
    ReadinessResult,
    ReadinessVerifierProtocol,
    VisionResult,
    VisionServiceProtocol,
)
from app.ingestion.stages import STAGE_NAMES

StageCallback = Callable[[str, str, dict[str, Any] | None], None]


@dataclass(frozen=True)
class PipelineResult:
    readiness: str
    page_count: int
    analyzed_pages: list[PageAnalysis]
    docling_result: DoclingParseResult
    ocr_result: OcrResult
    vision_result: VisionResult
    patent_result: PatentParseResult
    readiness_result: ReadinessResult
    indexed_chunks: int
    blocks: list[CanonicalBlock]


class IngestionPipeline:
    def __init__(
        self,
        *,
        pdf_analyzer: PdfAnalyzerProtocol,
        docling_parser: DoclingParserProtocol,
        ocr_service: OcrServiceProtocol,
        vision_service: VisionServiceProtocol,
        patent_parser: PatentParserProtocol,
        indexer: IndexerProtocol,
        readiness_verifier: ReadinessVerifierProtocol,
        audit_logger: AuditLogger | None = None,
        stage_callback: StageCallback | None = None,
    ) -> None:
        self.pdf_analyzer = pdf_analyzer
        self.docling_parser = docling_parser
        self.ocr_service = ocr_service
        self.vision_service = vision_service
        self.patent_parser = patent_parser
        self.indexer = indexer
        self.readiness_verifier = readiness_verifier
        self.audit_logger = audit_logger
        self.stage_callback = stage_callback or _noop_stage_callback
        self._document_id: str | None = None

    def run(
        self,
        *,
        document_id: str,
        pdf_path: Path,
        artifact_dir: Path,
        max_openai_pages: int,
    ) -> PipelineResult:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        self._document_id = document_id

        pdf_analysis = self._stage("validate_pdf", lambda: self.pdf_analyzer.validate(pdf_path))
        if pdf_analysis.encrypted:
            raise ValueError("Encrypted PDFs are not supported.")

        analyzed_pages = self._stage(
            "analyze_pages",
            lambda: self.pdf_analyzer.analyze_pages(pdf_path),
        )
        docling_dir = _stage_dir(artifact_dir, "docling")
        ocr_dir = _stage_dir(artifact_dir, "ocr")
        vision_dir = _stage_dir(artifact_dir, "vision")

        docling_result = self._stage(
            "docling_parse",
            lambda: self.docling_parser.parse(pdf_path, docling_dir),
        )
        ocr_result = self._stage("ocr", lambda: self.ocr_service.run(pdf_path, ocr_dir))
        vision_result = self._stage(
            "vision_fallback",
            lambda: self.vision_service.run(
                pdf_path,
                analyzed_pages,
                ocr_result,
                vision_dir,
                max_openai_pages,
            ),
        )

        blocks = merge_ocr_without_dropping_text(docling_result.blocks, ocr_result.pages)
        blocks.extend(_vision_blocks(vision_result))
        text_by_page = _text_by_page(blocks)
        patent_result = self._stage(
            "patent_parse",
            lambda: self.patent_parser.parse(text_by_page),
        )
        indexed_chunks = self._stage(
            "index",
            lambda: self.indexer.index_document(document_id, blocks),
        )
        readiness_result = self._stage(
            "verify_readiness",
            lambda: self.readiness_verifier.verify(
                page_count=pdf_analysis.page_count,
                analyzed_pages=analyzed_pages,
                ocr_result=ocr_result,
                indexed_chunks=indexed_chunks,
                vision_result=vision_result,
            ),
        )

        return PipelineResult(
            readiness=readiness_result.readiness,
            page_count=pdf_analysis.page_count,
            analyzed_pages=analyzed_pages,
            docling_result=docling_result,
            ocr_result=ocr_result,
            vision_result=vision_result,
            patent_result=patent_result,
            readiness_result=readiness_result,
            indexed_chunks=indexed_chunks,
            blocks=blocks,
        )

    def _stage(self, name: str, action: Callable[[], Any]) -> Any:
        if name not in STAGE_NAMES:
            raise ValueError(f"Unknown ingestion stage: {name}")
        self.stage_callback(name, "running", None)
        try:
            result = action()
        except Exception as exc:
            self.stage_callback(name, "failed", {"error": str(exc)})
            if self.audit_logger is not None:
                self.audit_logger.record_step(
                    component="ingestion",
                    step_name=name,
                    status="failed",
                    document_id=self._document_id,
                    input_data={"stage": name},
                    output_data=None,
                    error_data={"error": str(exc)},
                )
            raise
        self.stage_callback(name, "completed", _stage_payload(result))
        if self.audit_logger is not None:
            self.audit_logger.record_step(
                component="ingestion",
                step_name=name,
                status="completed",
                document_id=self._document_id,
                input_data={"stage": name},
                output_data=result,
            )
        return result


def _vision_blocks(vision_result: VisionResult) -> list[CanonicalBlock]:
    return [
        CanonicalBlock(
            page_number=page.page_number,
            block_type="vision_text",
            text=page.text,
            bbox=[0.0, 0.0, 1.0, 1.0],
            confidence=page.confidence,
            source="gpt-5-nano_vision",
        )
        for page in vision_result.pages
        if page.text.strip()
    ]


def _stage_dir(artifact_dir: Path, name: str) -> Path:
    path = artifact_dir / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _text_by_page(blocks: list[CanonicalBlock]) -> dict[int, str]:
    pages: dict[int, list[str]] = {}
    for block in blocks:
        pages.setdefault(block.page_number, []).append(block.text)
    return {page: "\n".join(texts) for page, texts in pages.items()}


def _stage_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, PdfAnalysis):
        return {"pages_total": result.page_count, "pages_done": result.page_count}
    if isinstance(result, list):
        return {"pages_total": len(result), "pages_done": len(result)}
    if isinstance(result, OcrResult):
        return {
            "pages_total": len(result.pages),
            "pages_done": len([page for page in result.pages if page.text]),
        }
    if isinstance(result, VisionResult):
        return {
            "pages_total": len(result.low_confidence_pages),
            "pages_done": result.processed_pages,
        }
    if isinstance(result, int):
        return {"chunks": result}
    return {}


def _noop_stage_callback(
    _name: str,
    _status: str,
    _payload: dict[str, Any] | None = None,
) -> None:
    return None
