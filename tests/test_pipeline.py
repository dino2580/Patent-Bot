from __future__ import annotations

from pathlib import Path

from app.ingestion.pipeline import IngestionPipeline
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
from app.ingestion.stages import STAGE_NAMES


class FakePdfAnalyzer:
    def validate(self, pdf_path: Path) -> PdfAnalysis:
        return PdfAnalysis(page_count=1, encrypted=False, needs_ocr=True)

    def analyze_pages(self, pdf_path: Path) -> list[PageAnalysis]:
        return [PageAnalysis(page_number=1, classification="scanned", width=612, height=792)]


class FakeDoclingParser:
    def parse(self, pdf_path: Path, artifact_dir: Path) -> DoclingParseResult:
        artifact = artifact_dir / "docling.json"
        artifact.write_text('{"ok": true}', encoding="utf-8")
        return DoclingParseResult(
            artifact_path=artifact,
            blocks=[
                CanonicalBlock(
                    page_number=1,
                    block_type="paragraph",
                    text="A widget 102 includes a sensor.",
                    bbox=[0.1, 0.1, 0.8, 0.2],
                    confidence=0.99,
                    source="docling",
                )
            ],
        )


class FakeOcrService:
    def run(self, pdf_path: Path, artifact_dir: Path) -> OcrResult:
        searchable = artifact_dir / "searchable.pdf"
        searchable.write_bytes(pdf_path.read_bytes())
        return OcrResult(
            searchable_pdf_path=searchable,
            pages=[
                OcrPageResult(
                    page_number=1,
                    text="A widget 102 includes a sensor.",
                    confidence=0.96,
                    source="ocrmypdf",
                )
            ],
        )


class FakeVisionService:
    def run(
        self,
        pdf_path: Path,
        pages: list[PageAnalysis],
        ocr_result: OcrResult,
        artifact_dir: Path,
        max_pages: int,
    ) -> VisionResult:
        return VisionResult(processed_pages=0, budget_exhausted=False, low_confidence_pages=[])


class FakePatentParser:
    def parse(self, text_by_page: dict[int, str]) -> PatentParseResult:
        return PatentParseResult(
            sections=[],
            claims=[],
            figures=[],
            reference_numerals=[{"number": "102", "text": "sensor", "page_number": 1}],
        )


class FakeIndexer:
    def index_document(self, document_id: str, blocks: list[CanonicalBlock]) -> int:
        return len(blocks)


class FakeVerifier:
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


def test_pipeline_runs_real_stage_contracts_without_dropping_state(tmp_path: Path) -> None:
    pdf_path = tmp_path / "original.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

    events: list[tuple[str, str]] = []
    pipeline = IngestionPipeline(
        pdf_analyzer=FakePdfAnalyzer(),
        docling_parser=FakeDoclingParser(),
        ocr_service=FakeOcrService(),
        vision_service=FakeVisionService(),
        patent_parser=FakePatentParser(),
        indexer=FakeIndexer(),
        readiness_verifier=FakeVerifier(),
        stage_callback=lambda name, status, _payload=None: events.append((name, status)),
    )

    result = pipeline.run(
        document_id="doc_test",
        pdf_path=pdf_path,
        artifact_dir=tmp_path / "artifacts",
        max_openai_pages=1,
    )

    assert result.readiness == "ready"
    assert result.indexed_chunks == 2
    assert [(name, "running") for name in STAGE_NAMES] == [
        event for event in events if event[1] == "running"
    ]
    assert events[-1] == ("verify_readiness", "completed")
