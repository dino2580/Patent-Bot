from __future__ import annotations

from pathlib import Path

from app.indexing.sqlite_fts import SqliteFtsIndexer
from app.ingestion.services import (
    CanonicalBlock,
    OcrPageResult,
    OcrResult,
    PageAnalysis,
    VisionResult,
)
from app.usage.ledger import estimate_openai_cost_usd
from app.verification.readiness import ReadinessVerifier


def test_sqlite_fts_indexes_evidence_with_page_and_bbox(tmp_path: Path) -> None:
    indexer = SqliteFtsIndexer(tmp_path / "evidence.sqlite")
    count = indexer.index_document(
        "doc_1",
        [
            CanonicalBlock(
                page_number=1,
                block_type="claim",
                text="1. A widget comprising a sensor 102.",
                bbox=[0.1, 0.2, 0.8, 0.3],
                confidence=0.94,
                source="ocrmypdf",
                section="claims",
            )
        ],
    )

    results = indexer.search("sensor 102")

    assert count == 1
    assert results[0]["document_id"] == "doc_1"
    assert results[0]["page_number"] == 1
    assert results[0]["bbox"] == [0.1, 0.2, 0.8, 0.3]


def test_readiness_marks_budget_limited_low_confidence_pages_as_needs_review(
    tmp_path: Path,
) -> None:
    verifier = ReadinessVerifier(min_ocr_confidence=0.85)
    result = verifier.verify(
        page_count=2,
        analyzed_pages=[
            PageAnalysis(page_number=1, classification="scanned", width=612, height=792),
            PageAnalysis(page_number=2, classification="scanned", width=612, height=792),
        ],
        ocr_result=OcrResult(
            searchable_pdf_path=tmp_path / "searchable.pdf",
            pages=[
                OcrPageResult(page_number=1, text="good text", confidence=0.9, source="ocrmypdf"),
                OcrPageResult(page_number=2, text="", confidence=0.2, source="ocrmypdf"),
            ],
        ),
        indexed_chunks=1,
        vision_result=VisionResult(
            processed_pages=0,
            budget_exhausted=True,
            low_confidence_pages=[2],
        ),
    )

    assert result.readiness == "needs_review"
    assert any(check["name"] == "vision_budget" and not check["passed"] for check in result.checks)


def test_openai_cost_estimate_uses_gpt_5_nano_prices() -> None:
    assert (
        estimate_openai_cost_usd(
            "gpt-5-nano",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
        )
        == 0.45
    )
