from __future__ import annotations

from app.ingestion.services import OcrResult, PageAnalysis, ReadinessResult, VisionResult


class ReadinessVerifier:
    def __init__(self, min_ocr_confidence: float = 0.85) -> None:
        self.min_ocr_confidence = min_ocr_confidence

    def verify(
        self,
        *,
        page_count: int,
        analyzed_pages: list[PageAnalysis],
        ocr_result: OcrResult,
        indexed_chunks: int,
        vision_result: VisionResult,
    ) -> ReadinessResult:
        checks = [
            {
                "name": "page_analysis",
                "passed": len(analyzed_pages) == page_count and page_count > 0,
                "severity": "error",
                "details": f"Analyzed {len(analyzed_pages)} of {page_count} pages.",
            },
            {
                "name": "ocr_page_count",
                "passed": len(ocr_result.pages) == page_count,
                "severity": "error",
                "details": f"OCR returned {len(ocr_result.pages)} of {page_count} pages.",
            },
            {
                "name": "ocr_text_coverage",
                "passed": all(page.text.strip() for page in ocr_result.pages),
                "severity": "review",
                "details": "Pages without extractable text require review or vision fallback.",
            },
            {
                "name": "ocr_confidence",
                "passed": all(
                    page.confidence is not None and page.confidence >= self.min_ocr_confidence
                    for page in ocr_result.pages
                    if page.text.strip()
                ),
                "severity": "review",
                "details": f"Minimum OCR confidence is {self.min_ocr_confidence}.",
            },
            {
                "name": "indexing",
                "passed": indexed_chunks > 0,
                "severity": "error",
                "details": f"Indexed {indexed_chunks} evidence chunks.",
            },
            {
                "name": "vision_budget",
                "passed": not vision_result.budget_exhausted,
                "severity": "review",
                "details": (
                    "Vision fallback budget was exhausted."
                    if vision_result.budget_exhausted
                    else ""
                ),
            },
        ]

        if any(not check["passed"] and check["severity"] == "error" for check in checks):
            readiness = "failed"
        elif any(not check["passed"] for check in checks):
            readiness = "needs_review"
        else:
            readiness = "ready"
        return ReadinessResult(readiness=readiness, checks=checks)
