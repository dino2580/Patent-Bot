from __future__ import annotations

from pathlib import Path

import fitz

from app.core.errors import DependencyUnavailable
from app.ingestion.services import PageAnalysis, PdfAnalysis


class PdfAnalyzer:
    def validate(self, pdf_path: Path) -> PdfAnalysis:
        try:
            with fitz.open(pdf_path) as document:
                if document.is_encrypted:
                    return PdfAnalysis(page_count=0, encrypted=True, needs_ocr=True)
                page_count = document.page_count
                native_text_pages = sum(1 for page in document if page.get_text("text").strip())
                needs_ocr = native_text_pages < page_count
                return PdfAnalysis(page_count=page_count, encrypted=False, needs_ocr=needs_ocr)
        except Exception as exc:  # PyMuPDF exposes many concrete exception classes.
            raise DependencyUnavailable(f"PDF validation failed: {exc}") from exc

    def analyze_pages(self, pdf_path: Path) -> list[PageAnalysis]:
        try:
            with fitz.open(pdf_path) as document:
                pages: list[PageAnalysis] = []
                for index, page in enumerate(document, start=1):
                    text = page.get_text("text").strip()
                    classification = "text_native" if text else "scanned"
                    pages.append(
                        PageAnalysis(
                            page_number=index,
                            classification=classification,
                            width=float(page.rect.width),
                            height=float(page.rect.height),
                            has_native_text=bool(text),
                        )
                    )
                return pages
        except Exception as exc:
            raise DependencyUnavailable(f"PDF page analysis failed: {exc}") from exc
