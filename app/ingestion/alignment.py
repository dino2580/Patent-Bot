from __future__ import annotations

from app.ingestion.services import CanonicalBlock, OcrPageResult
from src.pdf_ocr.core.aligner import HybridAligner


def parse_page_range(page_range: str, total_pages: int) -> list[int]:
    pages: set[int] = set()
    for raw_part in page_range.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
            for page in range(start, end + 1):
                if 1 <= page <= total_pages:
                    pages.add(page)
        else:
            page = int(part)
            if 1 <= page <= total_pages:
                pages.add(page)
    return sorted(pages)


def merge_ocr_without_dropping_text(
    existing_blocks: list[CanonicalBlock],
    ocr_pages: list[OcrPageResult],
) -> list[CanonicalBlock]:
    merged = list(existing_blocks)
    aligner = HybridAligner()
    blocks_by_page: dict[int, list[CanonicalBlock]] = {}
    for block in existing_blocks:
        if block.bbox:
            blocks_by_page.setdefault(block.page_number, []).append(block)

    for page in ocr_pages:
        text = page.text.strip()
        if not text:
            continue
        page_blocks = blocks_by_page.get(page.page_number, [])
        if page_blocks:
            structured = [(block.bbox or [0.0, 0.0, 1.0, 1.0], block.text) for block in page_blocks]
            aligned = aligner.align_text(structured, text)
            for bbox, aligned_text in aligned:
                if aligned_text:
                    merged.append(
                        CanonicalBlock(
                            page_number=page.page_number,
                            block_type="ocr_aligned_text",
                            text=aligned_text,
                            bbox=bbox,
                            confidence=page.confidence,
                            source=page.source,
                        )
                    )
            continue
        merged.append(
            CanonicalBlock(
                page_number=page.page_number,
                block_type="page_text",
                text=text,
                bbox=[0.0, 0.0, 1.0, 1.0],
                confidence=page.confidence,
                source=page.source,
            )
        )
    return merged
