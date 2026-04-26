from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fitz

from app.ingestion.services import CanonicalBlock, DoclingParseResult


class DoclingParser:
    def parse(self, pdf_path: Path, artifact_dir: Path) -> DoclingParseResult:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = artifact_dir / "docling.json"
        try:
            from docling.document_converter import (
                DocumentConverter,  # type: ignore[import-not-found]
            )

            converter = DocumentConverter()
            result = converter.convert(str(pdf_path))
            document = result.document
            exported = _export_docling_document(document)
            artifact_path.write_text(
                json.dumps(exported, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            blocks = _blocks_from_docling_export(exported)
            if blocks:
                return DoclingParseResult(artifact_path=artifact_path, blocks=blocks)
        except Exception as exc:
            fallback_path = artifact_dir / "docling_fallback_error.txt"
            fallback_path.write_text(str(exc), encoding="utf-8")

        fallback = _pymupdf_fallback(pdf_path)
        artifact_path.write_text(
            json.dumps(
                {
                    "source": "pymupdf_fallback",
                    "blocks": [block.__dict__ for block in fallback],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return DoclingParseResult(artifact_path=artifact_path, blocks=fallback)


def _export_docling_document(document: Any) -> dict[str, Any]:
    if hasattr(document, "export_to_dict"):
        exported = document.export_to_dict()
        if isinstance(exported, dict):
            return exported
    if hasattr(document, "model_dump"):
        exported = document.model_dump()
        if isinstance(exported, dict):
            return exported
    markdown = (
        document.export_to_markdown()
        if hasattr(document, "export_to_markdown")
        else str(document)
    )
    return {"markdown": markdown}


def _blocks_from_docling_export(exported: dict[str, Any]) -> list[CanonicalBlock]:
    blocks: list[CanonicalBlock] = []

    def visit(value: Any, page_number: int = 1) -> None:
        if isinstance(value, dict):
            text = value.get("text") or value.get("orig") or value.get("markdown")
            label = str(value.get("label") or value.get("type") or "text")
            page = _page_from_prov(value.get("prov")) or page_number
            bbox = _bbox_from_value(value)
            if isinstance(text, str) and text.strip():
                blocks.append(
                    CanonicalBlock(
                        page_number=page,
                        block_type=label.lower(),
                        text=text.strip(),
                        bbox=bbox,
                        confidence=0.9,
                        source="docling",
                    )
                )
            for nested in value.values():
                visit(nested, page)
        elif isinstance(value, list):
            for nested in value:
                visit(nested, page_number)

    visit(exported)
    return _dedupe_blocks(blocks)


def _page_from_prov(prov: Any) -> int | None:
    if isinstance(prov, list) and prov:
        return _page_from_prov(prov[0])
    if isinstance(prov, dict):
        page = prov.get("page_no") or prov.get("page_number")
        if isinstance(page, int):
            return page
    return None


def _bbox_from_value(value: dict[str, Any]) -> list[float] | None:
    bbox = value.get("bbox")
    if isinstance(bbox, dict):
        coords = [bbox.get(key) for key in ("l", "t", "r", "b")]
        typed_coords = [float(coord) for coord in coords if isinstance(coord, int | float)]
        if len(typed_coords) == 4:
            return typed_coords
    if (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(x, int | float) for x in bbox)
    ):
        return [float(x) for x in bbox]
    return None


def _dedupe_blocks(blocks: list[CanonicalBlock]) -> list[CanonicalBlock]:
    seen: set[tuple[int, str, str]] = set()
    deduped: list[CanonicalBlock] = []
    for block in blocks:
        key = (block.page_number, block.block_type, block.text)
        if key not in seen:
            deduped.append(block)
            seen.add(key)
    return deduped


def _pymupdf_fallback(pdf_path: Path) -> list[CanonicalBlock]:
    blocks: list[CanonicalBlock] = []
    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document, start=1):
            for text_block in page.get_text("blocks"):
                x0, y0, x1, y1, text, *_ = text_block
                if str(text).strip():
                    blocks.append(
                        CanonicalBlock(
                            page_number=page_index,
                            block_type="text",
                            text=str(text).strip(),
                            bbox=[
                                float(x0 / page.rect.width),
                                float(y0 / page.rect.height),
                                float(x1 / page.rect.width),
                                float(y1 / page.rect.height),
                            ],
                            confidence=0.75,
                            source="pymupdf_fallback",
                        )
                    )
    return blocks
