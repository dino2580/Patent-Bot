from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import fitz
from openai import OpenAI

from app.core.config import Settings
from app.ingestion.services import (
    OcrResult,
    PageAnalysis,
    VisionPageResult,
    VisionResult,
    VisionUsageEvent,
)
from app.usage.ledger import estimate_openai_cost_usd


class VisionFallbackService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        pdf_path: Path,
        pages: list[PageAnalysis],
        ocr_result: OcrResult,
        artifact_dir: Path,
        max_pages: int,
    ) -> VisionResult:
        low_confidence_pages = _select_low_confidence_pages(
            ocr_result,
            self.settings.ocr_confidence_threshold,
        )
        if not self.settings.openai_enabled:
            return VisionResult(
                processed_pages=0,
                budget_exhausted=bool(low_confidence_pages),
                low_confidence_pages=low_confidence_pages,
            )
        if not self.settings.openai_api_key:
            return VisionResult(
                processed_pages=0,
                budget_exhausted=bool(low_confidence_pages),
                low_confidence_pages=low_confidence_pages,
            )

        selected_pages = low_confidence_pages[:max_pages]
        budget_exhausted = len(low_confidence_pages) > len(selected_pages)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        client = OpenAI(
            api_key=self.settings.openai_api_key,
            timeout=self.settings.openai_timeout_seconds,
        )
        page_results: list[VisionPageResult] = []
        usage_events: list[VisionUsageEvent] = []

        for page_number in selected_pages:
            image_b64 = _render_page_png_base64(pdf_path, page_number)
            response = client.responses.create(
                model=self.settings.openai_vision_model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    "Extract all visible patent text from this page. "
                                    "Return JSON with keys text and confidence. "
                                    "Do not infer missing text."
                                ),
                            },
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{image_b64}",
                                "detail": "low",
                            },
                        ],
                    }
                ],
            )
            output_text = getattr(response, "output_text", "") or ""
            parsed = _parse_vision_json(output_text)
            artifact_path = artifact_dir / f"vision_page_{page_number}.json"
            artifact_path.write_text(
                json.dumps({"raw": output_text, "parsed": parsed}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            page_results.append(
                VisionPageResult(
                    page_number=page_number,
                    text=str(parsed.get("text", "")),
                    confidence=float(parsed.get("confidence", 0.5)),
                    artifact_path=artifact_path,
                )
            )

            usage = getattr(response, "usage", None)
            input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
            usage_events.append(
                VisionUsageEvent(
                    model=self.settings.openai_vision_model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=estimate_openai_cost_usd(
                        self.settings.openai_vision_model,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    ),
                    request_id=getattr(response, "id", None),
                )
            )

        return VisionResult(
            processed_pages=len(page_results),
            budget_exhausted=budget_exhausted,
            low_confidence_pages=low_confidence_pages,
            pages=page_results,
            usage_events=usage_events,
        )


def _select_low_confidence_pages(ocr_result: OcrResult, threshold: float) -> list[int]:
    return [
        page.page_number
        for page in ocr_result.pages
        if not page.text.strip() or page.confidence is None or page.confidence < threshold
    ]


def _render_page_png_base64(pdf_path: Path, page_number: int) -> str:
    with fitz.open(pdf_path) as document:
        page = document[page_number - 1]
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        return base64.b64encode(pixmap.tobytes("png")).decode("ascii")


def _parse_vision_json(output_text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(output_text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"text": output_text, "confidence": 0.5}
