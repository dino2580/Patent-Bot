from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class PdfAnalysis:
    page_count: int
    encrypted: bool
    needs_ocr: bool


@dataclass(frozen=True)
class PageAnalysis:
    page_number: int
    classification: str
    width: float
    height: float
    has_native_text: bool = False


@dataclass(frozen=True)
class CanonicalBlock:
    page_number: int
    block_type: str
    text: str
    bbox: list[float] | None
    confidence: float | None
    source: str
    section: str | None = None


@dataclass(frozen=True)
class DoclingParseResult:
    artifact_path: Path
    blocks: list[CanonicalBlock]


@dataclass(frozen=True)
class OcrPageResult:
    page_number: int
    text: str
    confidence: float | None
    source: str
    error: str | None = None


@dataclass(frozen=True)
class OcrResult:
    searchable_pdf_path: Path
    pages: list[OcrPageResult]
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VisionUsageEvent:
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    request_id: str | None = None


@dataclass(frozen=True)
class VisionPageResult:
    page_number: int
    text: str
    confidence: float
    artifact_path: Path | None = None


@dataclass(frozen=True)
class VisionResult:
    processed_pages: int
    budget_exhausted: bool
    low_confidence_pages: list[int]
    pages: list[VisionPageResult] = field(default_factory=list)
    usage_events: list[VisionUsageEvent] = field(default_factory=list)


@dataclass(frozen=True)
class PatentParseResult:
    sections: list[dict[str, Any]]
    claims: list[dict[str, Any]]
    figures: list[dict[str, Any]]
    reference_numerals: list[dict[str, Any]]


@dataclass(frozen=True)
class ReadinessResult:
    readiness: str
    checks: list[dict[str, Any]]


class PdfAnalyzerProtocol(Protocol):
    def validate(self, pdf_path: Path) -> PdfAnalysis: ...

    def analyze_pages(self, pdf_path: Path) -> list[PageAnalysis]: ...


class DoclingParserProtocol(Protocol):
    def parse(self, pdf_path: Path, artifact_dir: Path) -> DoclingParseResult: ...


class OcrServiceProtocol(Protocol):
    def run(self, pdf_path: Path, artifact_dir: Path) -> OcrResult: ...


class VisionServiceProtocol(Protocol):
    def run(
        self,
        pdf_path: Path,
        pages: list[PageAnalysis],
        ocr_result: OcrResult,
        artifact_dir: Path,
        max_pages: int,
    ) -> VisionResult: ...


class PatentParserProtocol(Protocol):
    def parse(self, text_by_page: dict[int, str]) -> PatentParseResult: ...


class IndexerProtocol(Protocol):
    def index_document(self, document_id: str, blocks: list[CanonicalBlock]) -> int: ...


class ReadinessVerifierProtocol(Protocol):
    def verify(
        self,
        *,
        page_count: int,
        analyzed_pages: list[PageAnalysis],
        ocr_result: OcrResult,
        indexed_chunks: int,
        vision_result: VisionResult,
    ) -> ReadinessResult: ...
