from __future__ import annotations

import csv
import io
import shutil
import subprocess
import sys
from pathlib import Path

import fitz

from app.ingestion.services import OcrPageResult, OcrResult


class OcrService:
    def __init__(self, language_hint: str = "eng", timeout_seconds: int = 600) -> None:
        self.language_hint = language_hint
        self.timeout_seconds = timeout_seconds

    def run(self, pdf_path: Path, artifact_dir: Path) -> OcrResult:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        searchable_path = artifact_dir / "searchable.pdf"
        executable = shutil.which("ocrmypdf")
        module_runner = [sys.executable, "-m", "ocrmypdf"]
        errors: list[str] = []

        if executable:
            command = [
                executable,
                "--skip-text",
                "--rotate-pages",
                "--deskew",
                "-l",
                self.language_hint,
                str(pdf_path),
                str(searchable_path),
            ]
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            if completed.returncode != 0:
                errors.append(completed.stderr.strip() or completed.stdout.strip())
                return self._tesseract_fallback(pdf_path, artifact_dir, errors)
        elif _ocrmypdf_module_available():
            command = [
                *module_runner,
                "--skip-text",
                "--rotate-pages",
                "--deskew",
                "-l",
                self.language_hint,
                str(pdf_path),
                str(searchable_path),
            ]
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            if completed.returncode != 0:
                errors.append(completed.stderr.strip() or completed.stdout.strip())
                return self._tesseract_fallback(pdf_path, artifact_dir, errors)
        else:
            errors.append(
                "ocrmypdf executable not found; using tesseract page OCR fallback."
            )
            return self._tesseract_fallback(pdf_path, artifact_dir, errors)

        source = "ocrmypdf"
        pages = _extract_text_pages(searchable_path, source=source)
        if not pages:
            pages = [
                OcrPageResult(
                    page_number=1,
                    text="",
                    confidence=0.0,
                    source="ocrmypdf",
                    error="No OCR text extracted.",
                )
        ]
        return OcrResult(searchable_pdf_path=searchable_path, pages=pages, errors=errors)

    def _tesseract_fallback(
        self,
        pdf_path: Path,
        artifact_dir: Path,
        errors: list[str],
    ) -> OcrResult:
        tesseract = shutil.which("tesseract")
        if not tesseract:
            errors.append("tesseract executable not found.")
            return OcrResult(searchable_pdf_path=pdf_path, pages=[], errors=errors)

        page_dir = artifact_dir / "tesseract_pages"
        page_dir.mkdir(parents=True, exist_ok=True)
        pages: list[OcrPageResult] = []

        with fitz.open(pdf_path) as document:
            for index, page in enumerate(document, start=1):
                image_path = page_dir / f"page_{index:04d}.png"
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image_path.write_bytes(pixmap.tobytes("png"))
                text, confidence = _run_tesseract_on_image(
                    image_path,
                    tesseract,
                    self.language_hint,
                )
                pages.append(
                    OcrPageResult(
                        page_number=index,
                        text=text,
                        confidence=confidence,
                        source="tesseract_fallback",
                        error=None if text else "No text extracted for page.",
                    )
                )

        searchable_path = artifact_dir / "searchable.pdf"
        searchable_path.write_bytes(pdf_path.read_bytes())
        return OcrResult(searchable_pdf_path=searchable_path, pages=pages, errors=errors)


def _extract_text_pages(pdf_path: Path, source: str) -> list[OcrPageResult]:
    pages: list[OcrPageResult] = []
    with fitz.open(pdf_path) as document:
        for index, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            confidence = 0.93 if text else 0.0
            if source == "pymupdf_native_text" and text:
                confidence = 0.65
            pages.append(
                OcrPageResult(
                    page_number=index,
                    text=text,
                    confidence=confidence,
                    source=source,
                    error=None if text else "No text extracted for page.",
                )
            )
    return pages


def _run_tesseract_on_image(
    image_path: Path,
    tesseract: str,
    language_hint: str,
) -> tuple[str, float]:
    command = [
        tesseract,
        str(image_path),
        "stdout",
        "--psm",
        "6",
        "-l",
        language_hint,
        "tsv",
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return "", 0.0

    reader = csv.DictReader(io.StringIO(completed.stdout), delimiter="\t")
    words: list[str] = []
    confidences: list[float] = []
    for row in reader:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        if row.get("level") == "5":
            words.append(text)
            try:
                conf = float(row.get("conf", "-1"))
            except ValueError:
                conf = -1.0
            if conf >= 0:
                confidences.append(conf / 100.0)

    if not words:
        return "", 0.0
    confidence = sum(confidences) / len(confidences) if confidences else 0.75
    return " ".join(words), confidence


def _ocrmypdf_module_available() -> bool:
    try:
        import ocrmypdf  # noqa: F401
    except Exception:
        return False
    return True
