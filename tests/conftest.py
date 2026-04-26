from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def minimal_pdf_bytes(text: str = "Patent Bot Test") -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        + f"5 0 obj << /Length {len(stream)} >> stream\n".encode()
        + stream
        + b"\nendstream endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n"
        b"trailer << /Root 1 0 R /Size 6 >>\nstartxref\n0\n%%EOF\n"
    )


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("PATENT_BOT_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("PATENT_BOT_DB_URL", f"sqlite:///{tmp_path / 'patent_bot.db'}")
    monkeypatch.setenv("PATENT_BOT_RUN_BACKGROUND_INGESTION", "false")
    monkeypatch.setenv("PATENT_BOT_OPENAI_ENABLED", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    from app.db.session import reset_engine_for_tests
    from app.main import create_app

    reset_engine_for_tests()
    with TestClient(create_app()) as test_client:
        yield test_client

    reset_engine_for_tests()
    for key in [
        "PATENT_BOT_STORAGE_DIR",
        "PATENT_BOT_DB_URL",
        "PATENT_BOT_RUN_BACKGROUND_INGESTION",
        "PATENT_BOT_OPENAI_ENABLED",
        "OPENAI_API_KEY",
    ]:
        os.environ.pop(key, None)
