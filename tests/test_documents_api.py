from __future__ import annotations

import os
from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from tests.conftest import minimal_pdf_bytes


def _image_only_pdf_bytes(text: str) -> bytes:
    source = fitz.open()
    source_page = source.new_page(width=612, height=792)
    source_page.insert_text((72, 120), text, fontsize=28)
    pixmap = source_page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)

    scanned = fitz.open()
    page = scanned.new_page(width=612, height=792)
    page.insert_image(page.rect, pixmap=pixmap)
    output = scanned.tobytes()

    scanned.close()
    source.close()
    return output


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_post_documents_persists_pdf_and_status(client: TestClient) -> None:
    response = client.post(
        "/documents",
        files={"file": ("sample.pdf", minimal_pdf_bytes(), "application/pdf")},
        data={"processing_profile": "low_cost", "max_openai_pages": "2"},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["ingestion_status_url"] == f"/documents/{body['document_id']}/status"
    assert body["model_policy"] == {
        "vision_model": "gpt-5-nano",
        "local_first": True,
        "selective_vision_only": True,
    }

    status = client.get(body["ingestion_status_url"]).json()
    assert status["document_id"] == body["document_id"]
    assert status["overall_status"] == "queued"
    assert status["workflow_status"] == "queued"
    assert status["readiness"] == "not_ready"
    logs = client.get(f"/documents/{body['document_id']}/logs")
    assert logs.status_code == 200
    assert isinstance(logs.json()["logs"], list)
    assert [stage["name"] for stage in status["stages"]] == [
        "validate_pdf",
        "analyze_pages",
        "docling_parse",
        "ocr",
        "vision_fallback",
        "patent_parse",
        "index",
        "verify_readiness",
    ]


def test_duplicate_upload_returns_existing_document_id_without_force(
    client: TestClient,
) -> None:
    first = client.post(
        "/documents",
        files={"file": ("sample.pdf", minimal_pdf_bytes("same"), "application/pdf")},
    )
    assert first.status_code == 202

    second = client.post(
        "/documents",
        files={"file": ("sample.pdf", minimal_pdf_bytes("same"), "application/pdf")},
    )

    assert second.status_code == 200
    assert second.json()["document_id"] == first.json()["document_id"]
    assert second.json()["ingestion_status_url"] == first.json()["ingestion_status_url"]
    assert second.json()["status"] == first.json()["status"]
    assert second.json()["readiness"] == "not_ready"
    assert second.json()["duplicate"] is True


def test_force_reprocess_duplicate_creates_new_document(client: TestClient) -> None:
    first = client.post(
        "/documents",
        files={"file": ("sample.pdf", minimal_pdf_bytes("same"), "application/pdf")},
    )
    second = client.post(
        "/documents",
        files={"file": ("sample.pdf", minimal_pdf_bytes("same"), "application/pdf")},
        data={"force_reprocess": "true"},
    )

    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["document_id"] != second.json()["document_id"]


def test_upload_rejects_non_pdf(client: TestClient) -> None:
    response = client.post(
        "/documents",
        files={"file": ("not.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_pdf"


def test_unknown_document_status_returns_404(client: TestClient) -> None:
    response = client.get("/documents/doc_missing/status")

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "document_not_found"


def test_delete_document_removes_database_rows_and_storage(client: TestClient) -> None:
    upload = client.post(
        "/documents",
        files={"file": ("sample.pdf", minimal_pdf_bytes("delete me"), "application/pdf")},
    )
    assert upload.status_code == 202
    document_id = upload.json()["document_id"]
    storage_dir = Path(os.environ["PATENT_BOT_STORAGE_DIR"])
    document_dir = storage_dir / "documents" / document_id
    assert document_dir.exists()

    response = client.delete(f"/documents/{document_id}")

    assert response.status_code == 204
    assert response.text == ""
    assert client.get(f"/documents/{document_id}/status").status_code == 404
    assert client.get("/documents").json()["documents"] == []
    assert not document_dir.exists()


def test_background_ingestion_runs_real_local_pipeline(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("PATENT_BOT_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("PATENT_BOT_DB_URL", f"sqlite:///{tmp_path / 'patent_bot.db'}")
    monkeypatch.setenv("PATENT_BOT_RUN_BACKGROUND_INGESTION", "true")
    monkeypatch.setenv("PATENT_BOT_OPENAI_ENABLED", "false")

    from app.db.session import reset_engine_for_tests
    from app.main import create_app

    reset_engine_for_tests()
    with TestClient(create_app()) as real_client:
        pdf_bytes = _image_only_pdf_bytes(
            "ABSTRACT Widget 102. CLAIMS 1. A widget comprising a sensor."
        )

        response = real_client.post(
            "/documents",
            files={
                "file": (
                    "sample.pdf",
                    pdf_bytes,
                    "application/pdf",
                )
            },
            data={"max_openai_pages": "0"},
        )

        assert response.status_code == 202
        status = real_client.get(response.json()["ingestion_status_url"]).json()

    reset_engine_for_tests()

    assert status["overall_status"] == "completed"
    assert status["readiness"] in {"ready", "needs_review"}
    assert status["indexing"]["chunks_indexed"] > 0
    assert all(stage["status"] == "completed" for stage in status["stages"])


def test_document_status_uses_configured_ocr_threshold(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("PATENT_BOT_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("PATENT_BOT_DB_URL", f"sqlite:///{tmp_path / 'patent_bot.db'}")
    monkeypatch.setenv("PATENT_BOT_RUN_BACKGROUND_INGESTION", "false")
    monkeypatch.setenv("PATENT_BOT_OPENAI_ENABLED", "false")
    monkeypatch.setenv("PATENT_BOT_OCR_CONFIDENCE_THRESHOLD", "0.9")

    from app.db.models import Document, OcrResultRow
    from app.db.session import new_session, reset_engine_for_tests
    from app.main import create_app

    reset_engine_for_tests()
    with new_session() as session:
        session.add(
            Document(
                id="doc_threshold",
                original_filename="threshold.pdf",
                sha256="sha-threshold",
                storage_path="/tmp/threshold.pdf",
                status="completed",
                readiness="ready",
                page_count=1,
            )
        )
        session.add(
            OcrResultRow(
                document_id="doc_threshold",
                page_number=1,
                engine="ocrmypdf",
                text="sensor",
                confidence=0.88,
                error=None,
            )
        )
        session.commit()

    with TestClient(create_app()) as local_client:
        response = local_client.get("/documents/doc_threshold/status")

    reset_engine_for_tests()

    assert response.status_code == 200
    assert response.json()["ocr"]["low_confidence_pages"] == [1]
    assert response.json()["readiness_checks"] == []
