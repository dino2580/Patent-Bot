from __future__ import annotations

from pathlib import Path

from app.chat.retrieval import HybridEvidenceRetriever
from app.chat.service import ChatService
from app.core.config import Settings


def test_chat_service_uses_semantic_retrieval_and_reranker(
    monkeypatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    def fake_retrieve(self, session, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        return []

    monkeypatch.setattr(HybridEvidenceRetriever, "retrieve", fake_retrieve)

    service = ChatService(
        Settings(
            storage_dir=tmp_path,
            db_url=f"sqlite:///{tmp_path / 'db.sqlite'}",
            max_upload_bytes=1,
            run_background_ingestion=False,
            openai_enabled=False,
            openai_api_key=None,
            openai_vision_model="gpt-5.4-mini",
            openai_chat_model="gpt-5.4-mini",
            openai_timeout_seconds=60,
            ocr_confidence_threshold=0.85,
            chat_min_evidence_score=2,
        )
    )

    service._retrieve_evidence(
        session=object(),  # type: ignore[arg-type]
        document_id="doc",
        question="What does claim 1 say?",
        max_evidence=5,
        stage1_k=50,
    )

    assert captured["use_semantic"] is True
    assert captured["use_reranker"] is True
