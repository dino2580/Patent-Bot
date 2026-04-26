from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.chat.retrieval import EvidenceCandidate, HybridEvidenceRetriever
from app.chat.service import ChatService
from app.chat.synthesis import ChatSynthesisResult, PatentAnswerSynthesizer
from app.core.config import Settings
from app.db.models import ChatMessage, ChatResponse, ChatSession, Document, EvidenceChunkRow
from app.db.session import new_session


@pytest.fixture(autouse=True)
def fake_openai_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _answer(
        self: PatentAnswerSynthesizer,
        *,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        conversation_history: list[dict] | None = None,
    ) -> ChatSynthesisResult:
        if not evidence:
            return ChatSynthesisResult(
                answer=(
                    "I cannot answer: I could not find support for this question "
                    "in the indexed patent evidence."
                ),
                confidence="none",
                insufficient_evidence=True,
                model=None,
                follow_up_suggestions=[],
            )
        answer = f"Grounded answer for: {question}."
        return ChatSynthesisResult(
            answer=answer,
            confidence="high",
            insufficient_evidence=False,
            model="gpt-5-nano",
            follow_up_suggestions=["Review the claims", "Check the drawings"],
        )

    monkeypatch.setattr(PatentAnswerSynthesizer, "answer", _answer)


def _seed_ready_document(session: Session) -> str:
    document_id = "doc_chat_ready"
    session.add(
        Document(
            id=document_id,
            original_filename="widget.pdf",
            sha256="sha-chat",
            storage_path="/tmp/widget.pdf",
            status="completed",
            readiness="ready",
            page_count=3,
            indexed_chunks=3,
        )
    )
    session.add_all(
        [
            EvidenceChunkRow(
                document_id=document_id,
                page_number=1,
                section="abstract",
                block_type="paragraph",
                text="The patent describes a widget with a sensor 102.",
                bbox_json=json.dumps([0.1, 0.1, 0.8, 0.2]),
                confidence=0.93,
                source="docling",
            ),
            EvidenceChunkRow(
                document_id=document_id,
                page_number=2,
                section="claims",
                block_type="claim",
                text="1. A widget comprising a housing and a sensor.",
                bbox_json=json.dumps([0.1, 0.2, 0.9, 0.4]),
                confidence=0.91,
                source="ocrmypdf",
            ),
            EvidenceChunkRow(
                document_id=document_id,
                page_number=3,
                section="drawings",
                block_type="figure",
                text="FIG. 1 illustrates widget 100 and sensor 102.",
                bbox_json=json.dumps([0.0, 0.0, 1.0, 1.0]),
                confidence=0.88,
                source="gpt-5-nano_vision",
            ),
        ]
    )
    session.commit()
    return document_id


def test_chat_session_and_message_return_grounded_answer(client: TestClient) -> None:
    with new_session() as session:
        document_id = _seed_ready_document(session)

    session_response = client.post("/chat/sessions", json={"document_id": document_id})
    assert session_response.status_code == 201
    chat_session_id = session_response.json()["session_id"]

    message_response = client.post(
        f"/chat/sessions/{chat_session_id}/messages",
        json={"message": "What does claim 1 say about the sensor?", "max_evidence": 5},
    )

    assert message_response.status_code == 200
    body = message_response.json()
    assert body["session_id"] == chat_session_id
    assert body["insufficient_evidence"] is False
    assert "sensor" in body["answer"].lower()
    assert body["evidence"]
    assert body["evidence"][0]["page_number"] == 2
    assert body["evidence"][0]["section"] == "claims"
    assert "claims" in body["routes"]

    fetched = client.get(f"/chat/responses/{body['response_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["answer"] == body["answer"]

    history = client.get(f"/chat/sessions/{chat_session_id}/messages")
    assert history.status_code == 200
    payload = history.json()
    assert payload["session_id"] == chat_session_id
    assert payload["latest_response"]["response_id"] == body["response_id"]
    assert payload["latest_response"]["evidence"]
    assert isinstance(payload["latest_response"]["follow_up_suggestions"], list)

    doc_session = client.get(f"/chat/documents/{document_id}/session")
    assert doc_session.status_code == 200
    assert doc_session.json()["latest_response"]["response_id"] == body["response_id"]

    logs = client.get(f"/chat/sessions/{chat_session_id}/logs")
    assert logs.status_code == 200
    assert logs.json()["logs"]


def test_chat_refuses_unready_document(client: TestClient) -> None:
    with new_session() as session:
        document_id = "doc_not_ready"
        session.add(
            Document(
                id=document_id,
                original_filename="draft.pdf",
                sha256="sha-draft",
                storage_path="/tmp/draft.pdf",
                status="processing",
                readiness="not_ready",
            )
        )
        session.commit()

    response = client.post("/chat/sessions", json={"document_id": document_id})

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "document_not_ready"


def test_chat_returns_insufficient_evidence_when_retrieval_finds_nothing(
    client: TestClient,
) -> None:
    with new_session() as session:
        document_id = _seed_ready_document(session)

    session_response = client.post("/chat/sessions", json={"document_id": document_id})
    chat_session_id = session_response.json()["session_id"]
    response = client.post(
        f"/chat/sessions/{chat_session_id}/messages",
        json={"message": "What is the battery chemistry?", "max_evidence": 3},
    )

    assert response.status_code == 200
    assert response.json()["insufficient_evidence"] is True
    assert response.json()["evidence"] == []
    assert "cannot answer" in response.json()["answer"].lower()


def test_chat_stream_persists_latest_response_for_history(client: TestClient) -> None:
    with new_session() as session:
        document_id = _seed_ready_document(session)

    session_response = client.post("/chat/sessions", json={"document_id": document_id})
    chat_session_id = session_response.json()["session_id"]

    stream_response = client.post(
        f"/chat/sessions/{chat_session_id}/stream",
        json={"message": "What does claim 1 say about the sensor?", "max_evidence": 5},
    )

    assert stream_response.status_code == 200
    assert stream_response.text

    history = client.get(f"/chat/sessions/{chat_session_id}/messages")
    assert history.status_code == 200
    assert history.json()["latest_response"]["response_id"]
    assert history.json()["latest_response"]["follow_up_suggestions"] is not None


def test_chat_stream_reports_openai_failure_as_sse_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_openai_timeout(*args, **kwargs):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "openai_synthesis_failed",
                "message": "OpenAI synthesis timed out or failed.",
            },
        )

    monkeypatch.setattr(PatentAnswerSynthesizer, "answer", _raise_openai_timeout)

    with new_session() as session:
        document_id = _seed_ready_document(session)

    session_response = client.post("/chat/sessions", json={"document_id": document_id})
    chat_session_id = session_response.json()["session_id"]
    stream_response = client.post(
        f"/chat/sessions/{chat_session_id}/stream",
        json={"message": "What does claim 1 say about the sensor?", "max_evidence": 5},
    )

    assert stream_response.status_code == 200
    assert "OpenAI synthesis timed out or failed." in stream_response.text


def test_chat_session_history_handles_missing_follow_up_json(client: TestClient) -> None:
    with new_session() as session:
        _seed_ready_document(session)
        session_id = "chat_legacy_rows"
        session.add(
            ChatSession(
                id=session_id,
                document_id="doc_chat_ready",
                title="Legacy session",
                status="active",
            )
        )
        session.add(
            ChatMessage(
                id="msg_legacy_user",
                session_id=session_id,
                role="user",
                content="What does claim 1 say?",
            )
        )
        session.add(
            ChatMessage(
                id="msg_legacy_assistant",
                session_id=session_id,
                role="assistant",
                content="Claim 1 says the widget has a sensor.",
            )
        )
        session.add(
            ChatResponse(
                id="resp_legacy",
                session_id=session_id,
                user_message_id="msg_legacy_user",
                assistant_message_id="msg_legacy_assistant",
                answer="Claim 1 says the widget has a sensor.",
                confidence="medium",
                insufficient_evidence=False,
                routes_json='["claims"]',
                query_cache_key="legacy-cache-key",
                model=None,
                follow_up_suggestions_json=None,
            )
        )
        session.commit()

    response = client.get(f"/chat/sessions/{session_id}/messages")

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == session_id
    assert body["latest_response"]["response_id"] == "resp_legacy"
    assert body["latest_response"]["follow_up_suggestions"] == []


def test_chat_retries_retrieval_until_confident(monkeypatch: pytest.MonkeyPatch) -> None:
    document_id = f"doc_retry_{uuid.uuid4().hex}"
    chat_session_id = f"chat_retry_{uuid.uuid4().hex}"
    with new_session() as session:
        session.add(
            Document(
                id=document_id,
                original_filename="retry.pdf",
                sha256="sha-retry",
                storage_path="/tmp/retry.pdf",
                status="completed",
                readiness="ready",
            )
        )
        session.add(
            ChatSession(
                id=chat_session_id,
                document_id=document_id,
                title="Retry test",
                status="active",
            )
        )
        session.add_all(
            [
                EvidenceChunkRow(
                    document_id=document_id,
                    page_number=1,
                    section="abstract",
                    block_type="paragraph",
                    text="A weak initial match.",
                    bbox_json=json.dumps([0.0, 0.0, 1.0, 1.0]),
                    confidence=0.5,
                    source="docling",
                ),
                EvidenceChunkRow(
                    document_id=document_id,
                    page_number=2,
                    section="claims",
                    block_type="claim",
                    text="1. A stronger claim match.",
                    bbox_json=json.dumps([0.0, 0.0, 1.0, 1.0]),
                    confidence=0.95,
                    source="ocrmypdf",
                ),
            ]
        )
        session.commit()

    evidence_calls: list[int] = []

    def fake_retrieve(
        self: HybridEvidenceRetriever,
        session: Session,
        *,
        document_id: str,
        question: str,
        max_evidence: int,
        storage_dir=None,
        stage1_k=None,
    ) -> list[EvidenceCandidate]:
        evidence_calls.append(stage1_k or 0)
        with new_session() as db_session:
            rows = list(
                db_session.scalars(
                    select(EvidenceChunkRow)
                    .where(EvidenceChunkRow.document_id == document_id)
                    .order_by(EvidenceChunkRow.page_number.asc())
                )
            )
        if len(evidence_calls) == 1:
            return [
                EvidenceCandidate(
                    chunk_id=rows[0].id,
                    document_id=document_id,
                    page_number=rows[0].page_number,
                    section=rows[0].section,
                    block_type=rows[0].block_type,
                    text=rows[0].text,
                    bbox=json.loads(rows[0].bbox_json) if rows[0].bbox_json else None,
                    confidence=rows[0].confidence,
                    source=rows[0].source,
                    score=1.0,
                )
            ]
        return [
            EvidenceCandidate(
                chunk_id=rows[1].id,
                document_id=document_id,
                page_number=rows[1].page_number,
                section=rows[1].section,
                block_type=rows[1].block_type,
                text=rows[1].text,
                bbox=json.loads(rows[1].bbox_json) if rows[1].bbox_json else None,
                confidence=rows[1].confidence,
                source=rows[1].source,
                score=8.0,
            )
        ]

    monkeypatch.setattr(HybridEvidenceRetriever, "retrieve", fake_retrieve)

    def fake_answer(
        self: PatentAnswerSynthesizer,
        *,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        conversation_history: list[dict] | None = None,
    ) -> ChatSynthesisResult:
        if len(evidence_calls) == 1:
            return ChatSynthesisResult(
                answer="Not confident yet.",
                confidence="low",
                insufficient_evidence=True,
                model="gpt-5-nano",
                follow_up_suggestions=[],
            )
        return ChatSynthesisResult(
            answer="Confident answer after retry.",
            confidence="high",
            insufficient_evidence=False,
            model="gpt-5-nano",
            follow_up_suggestions=["See claim 1"],
        )

    monkeypatch.setattr(PatentAnswerSynthesizer, "answer", fake_answer)

    with new_session() as session:
        service = ChatService(
            Settings(
                storage_dir=Path("/tmp"),
                db_url="sqlite://",
                max_upload_bytes=1,
                run_background_ingestion=False,
                openai_enabled=True,
                openai_api_key="dummy",
                openai_vision_model="gpt-5-nano",
                openai_chat_model="gpt-5-nano",
                openai_timeout_seconds=1.0,
                ocr_confidence_threshold=0.85,
            )
        )
        result = service.answer_message(
            session,
            session_id=chat_session_id,
            message="What does claim 1 say about the sensor?",
            max_evidence=3,
        )

    assert len(evidence_calls) >= 2
    assert result.confidence == "high"
    assert result.evidence[0]["section"] == "claims"


def test_chat_requires_openai_when_disabled() -> None:
    document_id = f"doc_openai_off_{uuid.uuid4().hex}"
    chat_session_id = f"chat_openai_off_{uuid.uuid4().hex}"
    with new_session() as session:
        session.add(
            Document(
                id=document_id,
                original_filename="no-openai.pdf",
                sha256="sha-no-openai",
                storage_path="/tmp/no-openai.pdf",
                status="completed",
                readiness="ready",
            )
        )
        session.add(
            ChatSession(
                id=chat_session_id,
                document_id=document_id,
                title="OpenAI off",
                status="active",
            )
        )
        session.commit()

        service = ChatService(
            Settings(
                storage_dir=Path("/tmp"),
                db_url="sqlite://",
                max_upload_bytes=1,
                run_background_ingestion=False,
                openai_enabled=False,
                openai_api_key=None,
                openai_vision_model="gpt-5-nano",
                openai_chat_model="gpt-5-nano",
                openai_timeout_seconds=1.0,
                ocr_confidence_threshold=0.85,
            )
        )

        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            service.answer_message(
                session,
                session_id=chat_session_id,
                message="What does claim 1 say?",
                max_evidence=3,
            )

        assert exc_info.value.status_code == 503
        assert exc_info.value.detail["code"] == "openai_unavailable"


def test_openai_timeout_uses_configured_value(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, float | None] = {"timeout": None}
    expected = ChatSynthesisResult(
        answer="ok",
        confidence="high",
        insufficient_evidence=False,
        model="gpt-5-nano",
        follow_up_suggestions=[],
    )

    class DummyFuture:
        def result(self, timeout=None):
            captured["timeout"] = timeout
            return expected

    class DummyExecutor:
        def __init__(self, max_workers: int) -> None:
            self.max_workers = max_workers

        def submit(self, fn, **kwargs):
            return DummyFuture()

        def shutdown(self, wait: bool = False, cancel_futures: bool = False) -> None:
            return None

    monkeypatch.setattr("app.chat.synthesis.ThreadPoolExecutor", DummyExecutor)

    synthesizer = PatentAnswerSynthesizer(
        Settings(
            storage_dir=Path("/tmp"),
            db_url="sqlite://",
            max_upload_bytes=1,
            run_background_ingestion=False,
            openai_enabled=True,
            openai_api_key="dummy",
            openai_vision_model="gpt-5-nano",
            openai_chat_model="gpt-5-nano",
            openai_timeout_seconds=60.0,
            ocr_confidence_threshold=0.85,
        )
    )

    result = synthesizer._openai_answer_with_timeout(
        question="What is claimed?",
        evidence=[],
        routes=[],
        conversation_history=[],
    )

    assert result == expected
    assert captured["timeout"] == 60.0


def test_init_db_migrates_legacy_chat_response_column(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "legacy.db"
    monkeypatch.setenv("PATENT_BOT_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("PATENT_BOT_DB_URL", f"sqlite:///{db_path}")

    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE chat_responses (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_message_id TEXT NOT NULL,
                assistant_message_id TEXT NOT NULL,
                answer TEXT NOT NULL,
                confidence TEXT NOT NULL,
                insufficient_evidence INTEGER NOT NULL DEFAULT 0,
                routes_json TEXT NOT NULL,
                query_cache_key TEXT NOT NULL,
                model TEXT,
                prompt_version TEXT NOT NULL DEFAULT 'patent-chat-v1',
                created_at TEXT NOT NULL
            )
            """
        )
        connection.commit()

    from app.db.session import init_db, reset_engine_for_tests

    reset_engine_for_tests()
    init_db()

    with sqlite3.connect(db_path) as connection:
        columns = [row[1] for row in connection.execute("PRAGMA table_info(chat_responses)")]

    assert "follow_up_suggestions_json" in columns
