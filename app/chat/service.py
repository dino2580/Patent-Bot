from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.audit.service import AuditLogger
from app.chat.retrieval import EvidenceCandidate, HybridEvidenceRetriever, route_question
from app.chat.presentation import build_chat_presentation
from app.chat.synthesis import PatentAnswerSynthesizer
from app.core.config import Settings
from app.core.errors import api_error
from app.db.models import (
    ChatMessage,
    ChatResponse,
    ChatResponseEvidence,
    ChatSession,
    Document,
    OpenAIUsageEvent,
)
from app.documents.store import DocumentStore
from app.vendor.paperqa.agent_flow import PAPERQA_FAKE_AGENT_TOOL_SEQUENCE
from app.vendor.raganything.cache_keys import generate_multimodal_cache_key


@dataclass(frozen=True)
class ChatAnswer:
    response_id: str
    session_id: str
    answer: str
    confidence: str
    insufficient_evidence: bool
    evidence: list[dict[str, Any]]
    routes: list[str]
    model: str | None
    query_cache_key: str
    pipeline_steps: list[str]
    presentation: dict[str, Any] = field(default_factory=dict)
    follow_up_suggestions: list[str] = field(default_factory=list)
    estimated_cost_usd: float = 0.0


@dataclass(frozen=True)
class ChatTurnResult:
    evidence: list[EvidenceCandidate]
    routes: list[str]
    synthesis: Any
    attempts: int


@dataclass(frozen=True)
class CachedChatTurn:
    evidence: list[EvidenceCandidate]
    routes: list[str]
    synthesis: Any
    attempts: int


_CHAT_ANSWER_CACHE: dict[str, CachedChatTurn] = {}
_CHAT_ANSWER_CACHE_LOCK = threading.Lock()


class ChatService:
    MEMORY_MESSAGES = 4  # two prior user/assistant exchanges

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.retriever = HybridEvidenceRetriever()
        self.synthesizer = PatentAnswerSynthesizer(settings)

    def create_session(
        self,
        session: Session,
        *,
        document_id: str,
        title: str | None = None,
    ) -> ChatSession:
        document = session.get(Document, document_id)
        if document is None:
            raise api_error(404, "document_not_found", "Document was not found.")
        if document.status != "completed" or document.readiness not in {"ready", "needs_review"}:
            raise api_error(
                409,
                "document_not_ready",
                "Document must finish ingestion before chat can start.",
                {"document_status": document.status, "readiness": document.readiness},
            )
        chat_session = ChatSession(
            id=f"chat_{uuid.uuid4().hex}",
            document_id=document_id,
            title=title,
            status="active",
        )
        session.add(chat_session)
        session.commit()
        return chat_session

    def answer_message(
        self,
        session: Session,
        *,
        session_id: str,
        message: str,
        max_evidence: int,
    ) -> ChatAnswer:
        chat_session = session.get(ChatSession, session_id)
        if chat_session is None:
            raise api_error(404, "chat_session_not_found", "Chat session was not found.")
        if not message.strip():
            raise api_error(422, "empty_message", "Message cannot be empty.")
        max_evidence = max(1, min(max_evidence, 20))
        turn = self._answer_with_retries(
            session,
            chat_session=chat_session,
            session_id=session_id,
            message=message,
            max_evidence=max_evidence,
        )

        return self._store_turn(
            session=session,
            chat_session=chat_session,
            session_id=session_id,
            message=message,
            evidence=turn.evidence,
            routes=turn.routes,
            synthesis=turn.synthesis,
        )

    def stream_answer(
        self,
        session: Session,
        *,
        session_id: str,
        message: str,
        max_evidence: int,
    ) -> Iterator[str]:
        """Stream the synthesis answer as partial text chunks."""
        chat_session = session.get(ChatSession, session_id)
        if chat_session is None:
            yield f"[Error: session {session_id} not found]"
            return
        turn = self._answer_with_retries(
            session,
            chat_session=chat_session,
            session_id=session_id,
            message=message,
            max_evidence=max_evidence,
        )
        yield from _chunk_text(turn.synthesis.answer)
        self._store_turn(
            session=session,
            chat_session=chat_session,
            session_id=session_id,
            message=message,
            evidence=turn.evidence,
            routes=turn.routes,
            synthesis=turn.synthesis,
        )

    def _retrieve_evidence(
        self,
        session: Session,
        *,
        document_id: str,
        question: str,
        max_evidence: int,
        stage1_k: int | None = None,
    ) -> list[EvidenceCandidate]:
        store = DocumentStore(self.settings.storage_dir)
        storage_dir = store.artifact_dir(document_id)
        evidence = self.retriever.retrieve(
            session,
            document_id=document_id,
            question=question,
            max_evidence=max_evidence,
            storage_dir=storage_dir,
            stage1_k=stage1_k,
            use_semantic=True,
            use_reranker=True,
        )
        return evidence[:max_evidence]

    def _answer_with_retries(
        self,
        session: Session,
        *,
        chat_session: ChatSession,
        session_id: str,
        message: str,
        max_evidence: int,
    ) -> ChatTurnResult:
        if not self.settings.openai_enabled or not self.settings.openai_api_key:
            raise api_error(
                503,
                "openai_unavailable",
                "OpenAI is required for chat answers.",
                {
                    "openai_enabled": self.settings.openai_enabled,
                    "api_key_present": bool(self.settings.openai_api_key),
                },
            )

        conversation_history = self._load_conversation_history(session, session_id=session_id)
        routes = route_question(message)
        audit = AuditLogger(session)
        attempts = tuple(_search_attempts(max_evidence, chemistry_mode="chemistry" in routes))
        last_turn: ChatTurnResult | None = None

        for attempt_index, (evidence_limit, stage1_k) in enumerate(attempts, start=1):
            evidence = self._retrieve_evidence(
                session,
                document_id=chat_session.document_id,
                question=message,
                max_evidence=evidence_limit,
                stage1_k=stage1_k,
            )
            audit.record_step(
                component="chat",
                step_name=f"retrieve_round_{attempt_index}",
                status="completed",
                document_id=chat_session.document_id,
                session_id=session_id,
                input_data={
                    "message": message,
                    "max_evidence": evidence_limit,
                    "stage1_k": stage1_k,
                    "routes": routes,
                    "attempt": attempt_index,
                },
                output_data=[candidate.to_public_dict() for candidate in evidence],
            )
            cached_turn = self._lookup_cached_turn(
                document_id=chat_session.document_id,
                question=message,
                evidence=evidence,
                max_evidence=evidence_limit,
            )
            if cached_turn is not None:
                last_turn = ChatTurnResult(
                    evidence=cached_turn.evidence,
                    routes=cached_turn.routes,
                    synthesis=cached_turn.synthesis,
                    attempts=attempt_index,
                )
                if _is_confident(cached_turn.synthesis.confidence) and not cached_turn.synthesis.insufficient_evidence:
                    break
                continue
            synthesis = self.synthesizer.answer(
                question=message,
                evidence=evidence,
                routes=routes,
                conversation_history=conversation_history,
            )
            audit.record_step(
                component="chat",
                step_name=f"synthesize_round_{attempt_index}",
                status="completed",
                document_id=chat_session.document_id,
                session_id=session_id,
                input_data={
                    "message": message,
                    "routes": routes,
                    "evidence_count": len(evidence),
                    "history_count": len(conversation_history),
                    "attempt": attempt_index,
                },
                output_data={
                    "answer": synthesis.answer,
                    "confidence": synthesis.confidence,
                    "insufficient_evidence": synthesis.insufficient_evidence,
                    "follow_up_suggestions": synthesis.follow_up_suggestions,
                },
            )
            last_turn = ChatTurnResult(
                evidence=evidence,
                routes=routes,
                synthesis=synthesis,
                attempts=attempt_index,
            )
            if _is_confident(synthesis.confidence) and not synthesis.insufficient_evidence:
                break

        if last_turn is None:
            raise api_error(503, "chat_retrieval_failed", "Chat retrieval failed.")
        self._store_cached_turn(
            document_id=chat_session.document_id,
            question=message,
            evidence=last_turn.evidence,
            routes=last_turn.routes,
            synthesis=last_turn.synthesis,
            attempts=last_turn.attempts,
        )
        return last_turn

    def _load_conversation_history(
        self,
        session: Session,
        *,
        session_id: str,
    ) -> list[dict[str, str]]:
        history_rows = list(
            session.scalars(
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.created_at.asc())
                .limit(self.MEMORY_MESSAGES)
            )
        )
        return [{"role": row.role, "content": row.content} for row in history_rows]

    def get_response(self, session: Session, *, response_id: str) -> ChatAnswer:
        response = session.get(ChatResponse, response_id)
        if response is None:
            raise api_error(404, "chat_response_not_found", "Chat response was not found.")
        rows = list(
            session.scalars(
                select(ChatResponseEvidence)
                .where(ChatResponseEvidence.response_id == response_id)
                .order_by(ChatResponseEvidence.rank)
            )
        )
        evidence = [
            _candidate_for_evidence_link(session, link, response.session_id)
            for link in rows
        ]
        return ChatAnswer(
            response_id=response.id,
            session_id=response.session_id,
            answer=response.answer,
            confidence=response.confidence,
            insufficient_evidence=response.insufficient_evidence,
            evidence=[candidate.to_public_dict() for candidate in evidence],
            routes=_loads_json_list(response.routes_json),
            model=response.model,
            query_cache_key=response.query_cache_key,
            presentation=_loads_json_dict(response.presentation_json),
            follow_up_suggestions=_loads_json_list(response.follow_up_suggestions_json),
            estimated_cost_usd=response.estimated_cost_usd,
            pipeline_steps=list(PAPERQA_FAKE_AGENT_TOOL_SEQUENCE),
        )

    def get_session_messages(
        self,
        session: Session,
        *,
        session_id: str,
    ) -> dict[str, Any]:
        chat_session = session.get(ChatSession, session_id)
        if chat_session is None:
            raise api_error(404, "chat_session_not_found", "Chat session was not found.")

        messages = list(
            session.scalars(
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.created_at.asc())
            )
        )
        responses = list(
            session.scalars(
                select(ChatResponse)
                .where(ChatResponse.session_id == session_id)
                .order_by(ChatResponse.created_at.asc())
            )
        )
        latest_response = (
            self.get_response(session, response_id=responses[-1].id)
            if responses
            else None
        )
        return {
            "session_id": chat_session.id,
            "document_id": chat_session.document_id,
            "status": chat_session.status,
            "messages": [
                {
                    "message_id": message.id,
                    "role": message.role,
                    "content": message.content,
                    "created_at": message.created_at.isoformat(),
                }
                for message in messages
            ],
            "latest_response": latest_response.__dict__ if latest_response is not None else None,
        }

    def get_latest_session_for_document(
        self,
        session: Session,
        *,
        document_id: str,
    ) -> dict[str, Any] | None:
        chat_session = session.scalar(
            select(ChatSession)
            .where(ChatSession.document_id == document_id)
            .order_by(ChatSession.created_at.desc())
        )
        if chat_session is None:
            return None
        return self.get_session_messages(session, session_id=chat_session.id)

    def reset_document_chat(
        self,
        session: Session,
        *,
        document_id: str,
    ) -> dict[str, int]:
        session_ids = list(
            session.scalars(select(ChatSession.id).where(ChatSession.document_id == document_id))
        )
        if not session_ids:
            return {"sessions_deleted": 0, "messages_deleted": 0, "responses_deleted": 0}

        response_ids = list(
            session.scalars(
                select(ChatResponse.id).where(ChatResponse.session_id.in_(session_ids))
            )
        )

        messages_deleted = 0
        responses_deleted = 0
        if response_ids:
            session.execute(
                delete(ChatResponseEvidence).where(ChatResponseEvidence.response_id.in_(response_ids))
            )
            responses_deleted = session.execute(
                delete(ChatResponse).where(ChatResponse.id.in_(response_ids))
            ).rowcount or 0
        messages_deleted = session.execute(
            delete(ChatMessage).where(ChatMessage.session_id.in_(session_ids))
        ).rowcount or 0
        sessions_deleted = session.execute(
            delete(ChatSession).where(ChatSession.id.in_(session_ids))
        ).rowcount or 0
        session.commit()
        return {
            "sessions_deleted": sessions_deleted,
            "messages_deleted": messages_deleted,
            "responses_deleted": responses_deleted,
        }

    def _lookup_cached_turn(
        self,
        *,
        document_id: str,
        question: str,
        evidence: list[EvidenceCandidate],
        max_evidence: int,
    ) -> CachedChatTurn | None:
        cache_key = _chat_cache_key(document_id, question, evidence, max_evidence)
        with _CHAT_ANSWER_CACHE_LOCK:
            return _CHAT_ANSWER_CACHE.get(cache_key)

    def _store_cached_turn(
        self,
        *,
        document_id: str,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        synthesis,
        attempts: int,
    ) -> None:
        cache_key = _chat_cache_key(document_id, question, evidence, len(evidence))
        with _CHAT_ANSWER_CACHE_LOCK:
            _CHAT_ANSWER_CACHE[cache_key] = CachedChatTurn(
                evidence=evidence,
                routes=routes,
                synthesis=synthesis,
                attempts=attempts,
            )

    def _store_turn(
        self,
        *,
        session: Session,
        chat_session: ChatSession,
        session_id: str,
        message: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        synthesis,
    ) -> ChatAnswer:
        query_cache_key = generate_multimodal_cache_key(
            message,
            [candidate.to_public_dict() for candidate in evidence],
            "hybrid",
            top_k=len(evidence),
            response_type="patent_answer",
        )
        user_message = ChatMessage(
            id=f"msg_{uuid.uuid4().hex}",
            session_id=session_id,
            role="user",
            content=message,
        )
        assistant_message = ChatMessage(
            id=f"msg_{uuid.uuid4().hex}",
            session_id=session_id,
            role="assistant",
            content=synthesis.answer,
        )
        response = ChatResponse(
            id=f"resp_{uuid.uuid4().hex}",
            session_id=session_id,
            user_message_id=user_message.id,
            assistant_message_id=assistant_message.id,
            answer=synthesis.answer,
            confidence=synthesis.confidence,
            insufficient_evidence=synthesis.insufficient_evidence,
            routes_json=json.dumps(routes),
            query_cache_key=query_cache_key,
            model=synthesis.model,
            follow_up_suggestions_json=json.dumps(getattr(synthesis, "follow_up_suggestions", [])),
            presentation_json=json.dumps(
                build_chat_presentation(
                    question=message,
                    synthesis=synthesis,
                    evidence=evidence,
                    routes=routes,
                )
            ),
            estimated_cost_usd=synthesis.estimated_cost_usd,
        )
        session.add_all([user_message, assistant_message, response])
        session.flush()

        for rank, candidate in enumerate(evidence, start=1):
            session.add(
                ChatResponseEvidence(
                    response_id=response.id,
                    evidence_chunk_id=candidate.chunk_id,
                    rank=rank,
                    score=candidate.score,
                )
            )
        if synthesis.model:
            session.add(
                OpenAIUsageEvent(
                    document_id=chat_session.document_id,
                    stage="chat_answer",
                    model=synthesis.model,
                    input_tokens=synthesis.input_tokens,
                    output_tokens=synthesis.output_tokens,
                    estimated_cost_usd=synthesis.estimated_cost_usd,
                    request_id=synthesis.request_id,
                )
            )
        session.commit()
        return _answer_from_parts(
            response_id=response.id,
            session_id=session_id,
            synthesis=synthesis,
            evidence=evidence,
            routes=routes,
            query_cache_key=query_cache_key,
            presentation=_loads_json_dict(response.presentation_json),
        )


def _answer_from_parts(
    *,
    response_id: str,
    session_id: str,
    synthesis,
    evidence: list[EvidenceCandidate],
    routes: list[str],
    query_cache_key: str,
    presentation: dict[str, Any],
) -> ChatAnswer:
    return ChatAnswer(
        response_id=response_id,
        session_id=session_id,
        answer=synthesis.answer,
        confidence=synthesis.confidence,
        insufficient_evidence=synthesis.insufficient_evidence,
        evidence=[candidate.to_public_dict() for candidate in evidence],
        routes=routes,
        model=synthesis.model,
        query_cache_key=query_cache_key,
        pipeline_steps=list(PAPERQA_FAKE_AGENT_TOOL_SEQUENCE),
        presentation=presentation,
        follow_up_suggestions=getattr(synthesis, "follow_up_suggestions", []),
        estimated_cost_usd=synthesis.estimated_cost_usd,
    )


def _chunk_text(text: str, size: int = 80) -> Iterator[str]:
    stripped = text.strip()
    if not stripped:
        return
    start = 0
    while start < len(stripped):
        yield stripped[start : start + size]
        start += size


def _search_attempts(
    initial_max_evidence: int,
    chemistry_mode: bool = False,
) -> list[tuple[int, int]]:
    if chemistry_mode:
        return [(min(3, initial_max_evidence), 50)]
    attempts: list[tuple[int, int]] = []
    for attempt in range(3):
        evidence_limit = min(20, initial_max_evidence + (attempt * 4))
        stage1_k = 50 * (attempt + 1)
        attempts.append((evidence_limit, stage1_k))
    return attempts


def _is_confident(confidence: str) -> bool:
    return confidence.strip().lower() == "high"


def _candidate_for_evidence_link(
    session: Session,
    link: ChatResponseEvidence,
    _session_id: str,
) -> EvidenceCandidate:
    from app.db.models import EvidenceChunkRow

    row = session.get(EvidenceChunkRow, link.evidence_chunk_id)
    if row is None:
        return EvidenceCandidate(
            chunk_id=link.evidence_chunk_id,
            document_id="missing",
            page_number=0,
            section=None,
            block_type="missing",
            text="[missing evidence chunk]",
            bbox=None,
            confidence=0.0,
            source="missing",
            score=link.score,
        )
    bbox = json.loads(row.bbox_json) if row.bbox_json else None
    return EvidenceCandidate(
        chunk_id=row.id,
        document_id=row.document_id,
        page_number=row.page_number,
        section=row.section,
        block_type=row.block_type,
        text=row.text,
        bbox=bbox,
        confidence=row.confidence,
        source=row.source,
        score=link.score,
    )


def _loads_json_list(value: str | None) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _loads_json_dict(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower())


def _chat_cache_key(
    document_id: str,
    question: str,
    evidence: list[EvidenceCandidate],
    max_evidence: int,
) -> str:
    normalized = _normalize_question(question)
    payload = f"{document_id}|{normalized}|{_evidence_signature(evidence)}|{max_evidence}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _evidence_signature(evidence: list[EvidenceCandidate]) -> str:
    parts = []
    for item in evidence:
        parts.append(
            "|".join(
                [
                    str(item.chunk_id),
                    str(item.page_number),
                    item.section or "",
                    item.block_type,
                    f"{item.score:.4f}",
                    hashlib.sha256(item.text.encode("utf-8")).hexdigest()[:16],
                ]
            )
        )
    payload = "\n".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
