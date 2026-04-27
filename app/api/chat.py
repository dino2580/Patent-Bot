from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.chat.service import ChatService
from app.core.config import Settings, get_settings
from app.core.errors import api_error
from app.db.models import StepLog
from app.db.session import get_db_session

router = APIRouter(prefix="/chat", tags=["chat"])


class CreateChatSessionRequest(BaseModel):
    document_id: str
    title: str | None = None


class SendMessageRequest(BaseModel):
    message: str = Field(min_length=1)
    max_evidence: int = Field(default=8, ge=1, le=20)


@router.post("/sessions", status_code=201)
def create_chat_session(
    request: CreateChatSessionRequest,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    chat_session = ChatService(settings).create_session(
        session,
        document_id=request.document_id,
        title=request.title,
    )
    return {
        "session_id": chat_session.id,
        "document_id": chat_session.document_id,
        "status": chat_session.status,
    }


@router.post("/sessions/{session_id}/messages")
def send_chat_message(
    session_id: str,
    request: SendMessageRequest,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    answer = ChatService(settings).answer_message(
        session,
        session_id=session_id,
        message=request.message,
        max_evidence=request.max_evidence,
    )
    return answer.__dict__


@router.post("/sessions/{session_id}/stream")
async def stream_chat_message(
    session_id: str,
    request: SendMessageRequest,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
):
    """Stream chat response using Server-Sent Events."""
    service = ChatService(settings)

    def event_generator():
        try:
            # Retrieval happens inside stream_answer (blocking for now)
            # Final synthesis is yielded chunk by chunk
            for chunk in service.stream_answer(
                session,
                session_id=session_id,
                message=request.message,
                max_evidence=request.max_evidence,
            ):
                yield {"data": chunk}
        except HTTPException as exc:
            yield {"data": f"\n\n[Error] {_http_exception_message(exc)}"}
        except Exception:
            yield {"data": "\n\n[Error] Chat request failed unexpectedly."}

    return EventSourceResponse(event_generator())


@router.get("/sessions/{session_id}/messages")
def list_chat_messages(
    session_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    return ChatService(settings).get_session_messages(session, session_id=session_id)


@router.get("/documents/{document_id}/session")
def get_latest_chat_session_for_document(
    document_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    payload = ChatService(settings).get_latest_session_for_document(
        session,
        document_id=document_id,
    )
    if payload is None:
        raise api_error(404, "chat_session_not_found", "Chat session was not found.")
    return payload


@router.delete("/documents/{document_id}/session", status_code=204)
def reset_chat_session_for_document(
    document_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> None:
    ChatService(settings).reset_document_chat(session, document_id=document_id)


@router.get("/responses/{response_id}")
def get_chat_response(
    response_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    answer = ChatService(settings).get_response(session, response_id=response_id)
    return answer.__dict__


@router.get("/sessions/{session_id}/logs")
def get_chat_logs(
    session_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    chat_session = ChatService(settings).get_session_messages(session, session_id=session_id)
    logs = list(
        session.scalars(
            select(StepLog)
            .where(StepLog.session_id == session_id)
            .order_by(StepLog.id.asc())
        )
    )
    return {
        "session": chat_session,
        "logs": [
            {
                "log_id": log.id,
                "component": log.component,
                "step_name": log.step_name,
                "status": log.status,
                "document_id": log.document_id,
                "input_json": log.input_json,
                "output_json": log.output_json,
                "error_json": log.error_json,
                "created_at": log.created_at.isoformat(),
            }
            for log in logs
        ],
    }


def _http_exception_message(exc: HTTPException) -> str:
    detail = exc.detail
    if isinstance(detail, dict):
        message = detail.get("message")
        if isinstance(message, str) and message.strip():
            return message
        code = detail.get("code")
        if isinstance(code, str) and code.strip():
            return code
    if isinstance(detail, str) and detail.strip():
        return detail
    return "Chat request failed."
