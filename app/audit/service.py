from __future__ import annotations

import json
import logging
import threading
from dataclasses import is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import StepLog

logger = logging.getLogger(__name__)
_WRITE_LOCK = threading.Lock()
_AUDIT_LOG_FILENAME = "step_logs.jsonl"


class AuditLogger:
    def __init__(self, session: Session) -> None:
        self.session = session

    def record_step(
        self,
        *,
        component: str,
        step_name: str,
        status: str,
        document_id: str | None = None,
        session_id: str | None = None,
        correlation_id: str | None = None,
        input_data: Any = None,
        output_data: Any = None,
        error_data: Any = None,
    ) -> StepLog:
        now = datetime.now(UTC)
        row = StepLog(
            component=component,
            step_name=step_name,
            status=status,
            document_id=document_id,
            session_id=session_id,
            correlation_id=correlation_id,
            input_json=_dump_json(input_data),
            output_json=_dump_json(output_data),
            error_json=_dump_json(error_data),
            created_at=now,
            finished_at=now,
        )
        self.session.add(row)
        try:
            self.session.flush()
        except OperationalError as exc:
            if _is_sqlite_locked_error(exc):
                self.session.rollback()
                logger.warning(
                    "Skipping in-database audit log for %s.%s because SQLite was locked.",
                    component,
                    step_name,
                )
            else:
                raise
        _append_step_log_file(
            {
                "id": row.id,
                "component": component,
                "step_name": step_name,
                "status": status,
                "document_id": document_id,
                "session_id": session_id,
                "correlation_id": correlation_id,
                "input": _jsonable(input_data),
                "output": _jsonable(output_data),
                "error": _jsonable(error_data),
                "created_at": now,
                "finished_at": now,
            }
        )
        return row


def get_audit_log_path() -> Path:
    return get_settings().storage_dir / "logs" / _AUDIT_LOG_FILENAME


def ensure_audit_log_dir() -> Path:
    path = get_audit_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _dump_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True)


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(vars(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return _jsonable(vars(value))
    return value


def _append_step_log_file(record: dict[str, Any]) -> None:
    path = ensure_audit_log_dir()
    payload = json.dumps(_jsonable(record), ensure_ascii=False, sort_keys=True)
    try:
        with _WRITE_LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(payload)
                handle.write("\n")
    except OSError:
        logger.exception("Failed to append audit step log to %s", path)


def _is_sqlite_locked_error(exc: OperationalError) -> bool:
    message = str(exc).lower()
    return "database is locked" in message or "database table is locked" in message
