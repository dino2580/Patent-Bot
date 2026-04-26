from __future__ import annotations

from typing import Any

from fastapi import HTTPException


class DependencyUnavailable(RuntimeError):
    """Raised when a configured production adapter cannot call its external dependency."""


def api_error(
    status_code: int,
    code: str,
    message: str,
    extra: dict[str, Any] | None = None,
) -> HTTPException:
    detail: dict[str, Any] = {"code": code, "message": message}
    if extra:
        detail.update(extra)
    return HTTPException(status_code=status_code, detail=detail)
