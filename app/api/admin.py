from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.core.config import clear_settings_cache, get_settings
from app.db.session import get_engine, reset_engine

router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/reload-settings")
def reload_settings() -> dict[str, Any]:
    clear_settings_cache()
    reset_engine()
    settings = get_settings()
    engine = get_engine()
    return {
        "status": "reloaded",
        "storage_dir": str(settings.storage_dir),
        "db_url": settings.db_url,
        "database_backend": engine.url.get_backend_name(),
        "run_background_ingestion": settings.run_background_ingestion,
        "openai_enabled": settings.openai_enabled,
        "openai_chat_model": settings.openai_chat_model,
        "openai_vision_model": settings.openai_vision_model,
        "openai_timeout_seconds": settings.openai_timeout_seconds,
        "ocr_confidence_threshold": settings.ocr_confidence_threshold,
        "chat_min_evidence_score": settings.chat_min_evidence_score,
    }
