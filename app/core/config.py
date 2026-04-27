from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    storage_dir: Path
    db_url: str
    max_upload_bytes: int
    run_background_ingestion: bool
    openai_enabled: bool
    openai_api_key: str | None
    openai_vision_model: str
    openai_chat_model: str
    openai_timeout_seconds: float
    ocr_confidence_threshold: float
    chat_min_evidence_score: float = 2.0


@lru_cache
def get_settings() -> Settings:
    storage_dir = Path(os.getenv("PATENT_BOT_STORAGE_DIR", "storage")).resolve()
    return Settings(
        storage_dir=storage_dir,
        db_url=os.getenv("PATENT_BOT_DB_URL", f"sqlite:///{storage_dir / 'patent_bot.db'}"),
        max_upload_bytes=int(os.getenv("PATENT_BOT_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024))),
        run_background_ingestion=_env_bool("PATENT_BOT_RUN_BACKGROUND_INGESTION", True),
        openai_enabled=_env_bool("PATENT_BOT_OPENAI_ENABLED", False),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_vision_model=os.getenv("PATENT_BOT_OPENAI_VISION_MODEL", "gpt-5-nano"),
        openai_chat_model=os.getenv("PATENT_BOT_OPENAI_CHAT_MODEL", "gpt-5-nano"),
        openai_timeout_seconds=float(os.getenv("PATENT_BOT_OPENAI_TIMEOUT_SECONDS", "60")),
        ocr_confidence_threshold=float(os.getenv("PATENT_BOT_OCR_CONFIDENCE_THRESHOLD", "0.85")),
        chat_min_evidence_score=float(os.getenv("PATENT_BOT_CHAT_MIN_EVIDENCE_SCORE", "2")),
    )


def clear_settings_cache() -> None:
    get_settings.cache_clear()


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
