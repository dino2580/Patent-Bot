from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import event
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import clear_settings_cache, get_settings
from app.db.models import Base

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        settings = get_settings()
        _ensure_sqlite_parent(settings.db_url)
        connect_args = {}
        if settings.db_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False, "timeout": 30}
        _engine = create_engine(settings.db_url, connect_args=connect_args)
        if settings.db_url.startswith("sqlite"):
            event.listen(_engine, "connect", _configure_sqlite_connection)
        Base.metadata.create_all(bind=_engine)
        _migrate_sqlite_schema(_engine)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _session_factory


def init_db() -> None:
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    _migrate_sqlite_schema(engine)


def get_db_session() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def new_session() -> Session:
    return get_session_factory()()


def reset_engine_for_tests() -> None:
    reset_engine()


def reset_engine() -> None:
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
    clear_settings_cache()


def _ensure_sqlite_parent(db_url: str) -> None:
    url = make_url(db_url)
    if not url.drivername.startswith("sqlite"):
        return
    database = url.database
    if database is None or database in {"", ":memory:"}:
        return
    Path(database).parent.mkdir(parents=True, exist_ok=True)


def _migrate_sqlite_schema(engine: Engine) -> None:
    if not engine.url.get_backend_name().startswith("sqlite"):
        return

    with engine.begin() as connection:
        tables = {
            row[0]
            for row in connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "chat_responses" in tables:
            columns = {
                row[1]
                for row in connection.exec_driver_sql("PRAGMA table_info(chat_responses)")
            }
            if "follow_up_suggestions_json" not in columns:
                connection.exec_driver_sql(
                    "ALTER TABLE chat_responses "
                    "ADD COLUMN follow_up_suggestions_json TEXT DEFAULT '[]'"
                )
                connection.exec_driver_sql(
                    "UPDATE chat_responses "
                    "SET follow_up_suggestions_json = '[]' "
                    "WHERE follow_up_suggestions_json IS NULL"
                )
            if "estimated_cost_usd" not in columns:
                connection.exec_driver_sql(
                    "ALTER TABLE chat_responses "
                    "ADD COLUMN estimated_cost_usd FLOAT DEFAULT 0.0"
                )
                connection.exec_driver_sql(
                    "UPDATE chat_responses "
                    "SET estimated_cost_usd = 0.0 "
                    "WHERE estimated_cost_usd IS NULL"
                )
            if "presentation_json" not in columns:
                connection.exec_driver_sql(
                    "ALTER TABLE chat_responses "
                    "ADD COLUMN presentation_json TEXT DEFAULT '{}'"
                )
                connection.exec_driver_sql(
                    "UPDATE chat_responses "
                    "SET presentation_json = '{}' "
                    "WHERE presentation_json IS NULL"
                )


def _configure_sqlite_connection(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=30000")
    finally:
        cursor.close()
