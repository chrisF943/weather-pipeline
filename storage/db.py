"""SQLAlchemy engine + session helpers.

The engine target is chosen at runtime:
  * If `AZURE_SQL_CONN_STR` is set in the environment, a `mssql+pyodbc` engine
    is built from that connection string.
  * Otherwise, a local SQLite file engine is built (the URL is logged so
    operators are never surprised).

The `init_db()` helper creates all tables declared on the `Base` registry.
`session_scope()` provides a context manager that commits on success and
rolls back on exception.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config import get_config
from storage.schema import Base

logger = logging.getLogger(__name__)


# Default URL used when neither an Azure SQL conn string nor an explicit
# override is provided. We point at a local file so multiple connections can
# share the same data (in-memory :memory: would give each session a fresh DB).
DEFAULT_SQLITE_URL = "sqlite:///./weather.db"


_engine: Optional[Engine] = None
_SessionFactory: Optional[sessionmaker[Session]] = None


def _resolve_url(explicit_url: Optional[str] = None) -> str:
    """Pick a SQLAlchemy URL using the following precedence:

    1. The `explicit_url` argument (used by tests to inject in-memory SQLite).
    2. `AZURE_SQL_CONN_STR` from the environment (Azure SQL).
    3. A local SQLite fallback.
    """

    if explicit_url:
        return explicit_url

    cfg = get_config()
    if cfg.has_azure_sql:
        url = cfg.azure_sql_conn_str
        logger.info("Using Azure SQL storage (driver: %s).", url.split(":", 1)[0])
        return url

    logger.warning(
        "AZURE_SQL_CONN_STR is empty — falling back to local SQLite at %s. "
        "Set AZURE_SQL_CONN_STR in your .env to use Azure SQL.",
        DEFAULT_SQLITE_URL,
    )
    return DEFAULT_SQLITE_URL


def _make_engine(url: str) -> Engine:
    """Build a SQLAlchemy engine, with SQLite-friendly connect args."""

    if url.startswith("sqlite"):
        engine = create_engine(
            url,
            future=True,
            connect_args={"check_same_thread": False},
        )

        # Enforce FK constraints on SQLite.
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fk(dbapi_conn, _):  # noqa: ANN001
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return engine

    return create_engine(url, future=True, pool_pre_ping=True)


def get_engine(explicit_url: Optional[str] = None) -> Engine:
    """Return the process-wide SQLAlchemy engine, building it on first use.

    Args:
        explicit_url: Optional override for the engine URL. Used by tests to
            inject an in-memory SQLite connection.
    """

    global _engine
    if _engine is None or explicit_url is not None:
        url = _resolve_url(explicit_url)
        _engine = _make_engine(url)
    return _engine


def _get_session_factory() -> sessionmaker[Session]:
    """Return a process-wide `sessionmaker` bound to the engine."""

    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(
            bind=get_engine(), expire_on_commit=False, future=True
        )
    return _SessionFactory


def init_db(explicit_url: Optional[str] = None) -> None:
    """Create all tables declared on `Base` if they do not exist."""

    engine = get_engine(explicit_url)
    logger.info(
        "Initializing schema on %s", str(engine.url).replace(_password_part(engine), "***")
    )
    Base.metadata.create_all(engine)


def _password_part(engine: Engine) -> str:
    """Return the password fragment of an engine URL (used for log redaction)."""

    try:
        return f":{engine.url.password}@"
    except Exception:  # noqa: BLE001
        return ""


@contextmanager
def session_scope() -> Iterator[Session]:
    """Context manager that yields a Session and commits/rolls back as needed.

    Usage:
        with session_scope() as s:
            s.add(obj)
    """

    session = _get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine_for_tests() -> None:
    """Drop the cached engine and session factory (test helper)."""

    global _engine, _SessionFactory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionFactory = None


__all__ = [
    "DEFAULT_SQLITE_URL",
    "get_engine",
    "init_db",
    "session_scope",
    "reset_engine_for_tests",
]
