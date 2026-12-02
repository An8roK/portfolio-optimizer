"""Vendor-neutral SQLAlchemy 2.0 database engine and session management via DATABASE_URL."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from functools import lru_cache
import os
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

# Load local .env automatically when present (gitignored; ignored in Cloud Run where env vars exist).
load_dotenv()


class DatabaseConfigError(RuntimeError):
    """Raised when DATABASE_URL or Cloud SQL environment variables are missing or malformed."""


def normalize_database_url(raw_url: str) -> str:
    """Normalize standard PostgreSQL URLs to use the psycopg v3 SQLAlchemy dialect."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def get_database_url() -> str:
    """Build PostgreSQL connection URL from Cloud Run Unix socket env vars or standard DATABASE_URL."""
    conn_name = os.getenv("CLOUD_SQL_CONNECTION_NAME", "").strip()
    if conn_name:
        user = os.getenv("IPS_DB_USER", "").strip()
        password = os.getenv("IPS_DB_PASSWORD", "").strip()
        db_name = os.getenv("IPS_DB_NAME", "").strip()
        missing = [
            name
            for name, val in (
                ("IPS_DB_USER", user),
                ("IPS_DB_PASSWORD", password),
                ("IPS_DB_NAME", db_name),
            )
            if not val
        ]
        if missing:
            raise DatabaseConfigError(
                f"CLOUD_SQL_CONNECTION_NAME is set, but required env vars are missing: {', '.join(missing)}."
            )
        socket_dir = f"/cloudsql/{conn_name}"
        return (
            f"postgresql+psycopg://{quote_plus(user)}:{quote_plus(password)}"
            f"@/{quote_plus(db_name)}?host={quote_plus(socket_dir)}"
        )

    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw:
        raise DatabaseConfigError(
            "DATABASE_URL environment variable is not set. Configure it in .env locally or "
            "provide CLOUD_SQL_CONNECTION_NAME + IPS_DB_* on Cloud Run."
        )
    return normalize_database_url(raw)


@lru_cache(maxsize=4)
def get_engine(database_url: str | None = None) -> Engine:
    """Create a cached SQLAlchemy 2.0 engine with connection health checks (pool_pre_ping)."""
    url = normalize_database_url(database_url) if database_url else get_database_url()
    connect_args = {"connect_timeout": 10} if url.startswith("postgresql") else {}
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        future=True,
        connect_args=connect_args,
    )


def build_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return a SQLAlchemy 2.0 sessionmaker bound to the active engine."""
    return sessionmaker(
        bind=get_engine(database_url),
        autoflush=False,
        expire_on_commit=False,
    )


@contextmanager
def get_session(database_url: str | None = None) -> Generator[Session, None, None]:
    """Context manager yielding a transactional SQLAlchemy session with automatic rollback."""
    factory = build_session_factory(database_url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
