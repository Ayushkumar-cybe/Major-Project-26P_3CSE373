"""
db/database.py
--------------
SQLAlchemy engine and session management.

Supports:
  - PostgreSQL via connection parameters or DATABASE_URL
  - Automatic SQLite fallback for local development and testing
  - Context manager and dependency for session lifetime management
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

import yaml
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from db.models import Base

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_database_url(config_path: Optional[str | Path] = None) -> str:
    """
    Determine the database connection URL from environment or config.
    Defaults to SQLite for seamless local execution and testing.
    In Docker/Production, set DATABASE_URL to connect to PostgreSQL.
    """
    env_url = os.environ.get("DATABASE_URL")
    if env_url:
        # If url starts with postgresql://, normalize to postgresql+psycopg2:// for psycopg2 driver
        if env_url.startswith("postgresql://") and not env_url.startswith("postgresql+"):
            env_url = env_url.replace("postgresql://", "postgresql+psycopg2://", 1)
        return env_url

    # Check if explicitly requested to use Postgres
    if os.environ.get("USE_POSTGRES", "0") == "1":
        if config_path is None:
            config_path = PROJECT_ROOT / "config" / "config.yaml"

        cfg = {}
        if Path(config_path).exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning("Could not read config at %s: %s", config_path, e)

        db_cfg = cfg.get("database", {})
        user = db_cfg.get("user")
        password = db_cfg.get("password")
        host = db_cfg.get("host", "localhost")
        port = db_cfg.get("port", 5432)
        name = db_cfg.get("name", "paddy_disease_db")

        if user and password:
            return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"

    # Default to SQLite for local development and testing
    sqlite_path = PROJECT_ROOT / "db" / "paddy_disease.db"
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{sqlite_path.as_posix()}"


# Default engine setup
DB_URL = get_database_url()
connect_args = {"check_same_thread": False} if DB_URL.startswith("sqlite") else {}

engine = create_engine(DB_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def reset_engine(url: str):
    """Rebind engine to a new URL (useful for tests with in-memory sqlite)."""
    global engine, SessionLocal, DB_URL
    DB_URL = url
    c_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=c_args, pool_pre_ping=True)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """
    Context manager yielding a SQLAlchemy session.
    Automatically commits on success or rolls back on exception.
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
