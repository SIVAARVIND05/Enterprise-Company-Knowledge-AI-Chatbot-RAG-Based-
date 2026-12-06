"""Pytest fixtures providing isolated temp SQLite DB, temp ChromaDB, and FastAPI TestClient."""

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure backend package is importable
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture()
def test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Configure isolated database, upload dir, and ChromaDB directory per test module/session."""
    db_file = tmp_path / "test_novatech.db"
    chroma_dir = tmp_path / "chroma_db"
    upload_dir = tmp_path / "uploads"
    sample_dir = BACKEND_DIR.parent / "sample_documents"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(chroma_dir))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("SAMPLE_DOCS_DIR", str(sample_dir))
    monkeypatch.setenv("SEED_SAMPLE_DOCS", "true")
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "demo")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("SECRET_KEY", "test-secret-key-for-pytest-only-32chars!")

    # Clear cached settings and pipeline
    from app.core.config import get_settings
    from app.rag.pipeline import reset_rag_pipeline

    get_settings.cache_clear()
    reset_rag_pipeline()

    # Rebuild SQLAlchemy engine bound to the test SQLite path
    import app.db.database as db_mod
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker

    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    db_mod.engine = engine
    db_mod.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    # Refresh references in route/main modules
    import app.main as main_mod

    main_mod.SessionLocal = db_mod.SessionLocal

    from app.main import create_app

    app = create_app()
    with TestClient(app) as client:
        yield client

    get_settings.cache_clear()
    reset_rag_pipeline()
    engine.dispose()
