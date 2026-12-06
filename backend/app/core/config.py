"""Application settings and environment configuration."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed runtime settings loaded from environment variables."""

    APP_NAME: str = "NovaTech Knowledge AI"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    SECRET_KEY: str = "dev-only-insecure-secret-change-in-production-novatech-2026"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 480

    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    DATABASE_URL: str = "sqlite:///./data/novatech.db"
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    UPLOAD_DIR: str = "./data/uploads"
    SAMPLE_DOCS_DIR: str = "../sample_documents"
    MAX_UPLOAD_SIZE_MB: int = 20

    # AI / RAG provider configuration
    LLM_PROVIDER: str = "auto"  # "openai" | "gemini" | "auto" | "demo"
    EMBEDDING_PROVIDER: str = "auto"  # "openai" | "gemini" | "auto" | "demo"

    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_EMBEDDING_MODEL: str = "models/text-embedding-004"

    # RAG tuning
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    RETRIEVAL_TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.25

    # Startup seed configuration
    SEED_SAMPLE_DOCS: bool = True
    DEFAULT_ADMIN_EMAIL: str = "admin@novatech.com"
    DEFAULT_ADMIN_PASSWORD: str = "Admin@NovaTech2026!"
    DEFAULT_EMPLOYEE_EMAIL: str = "employee@novatech.com"
    DEFAULT_EMPLOYEE_PASSWORD: str = "Employee@NovaTech2026!"

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def resolved_llm_provider(self) -> str:
        choice = self.LLM_PROVIDER.lower().strip()
        if choice == "openai" and self.OPENAI_API_KEY:
            return "openai"
        if choice == "gemini" and self.GEMINI_API_KEY:
            return "gemini"
        if choice == "auto":
            if self.OPENAI_API_KEY:
                return "openai"
            if self.GEMINI_API_KEY:
                return "gemini"
        return "demo"

    @property
    def resolved_embedding_provider(self) -> str:
        choice = self.EMBEDDING_PROVIDER.lower().strip()
        if choice == "openai" and self.OPENAI_API_KEY:
            return "openai"
        if choice == "gemini" and self.GEMINI_API_KEY:
            return "gemini"
        if choice == "auto":
            if self.OPENAI_API_KEY:
                return "openai"
            if self.GEMINI_API_KEY:
                return "gemini"
        return "demo"

    @property
    def is_demo_mode(self) -> bool:
        return (
            self.resolved_llm_provider == "demo"
            or self.resolved_embedding_provider == "demo"
        )

    def ensure_directories(self) -> None:
        Path(self.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        if self.DATABASE_URL.startswith("sqlite:///"):
            db_path = self.DATABASE_URL.replace("sqlite:///", "", 1)
            if db_path and db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
