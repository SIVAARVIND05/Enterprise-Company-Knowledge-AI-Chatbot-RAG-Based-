"""FastAPI application entrypoint for NovaTech Knowledge AI Assistant."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import admin, analytics, auth, chat, documents
from app.core.config import get_settings
from app.db.database import SessionLocal, init_db
from app.services.seed_service import seed_initial_data


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    init_db()
    db = SessionLocal()
    try:
        seed_initial_data(db, settings)
    finally:
        db.close()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Production-style Enterprise Knowledge AI Assistant using RAG, "
            "LangChain, ChromaDB, and FastAPI for NovaTech Solutions."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(analytics.router)
    app.include_router(admin.router)

    @app.get("/api/health", tags=["Health"])
    def health_check():
        missing_credentials = []
        if settings.is_demo_mode:
            missing_credentials.append("OPENAI_API_KEY or GEMINI_API_KEY")
        return {
            "status": "healthy",
            "app_name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "environment": settings.ENVIRONMENT,
            "ai_mode": "demo" if settings.is_demo_mode else "live",
            "llm_provider": settings.resolved_llm_provider,
            "embedding_provider": settings.resolved_embedding_provider,
            "missing_credentials": missing_credentials,
        }

    return app


app = create_app()
