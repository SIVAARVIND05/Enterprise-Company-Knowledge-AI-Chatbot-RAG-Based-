"""Startup seeding for default NovaTech accounts and sample policy documents."""

import logging
import shutil
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import hash_password
from app.models.models import (
    AccessLevel,
    Document,
    DocumentChunk,
    ProcessingStatus,
    User,
    UserRole,
)
from app.rag.ingestion import compute_sha256
from app.rag.pipeline import get_rag_pipeline
from app.services.audit_service import record_audit_log

logger = logging.getLogger(__name__)


def seed_initial_data(db: Session, settings: Settings) -> None:
    """Ensure default demo accounts and sample company PDFs are seeded idempotently."""
    admin = (
        db.query(User)
        .filter(User.email == settings.DEFAULT_ADMIN_EMAIL.lower())
        .first()
    )
    if not admin:
        admin = User(
            name="Aarav Mehta (IT Admin)",
            email=settings.DEFAULT_ADMIN_EMAIL.lower(),
            password_hash=hash_password(settings.DEFAULT_ADMIN_PASSWORD),
            role=UserRole.ADMIN.value,
        )
        db.add(admin)
        db.commit()
        db.refresh(admin)

    employee = (
        db.query(User)
        .filter(User.email == settings.DEFAULT_EMPLOYEE_EMAIL.lower())
        .first()
    )
    if not employee:
        employee = User(
            name="Priya Nair (Employee)",
            email=settings.DEFAULT_EMPLOYEE_EMAIL.lower(),
            password_hash=hash_password(settings.DEFAULT_EMPLOYEE_PASSWORD),
            role=UserRole.EMPLOYEE.value,
        )
        db.add(employee)
        db.commit()
        db.refresh(employee)

    if not settings.SEED_SAMPLE_DOCS:
        return

    sample_dir = Path(settings.SAMPLE_DOCS_DIR)
    if not sample_dir.is_absolute():
        sample_dir = (Path(__file__).resolve().parents[2] / settings.SAMPLE_DOCS_DIR).resolve()

    if not sample_dir.exists():
        logger.info("Sample documents directory not found at %s; skipping auto-seed.", sample_dir)
        return

    existing_docs = db.query(Document).count()
    if existing_docs > 0:
        return

    pipeline = get_rag_pipeline(settings)
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in sorted(sample_dir.glob("*.pdf")):
        file_bytes = pdf_path.read_bytes()
        doc_id = str(uuid.uuid4())
        stored_path = upload_dir / f"{doc_id}_{pdf_path.name}"
        shutil.copy2(pdf_path, stored_path)

        doc = Document(
            document_id=doc_id,
            filename=pdf_path.name,
            file_type="pdf",
            file_size=len(file_bytes),
            file_hash=compute_sha256(file_bytes),
            storage_path=str(stored_path),
            uploaded_by=admin.user_id,
            access_level=AccessLevel.EMPLOYEE.value,
            processing_status=ProcessingStatus.PROCESSING.value,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        try:
            page_count, chunks = pipeline.index_document(
                document_id=doc.document_id,
                filename=doc.filename,
                file_path=stored_path,
                file_type="pdf",
                access_level=doc.access_level,
                uploaded_by=doc.uploaded_by,
            )
            for chunk in chunks:
                db.add(
                    DocumentChunk(
                        chunk_id=chunk.chunk_id,
                        document_id=doc.document_id,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        chunk_text=chunk.chunk_text,
                        embedding_reference=f"{pipeline.vector_store.collection_name}:{chunk.chunk_id}",
                    )
                )
            doc.page_count = page_count
            doc.chunk_count = len(chunks)
            doc.processing_status = ProcessingStatus.INDEXED.value
            db.commit()
        except Exception as exc:
            logger.error("Failed to seed sample document %s: %s", pdf_path.name, exc)
            doc.processing_status = ProcessingStatus.FAILED.value
            doc.error_message = str(exc)
            db.commit()

    record_audit_log(
        db=db,
        user_id=admin.user_id,
        action="SAMPLE_DOCS_SEEDED",
        details="Auto-seeded NovaTech Solutions demonstration policy documents",
    )
