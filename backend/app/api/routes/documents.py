"""Document management endpoints: upload, list, inspect, re-index, and delete."""

import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import (
    AccessLevel,
    Document,
    DocumentChunk,
    ProcessingStatus,
    User,
    UserRole,
)
from app.rag.ingestion import compute_sha256, validate_upload
from app.rag.pipeline import get_rag_pipeline
from app.schemas.schemas import DocumentDetailResponse, DocumentResponse
from app.services.audit_service import record_audit_log

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _can_view_document(doc: Document, user: User) -> bool:
    if doc.access_level in {AccessLevel.PUBLIC.value, AccessLevel.EMPLOYEE.value}:
        return True
    if doc.access_level == AccessLevel.ADMIN.value:
        return user.role == UserRole.ADMIN.value
    if doc.access_level == AccessLevel.PRIVATE.value:
        return doc.uploaded_by == user.user_id
    return False


def _can_modify_document(doc: Document, user: User) -> bool:
    if doc.access_level == AccessLevel.PRIVATE.value:
        return doc.uploaded_by == user.user_id
    return user.role == UserRole.ADMIN.value or doc.uploaded_by == user.user_id


def _to_doc_response(doc: Document) -> DocumentResponse:
    return DocumentResponse(
        document_id=doc.document_id,
        filename=doc.filename,
        file_type=doc.file_type,
        file_size=doc.file_size,
        uploaded_by=doc.uploaded_by,
        uploader_name=doc.uploader.name if doc.uploader else None,
        access_level=doc.access_level,
        processing_status=doc.processing_status,
        error_message=doc.error_message,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    access_level: str = Form(default=AccessLevel.EMPLOYEE.value),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Upload, validate, extract, chunk, embed, and index a PDF/DOCX/TXT document."""
    settings = get_settings()
    allowed_levels = {a.value for a in AccessLevel}
    normalized_access = access_level.lower().strip()
    if normalized_access not in allowed_levels:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid access_level '{access_level}'. Must be one of: {', '.join(sorted(allowed_levels))}.",
        )
    if (
        normalized_access in {AccessLevel.ADMIN.value, AccessLevel.PUBLIC.value}
        and current_user.role != UserRole.ADMIN.value
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only administrators can upload 'admin' or 'public' company-wide policy documents.",
        )

    content = await file.read()
    try:
        file_type = validate_upload(
            filename=file.filename or "",
            file_size=len(content),
            max_bytes=settings.max_upload_bytes,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    file_hash = compute_sha256(content)
    safe_name = Path(file.filename or "document").name

    # Prevent duplicate indexing for the same user/access_level and content hash
    duplicate = (
        db.query(Document)
        .filter(
            Document.file_hash == file_hash,
            Document.access_level == normalized_access,
            Document.processing_status == ProcessingStatus.INDEXED.value,
        )
        .first()
    )
    if duplicate and (
        duplicate.access_level != AccessLevel.PRIVATE.value
        or duplicate.uploaded_by == current_user.user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Duplicate document detected: '{duplicate.filename}' with identical content is already indexed.",
        )

    doc_id = str(uuid.uuid4())
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"{doc_id}_{safe_name}"
    stored_path.write_bytes(content)

    doc = Document(
        document_id=doc_id,
        filename=safe_name,
        file_type=file_type,
        file_size=len(content),
        file_hash=file_hash,
        storage_path=str(stored_path),
        uploaded_by=current_user.user_id,
        access_level=normalized_access,
        processing_status=ProcessingStatus.PROCESSING.value,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    pipeline = get_rag_pipeline(settings)
    try:
        page_count, chunks = pipeline.index_document(
            document_id=doc.document_id,
            filename=doc.filename,
            file_path=stored_path,
            file_type=doc.file_type,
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
        doc.error_message = None
        db.commit()
        db.refresh(doc)

        record_audit_log(
            db=db,
            user_id=current_user.user_id,
            action="DOCUMENT_UPLOADED",
            details=f"Indexed '{doc.filename}' ({doc.chunk_count} chunks, access={doc.access_level})",
        )
    except Exception as exc:
        db.rollback()
        failed_doc = db.query(Document).filter(Document.document_id == doc_id).first()
        if failed_doc:
            failed_doc.processing_status = ProcessingStatus.FAILED.value
            failed_doc.error_message = str(exc)
            db.commit()
            db.refresh(failed_doc)
            doc = failed_doc
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Document processing failed: {exc}",
        ) from exc

    return _to_doc_response(doc)


@router.get("", response_model=List[DocumentResponse])
def list_documents(
    search: Optional[str] = Query(default=None, max_length=200),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List documents authorized for the current user with optional search and status filter."""
    query = db.query(Document)

    if current_user.role == UserRole.ADMIN.value:
        query = query.filter(
            or_(
                Document.access_level.in_(
                    [AccessLevel.PUBLIC.value, AccessLevel.EMPLOYEE.value, AccessLevel.ADMIN.value]
                ),
                (Document.access_level == AccessLevel.PRIVATE.value)
                & (Document.uploaded_by == current_user.user_id),
            )
        )
    else:
        query = query.filter(
            or_(
                Document.access_level.in_(
                    [AccessLevel.PUBLIC.value, AccessLevel.EMPLOYEE.value]
                ),
                (Document.access_level == AccessLevel.PRIVATE.value)
                & (Document.uploaded_by == current_user.user_id),
            )
        )

    if search:
        query = query.filter(Document.filename.ilike(f"%{search.strip()}%"))
    if status_filter:
        query = query.filter(Document.processing_status == status_filter.strip().lower())

    docs = query.order_by(Document.created_at.desc()).all()
    return [_to_doc_response(d) for d in docs]


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retrieve metadata and sample chunks for an authorized document."""
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if not _can_view_document(doc, current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this document.",
        )

    sample_chunks = [
        c.chunk_text[:300]
        for c in db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.document_id)
        .order_by(DocumentChunk.chunk_index.asc())
        .limit(5)
        .all()
    ]
    base = _to_doc_response(doc)
    return DocumentDetailResponse(**base.model_dump(), sample_chunks=sample_chunks)


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a document from SQL storage, ChromaDB vector store, and local disk."""
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if not _can_modify_document(doc, current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to delete this document.",
        )

    settings = get_settings()
    pipeline = get_rag_pipeline(settings)
    pipeline.delete_document(doc.document_id)

    stored_file = Path(doc.storage_path)
    if stored_file.exists():
        stored_file.unlink(missing_ok=True)

    filename = doc.filename
    db.delete(doc)
    db.commit()

    record_audit_log(
        db=db,
        user_id=current_user.user_id,
        action="DOCUMENT_DELETED",
        details=f"Deleted '{filename}' ({document_id})",
    )
    return {"status": "deleted", "document_id": document_id, "filename": filename}


@router.post("/{document_id}/reindex", response_model=DocumentResponse)
def reindex_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Re-extract, re-chunk, and re-embed an existing document into ChromaDB."""
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if not _can_modify_document(doc, current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to re-index this document.",
        )

    stored_path = Path(doc.storage_path)
    if not stored_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Source file no longer exists on disk.",
        )

    settings = get_settings()
    pipeline = get_rag_pipeline(settings)

    doc.processing_status = ProcessingStatus.PROCESSING.value
    db.commit()

    try:
        db.query(DocumentChunk).filter(
            DocumentChunk.document_id == doc.document_id
        ).delete()
        page_count, chunks = pipeline.index_document(
            document_id=doc.document_id,
            filename=doc.filename,
            file_path=stored_path,
            file_type=doc.file_type,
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
        doc.error_message = None
        db.commit()
        db.refresh(doc)

        record_audit_log(
            db=db,
            user_id=current_user.user_id,
            action="DOCUMENT_REINDEXED",
            details=f"Re-indexed '{doc.filename}' ({doc.chunk_count} chunks)",
        )
    except Exception as exc:
        doc.processing_status = ProcessingStatus.FAILED.value
        doc.error_message = str(exc)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Re-indexing failed: {exc}",
        ) from exc

    return _to_doc_response(doc)
