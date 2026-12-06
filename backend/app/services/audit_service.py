"""Audit logging helper service."""

from sqlalchemy.orm import Session

from app.models.models import AuditLog


def record_audit_log(
    db: Session,
    user_id: str,
    action: str,
    details: str | None = None,
) -> AuditLog:
    """Persist an administrative or security-relevant audit event."""
    entry = AuditLog(user_id=user_id, action=action, details=details)
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
