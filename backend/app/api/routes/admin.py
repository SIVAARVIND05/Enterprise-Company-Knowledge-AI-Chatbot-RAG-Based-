"""Admin-only endpoints: user management, role updates, audit logs, and feedback review."""

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import require_admin
from app.db.database import get_db
from app.models.models import AuditLog, Feedback, User
from app.schemas.schemas import (
    AuditLogResponse,
    FeedbackResponse,
    UpdateUserRoleRequest,
    UserResponse,
)
from app.services.audit_service import record_audit_log

router = APIRouter(prefix="/api/admin", tags=["Admin"])


@router.get("/users", response_model=List[UserResponse])
def list_users(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """List all registered NovaTech employees and administrators."""
    users = db.query(User).order_by(User.created_at.desc()).all()
    return [UserResponse.model_validate(u) for u in users]


@router.patch("/users/{user_id}/role", response_model=UserResponse)
def update_user_role(
    user_id: str,
    payload: UpdateUserRoleRequest,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Update a user's RBAC role ('admin' or 'employee') and log the action."""
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found."
        )
    if user.user_id == admin.user_id and payload.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot revoke their own admin role.",
        )

    old_role = user.role
    user.role = payload.role
    db.commit()
    db.refresh(user)

    record_audit_log(
        db=db,
        user_id=admin.user_id,
        action="USER_ROLE_UPDATED",
        details=f"Changed role for {user.email} from '{old_role}' to '{payload.role}'",
    )
    return UserResponse.model_validate(user)


@router.get("/audit-logs", response_model=List[AuditLogResponse])
def get_audit_logs(
    limit: int = 100,
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Retrieve administrative and security audit logs."""
    logs = (
        db.query(AuditLog)
        .order_by(AuditLog.timestamp.desc())
        .limit(min(limit, 500))
        .all()
    )
    return [
        AuditLogResponse(
            log_id=l.log_id,
            user_id=l.user_id,
            user_email=l.user.email if l.user else None,
            action=l.action,
            details=l.details,
            timestamp=l.timestamp,
        )
        for l in logs
    ]


@router.get("/feedback", response_model=List[FeedbackResponse])
def get_all_feedback(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Review all employee feedback submissions on AI responses."""
    rows = db.query(Feedback).order_by(Feedback.created_at.desc()).all()
    return [
        FeedbackResponse(
            feedback_id=f.feedback_id,
            message_id=f.message_id,
            user_id=f.user_id,
            user_name=f.user.name if f.user else None,
            message_excerpt=f.message.message_text[:160] if f.message else None,
            rating=f.rating,
            comments=f.comments,
            created_at=f.created_at,
        )
        for f in rows
    ]
