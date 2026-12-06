"""Analytics endpoints for dashboard KPIs, topic trends, and activity timeline."""

import re
from collections import Counter
from typing import List

from fastapi import APIRouter, Depends
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import (
    AccessLevel,
    AuditLog,
    Document,
    DocumentChunk,
    Message,
    MessageRole,
    ProcessingStatus,
    User,
    UserRole,
)
from app.schemas.schemas import (
    ActivityItem,
    DashboardAnalyticsResponse,
    StatusBreakdown,
    TopicCount,
)

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])

_TOPIC_RULES = [
    ("Leave & PTO", r"\b(leave|casual|sick|annual|pto|maternity|paternity|bereavement)\b"),
    ("Work From Home", r"\b(wfh|work from home|remote|hybrid|telecommute)\b"),
    ("Attendance & Hours", r"\b(attendance|shift|working hours|punctuality|late|core hours)\b"),
    ("Holidays", r"\b(holiday|holidays|calendar|festival)\b"),
    ("IT Security", r"\b(security|password|mfa|vpn|phishing|encryption|laptop|cyber)\b"),
    ("Onboarding", r"\b(onboarding|joining|induction|orientation|checklist)\b"),
    ("Code of Conduct", r"\b(conduct|ethics|harassment|compliance|discipline)\b"),
    ("Training & L&D", r"\b(training|learning|certification|stipend|development|workshop)\b"),
]


def _extract_topics(questions: List[str]) -> List[TopicCount]:
    counts: Counter[str] = Counter()
    for q in questions:
        q_lower = q.lower()
        matched = False
        for label, pattern in _TOPIC_RULES:
            if re.search(pattern, q_lower):
                counts[label] += 1
                matched = True
        if not matched:
            counts["General Policy"] += 1
    if not counts:
        # Baseline categories so new workspaces still render a meaningful chart structure
        return [
            TopicCount(topic="Leave & PTO", count=0),
            TopicCount(topic="Work From Home", count=0),
            TopicCount(topic="IT Security", count=0),
            TopicCount(topic="Onboarding", count=0),
        ]
    return [TopicCount(topic=t, count=c) for t, c in counts.most_common(6)]


def _build_activity_items(db: Session, current_user: User, limit: int = 15) -> List[ActivityItem]:
    items: List[ActivityItem] = []

    log_query = db.query(AuditLog)
    if current_user.role != UserRole.ADMIN.value:
        log_query = log_query.filter(AuditLog.user_id == current_user.user_id)

    for log in log_query.order_by(AuditLog.timestamp.desc()).limit(limit).all():
        items.append(
            ActivityItem(
                id=log.log_id,
                type=log.action,
                actor=log.user.name if log.user else "System",
                description=log.details or log.action.replace("_", " ").title(),
                timestamp=log.timestamp,
            )
        )

    msg_query = db.query(Message).filter(Message.role == MessageRole.USER.value)
    if current_user.role != UserRole.ADMIN.value:
        msg_query = msg_query.filter(Message.conversation.has(user_id=current_user.user_id))

    for msg in msg_query.order_by(Message.created_at.desc()).limit(limit).all():
        actor = msg.conversation.user.name if msg.conversation and msg.conversation.user else "Employee"
        excerpt = msg.message_text[:90] + ("..." if len(msg.message_text) > 90 else "")
        items.append(
            ActivityItem(
                id=msg.message_id,
                type="CHAT_QUERY",
                actor=actor,
                description=f"Asked: \"{excerpt}\"",
                timestamp=msg.created_at,
            )
        )

    items.sort(key=lambda item: item.timestamp, reverse=True)
    return items[:limit]


@router.get("/dashboard", response_model=DashboardAnalyticsResponse)
def get_dashboard_analytics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return KPIs, processing status breakdown, frequent topics, and recent activity."""
    settings = get_settings()

    doc_query = db.query(Document)
    if current_user.role == UserRole.ADMIN.value:
        doc_query = doc_query.filter(
            or_(
                Document.access_level.in_(
                    [AccessLevel.PUBLIC.value, AccessLevel.EMPLOYEE.value, AccessLevel.ADMIN.value]
                ),
                (Document.access_level == AccessLevel.PRIVATE.value)
                & (Document.uploaded_by == current_user.user_id),
            )
        )
    else:
        doc_query = doc_query.filter(
            or_(
                Document.access_level.in_(
                    [AccessLevel.PUBLIC.value, AccessLevel.EMPLOYEE.value]
                ),
                (Document.access_level == AccessLevel.PRIVATE.value)
                & (Document.uploaded_by == current_user.user_id),
            )
        )

    visible_docs = doc_query.all()
    breakdown = StatusBreakdown(
        indexed=sum(1 for d in visible_docs if d.processing_status == ProcessingStatus.INDEXED.value),
        processing=sum(1 for d in visible_docs if d.processing_status == ProcessingStatus.PROCESSING.value),
        pending=sum(1 for d in visible_docs if d.processing_status == ProcessingStatus.PENDING.value),
        failed=sum(1 for d in visible_docs if d.processing_status == ProcessingStatus.FAILED.value),
    )

    visible_doc_ids = [d.document_id for d in visible_docs]
    total_chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id.in_(visible_doc_ids))
        .count()
        if visible_doc_ids
        else 0
    )

    question_query = db.query(Message).filter(Message.role == MessageRole.USER.value)
    if current_user.role != UserRole.ADMIN.value:
        question_query = question_query.filter(
            Message.conversation.has(user_id=current_user.user_id)
        )
    questions = [m.message_text for m in question_query.all()]

    total_users = db.query(User).count()

    return DashboardAnalyticsResponse(
        total_documents=len(visible_docs),
        indexed_documents=breakdown.indexed,
        total_chunks=total_chunks,
        total_questions=len(questions),
        total_users=total_users,
        status_breakdown=breakdown,
        frequent_topics=_extract_topics(questions),
        recent_activity=_build_activity_items(db, current_user, limit=10),
        ai_mode="demo" if settings.is_demo_mode else "live",
        llm_provider=settings.resolved_llm_provider,
        embedding_provider=settings.resolved_embedding_provider,
    )


@router.get("/activity", response_model=List[ActivityItem])
def get_activity_feed(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return recent document and chat activity visible to the authenticated user."""
    return _build_activity_items(db, current_user, limit=25)
