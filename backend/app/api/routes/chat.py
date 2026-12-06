"""Chat endpoints: RAG Q&A, SSE streaming, conversation history, deletion, and feedback."""

import json
from datetime import datetime, timezone
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import (
    Conversation,
    Feedback,
    Message,
    MessageRole,
    User,
)
from app.rag.pipeline import get_rag_pipeline
from app.schemas.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    ConversationDetailResponse,
    ConversationSummaryResponse,
    FeedbackCreateRequest,
    FeedbackResponse,
    MessageResponse,
)

router = APIRouter(prefix="/api/chat", tags=["Chat"])


def _parse_citations(raw_json: str | None) -> List[Citation]:
    if not raw_json:
        return []
    try:
        items = json.loads(raw_json)
        return [Citation(**item) for item in items]
    except Exception:
        return []


def _to_message_response(msg: Message, user_id: str, db: Session) -> MessageResponse:
    fb = (
        db.query(Feedback)
        .filter(Feedback.message_id == msg.message_id, Feedback.user_id == user_id)
        .first()
    )
    return MessageResponse(
        message_id=msg.message_id,
        conversation_id=msg.conversation_id,
        role=msg.role,
        message_text=msg.message_text,
        citations=_parse_citations(msg.citations_json),
        mode=msg.mode,
        user_feedback=fb.rating if fb else None,
        created_at=msg.created_at,
    )


def _get_or_create_conversation(
    db: Session, user: User, conversation_id: str | None, first_question: str
) -> Conversation:
    if conversation_id:
        conv = (
            db.query(Conversation)
            .filter(
                Conversation.conversation_id == conversation_id,
                Conversation.user_id == user.user_id,
            )
            .first()
        )
        if not conv:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )
        return conv

    title = first_question.strip()[:72]
    if len(first_question.strip()) > 72:
        title += "..."
    conv = Conversation(user_id=user.user_id, title=title or "New Policy Query")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


@router.post("", response_model=ChatResponse)
def ask_question(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Submit a question to the Enterprise RAG pipeline and persist conversation turns."""
    settings = get_settings()
    conv = _get_or_create_conversation(
        db=db,
        user=current_user,
        conversation_id=payload.conversation_id,
        first_question=payload.question,
    )

    prior_messages = (
        db.query(Message)
        .filter(Message.conversation_id == conv.conversation_id)
        .order_by(Message.created_at.asc())
        .all()
    )
    history_pairs = [(m.role, m.message_text) for m in prior_messages]

    user_msg = Message(
        conversation_id=conv.conversation_id,
        role=MessageRole.USER.value,
        message_text=payload.question.strip(),
        mode="user",
    )
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    pipeline = get_rag_pipeline(settings)
    rag_result = pipeline.answer_question(
        question=payload.question.strip(),
        user_id=current_user.user_id,
        user_role=current_user.role,
        history=history_pairs,
    )

    assistant_msg = Message(
        conversation_id=conv.conversation_id,
        role=MessageRole.ASSISTANT.value,
        message_text=rag_result.answer_text,
        citations_json=json.dumps(rag_result.citations),
        mode=rag_result.mode,
    )
    conv.updated_at = datetime.now(timezone.utc)
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    return ChatResponse(
        conversation_id=conv.conversation_id,
        user_message=_to_message_response(user_msg, current_user.user_id, db),
        assistant_message=_to_message_response(
            assistant_msg, current_user.user_id, db
        ),
        mode=rag_result.mode,
        provider=rag_result.provider,
        notice=rag_result.notice,
    )


@router.post("/stream")
async def stream_question(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Stream RAG response tokens over Server-Sent Events (SSE) and persist both turns."""
    settings = get_settings()
    conv = _get_or_create_conversation(
        db=db,
        user=current_user,
        conversation_id=payload.conversation_id,
        first_question=payload.question,
    )

    prior_messages = (
        db.query(Message)
        .filter(Message.conversation_id == conv.conversation_id)
        .order_by(Message.created_at.asc())
        .all()
    )
    history_pairs = [(m.role, m.message_text) for m in prior_messages]

    user_msg = Message(
        conversation_id=conv.conversation_id,
        role=MessageRole.USER.value,
        message_text=payload.question.strip(),
        mode="user",
    )
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    pipeline = get_rag_pipeline(settings)

    async def event_generator():
        yield f"data: {json.dumps({'type': 'meta', 'conversation_id': conv.conversation_id, 'user_message_id': user_msg.message_id})}\n\n"
        final_payload = None
        async for evt in pipeline.stream_answer(
            question=payload.question.strip(),
            user_id=current_user.user_id,
            user_role=current_user.role,
            history=history_pairs,
        ):
            if evt["event"] == "token":
                yield f"data: {json.dumps({'type': 'token', 'token': evt['data']})}\n\n"
            elif evt["event"] == "done":
                final_payload = evt

        if final_payload is not None:
            assistant_msg = Message(
                conversation_id=conv.conversation_id,
                role=MessageRole.ASSISTANT.value,
                message_text=final_payload["answer_text"],
                citations_json=json.dumps(final_payload["citations"]),
                mode=final_payload["mode"],
            )
            conv.updated_at = datetime.now(timezone.utc)
            db.add(assistant_msg)
            db.commit()
            db.refresh(assistant_msg)

            done_event = {
                "type": "done",
                "conversation_id": conv.conversation_id,
                "assistant_message": _to_message_response(
                    assistant_msg, current_user.user_id, db
                ).model_dump(mode="json"),
                "mode": final_payload["mode"],
                "provider": final_payload["provider"],
                "notice": final_payload.get("notice"),
            }
            yield f"data: {json.dumps(done_event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history", response_model=List[ConversationSummaryResponse])
def list_chat_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List the current user's conversation threads ordered by recent activity."""
    convs = (
        db.query(Conversation)
        .filter(Conversation.user_id == current_user.user_id)
        .order_by(Conversation.updated_at.desc())
        .all()
    )
    return [
        ConversationSummaryResponse(
            conversation_id=c.conversation_id,
            title=c.title,
            message_count=len(c.messages),
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in convs
    ]


@router.get("/history/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation_detail(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Load all messages and citations in a conversation belonging to the current user."""
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.conversation_id == conversation_id,
            Conversation.user_id == current_user.user_id,
        )
        .first()
    )
    if not conv:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
        )
    return ConversationDetailResponse(
        conversation_id=conv.conversation_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[
            _to_message_response(m, current_user.user_id, db) for m in conv.messages
        ],
    )


@router.delete("/history/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a conversation thread belonging to the current user."""
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.conversation_id == conversation_id,
            Conversation.user_id == current_user.user_id,
        )
        .first()
    )
    if not conv:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
        )
    db.delete(conv)
    db.commit()
    return {"status": "deleted", "conversation_id": conversation_id}


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(
    payload: FeedbackCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Submit or update thumbs-up / thumbs-down feedback for an assistant response."""
    msg = db.query(Message).filter(Message.message_id == payload.message_id).first()
    if not msg:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Message not found."
        )
    if msg.conversation.user_id != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot submit feedback on another user's conversation.",
        )

    existing = (
        db.query(Feedback)
        .filter(
            Feedback.message_id == payload.message_id,
            Feedback.user_id == current_user.user_id,
        )
        .first()
    )
    if existing:
        existing.rating = payload.rating
        existing.comments = payload.comments
        db.commit()
        db.refresh(existing)
        fb = existing
    else:
        fb = Feedback(
            message_id=payload.message_id,
            user_id=current_user.user_id,
            rating=payload.rating,
            comments=payload.comments,
        )
        db.add(fb)
        db.commit()
        db.refresh(fb)

    return FeedbackResponse(
        feedback_id=fb.feedback_id,
        message_id=fb.message_id,
        user_id=fb.user_id,
        user_name=current_user.name,
        message_excerpt=msg.message_text[:160],
        rating=fb.rating,
        comments=fb.comments,
        created_at=fb.created_at,
    )
