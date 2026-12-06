"""Pydantic request and response schemas for API validation."""

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, EmailStr, Field


# --- Auth ---
class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)


class UserResponse(BaseModel):
    user_id: str
    name: str
    email: EmailStr
    role: str
    created_at: datetime

    model_config = {"from_attributes": True}


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class UpdateUserRoleRequest(BaseModel):
    role: Literal["admin", "employee"]


# --- Documents ---
class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size: int
    uploaded_by: str
    uploader_name: Optional[str] = None
    access_level: str
    processing_status: str
    error_message: Optional[str] = None
    page_count: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentDetailResponse(DocumentResponse):
    sample_chunks: List[str] = []


# --- Chat & Citations ---
class Citation(BaseModel):
    document_id: str
    filename: str
    page_number: int
    score: float
    snippet: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    conversation_id: Optional[str] = None


class MessageResponse(BaseModel):
    message_id: str
    conversation_id: str
    role: str
    message_text: str
    citations: List[Citation] = []
    mode: str = "live"
    user_feedback: Optional[int] = None
    created_at: datetime


class ChatResponse(BaseModel):
    conversation_id: str
    user_message: MessageResponse
    assistant_message: MessageResponse
    mode: str
    provider: str
    notice: Optional[str] = None


class ConversationSummaryResponse(BaseModel):
    conversation_id: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationDetailResponse(BaseModel):
    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[MessageResponse]


# --- Feedback ---
class FeedbackCreateRequest(BaseModel):
    message_id: str
    rating: Literal[1, -1]
    comments: Optional[str] = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    feedback_id: str
    message_id: str
    user_id: str
    user_name: Optional[str] = None
    message_excerpt: Optional[str] = None
    rating: int
    comments: Optional[str] = None
    created_at: datetime


# --- Analytics & Admin ---
class StatusBreakdown(BaseModel):
    indexed: int = 0
    processing: int = 0
    pending: int = 0
    failed: int = 0


class TopicCount(BaseModel):
    topic: str
    count: int


class ActivityItem(BaseModel):
    id: str
    type: str
    actor: str
    description: str
    timestamp: datetime


class DashboardAnalyticsResponse(BaseModel):
    total_documents: int
    indexed_documents: int
    total_chunks: int
    total_questions: int
    total_users: int
    status_breakdown: StatusBreakdown
    frequent_topics: List[TopicCount]
    recent_activity: List[ActivityItem]
    ai_mode: str
    llm_provider: str
    embedding_provider: str


class AuditLogResponse(BaseModel):
    log_id: str
    user_id: str
    user_email: Optional[str] = None
    action: str
    details: Optional[str] = None
    timestamp: datetime
