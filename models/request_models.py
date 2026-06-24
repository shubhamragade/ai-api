"""
models/request_models.py
Pydantic v2 request and response schemas for the Fluid AI Enterprise Assistant.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Requests ───────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="The employee's question or request.",
        examples=[
            "Who founded Fluid AI?",
            "Create a ticket for enterprise demo",
            "Generate company overview report",
            "What is Fluid AI contact information?",
        ],
    )
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "Optional session ID for conversation memory. "
            "If omitted, a new session is auto-created and returned."
        ),
        examples=["session-abc123"],
    )

    @field_validator("question", mode="before")
    @classmethod
    def question_not_empty(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("Question must be a string.")
        stripped = v.strip()
        if not stripped:
            raise ValueError(
                "Question must not be empty or contain only whitespace."
            )
        return stripped


# ── Sub-responses ──────────────────────────────────────────────────────────────

class TicketData(BaseModel):
    """Embedded ticket data in responses."""
    ticket_id: str
    status: str
    message: str
    issue: str
    priority: str
    created_at: str


class ContactInfo(BaseModel):
    """Fluid AI contact information block."""
    address: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    website: Optional[str] = None
    demo_link: Optional[str] = None
    additional: Optional[str] = None


# ── Main Response ──────────────────────────────────────────────────────────────

class AskResponse(BaseModel):
    """
    Unified response for POST /ask.
    Fields populated depend on the detected intent.
    """

    # Core fields (always present)
    status: str = Field(default="success", description="'success' or 'error'")
    action: Optional[str] = Field(
        default=None,
        description=(
            "The action performed: 'answer', 'create_ticket', "
            "'generate_report', 'contact_info'."
        ),
    )
    session_id: str = Field(..., description="Session ID for conversation continuity.")

    # Q&A / Report
    answer: Optional[str] = Field(default=None, description="LLM-generated answer.")
    report: Optional[str] = Field(default=None, description="Structured company report.")

    # Ticket
    ticket_id: Optional[str] = Field(default=None)
    ticket_status: Optional[str] = Field(default=None)
    message: Optional[str] = Field(default=None)
    ticket_details: Optional[TicketData] = Field(default=None)

    # Contact
    contact_info: Optional[ContactInfo] = Field(default=None)

    # Meta
    chunks_retrieved: Optional[int] = Field(
        default=None, description="Number of knowledge base chunks used."
    )
    processing_time_ms: Optional[float] = Field(default=None)

    model_config = {"populate_by_name": True}


# ── RAG Comparison Response ────────────────────────────────────────────────────

class RAGComparisonResponse(BaseModel):
    """Response for GET /compare — shows answer with vs without RAG."""
    question: str
    without_rag: str = Field(description="Answer using only LLM knowledge (may hallucinate).")
    with_rag: str = Field(description="Answer grounded in retrieved company documents.")
    chunks_used: list[str] = Field(description="The exact chunks retrieved from the knowledge base.")
    explanation: str = Field(
        description="Explanation of why RAG produces a better answer."
    )


# ── Error Response ─────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    """Standard error envelope."""
    status: str = "error"
    error: str
    detail: Optional[str] = None
    hint: Optional[str] = None
