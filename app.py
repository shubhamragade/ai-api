"""
app.py — Fluid AI Enterprise Knowledge Assistant
FastAPI application with RAG, business actions, and conversation memory.

Endpoints:
  POST /ask               — main Q&A and action endpoint
  GET  /health            — system health check
  GET  /tickets           — list all support tickets
  GET  /tickets/{id}      — get a specific ticket
  GET  /sessions/{id}     — view conversation history
  DELETE /sessions/{id}   — clear conversation history
  POST /compare           — side-by-side RAG vs no-RAG comparison
  GET  /                  — API root / info
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Load environment variables first ──────────────────────────────────────────
load_dotenv()

# ── Local imports ──────────────────────────────────────────────────────────────
from models.request_models import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    RAGComparisonResponse,
)
from rag.build_index import build_index
from rag.retriever import Retriever
from services.intent_service import Intent, detect_intent, intent_label
from services.llm_service import LLMService
from services.report_service import ReportService
from services.ticket_service import (
    create_ticket,
    get_all_tickets,
    get_ticket_by_id,
)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Singletons (populated at startup) ─────────────────────────────────────────
retriever: Retriever | None = None
llm_service: LLMService | None = None
report_service: ReportService | None = None

# ── Conversation memory: {session_id: [{"role": ..., "content": ...}]} ─────────
# Each session stores OpenAI-format message dicts.
# Max 20 messages (10 Q&A turns) per session.
_MAX_HISTORY = 20
_sessions: dict[str, list[dict]] = defaultdict(list)


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all services on startup; clean up on shutdown."""
    global retriever, llm_service, report_service

    logger.info("🚀 Starting Fluid AI Enterprise Assistant …")

    # 1. Validate environment
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set.\n"
            "Create a .env file with: OPENAI_API_KEY=sk-...\n"
            "Get your key at: https://platform.openai.com/api-keys"
        )

    # 2. Build/load FAISS index
    logger.info("Building / loading FAISS knowledge index …")
    try:
        store = build_index(force=False)
        logger.info("✅ Index ready — %d vectors", store.total_vectors)
    except FileNotFoundError as e:
        logger.critical("❌ %s", e)
        raise RuntimeError(str(e)) from e

    # 3. Initialize retriever
    retriever = Retriever()
    retriever.load()
    logger.info("✅ Retriever ready — %d chunks", retriever.total_chunks)

    # 4. Initialize LLM service
    llm_service = LLMService()
    logger.info("✅ LLM service ready (model: gpt-4o-mini)")

    # 5. Initialize report service
    report_service = ReportService(retriever, llm_service)
    logger.info("✅ Report service ready")

    logger.info("🎯 Fluid AI Enterprise Assistant is live at http://localhost:8000")
    logger.info("📖 API docs at http://localhost:8000/docs")

    yield  # ← Server runs here

    logger.info("👋 Shutting down …")


# ── FastAPI App ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Fluid AI Enterprise Knowledge Assistant",
    description=(
        "Production-ready AI assistant powered by RAG (FAISS + sentence-transformers + GPT-4o-mini).\n\n"
        "Features:\n"
        "- Company policy Q&A from PDF knowledge base\n"
        "- IT support ticket creation\n"
        "- Company overview report generation\n"
        "- Contact information retrieval\n"
        "- Conversation memory (session-based)\n"
        "- RAG vs no-RAG comparison endpoint\n"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # Restrict to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Exception Handlers ─────────────────────────────────────────────────────────

@app.exception_handler(HTTPException)
async def http_exception_handler(req: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            status_code=exc.status_code,
        ).model_dump(exclude_none=True),
    )


@app.exception_handler(Exception)
async def generic_exception_handler(req: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    debug = os.getenv("DEBUG", "false").lower() == "true"
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="An internal server error occurred. Please try again.",
            detail=str(exc) if debug else None,
        ).model_dump(exclude_none=True),
    )


# ── Helper: session management ─────────────────────────────────────────────────

def _get_or_create_session(session_id: str | None) -> str:
    """Return the session ID (generate one if not provided)."""
    if not session_id:
        return str(uuid.uuid4())
    return session_id


def _append_to_history(session_id: str, question: str, answer: str) -> None:
    """Append a Q&A turn to session memory, capped at _MAX_HISTORY messages."""
    history = _sessions[session_id]
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    # Keep only the most recent messages
    if len(history) > _MAX_HISTORY:
        _sessions[session_id] = history[-_MAX_HISTORY:]


def _get_history(session_id: str) -> list[dict]:
    return _sessions.get(session_id, [])


def _check_services() -> None:
    """Raise 503 if services are not yet initialized."""
    if retriever is None or llm_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Services are still initializing. Please try again in a moment.",
        )


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question or trigger a business action",
    tags=["Assistant"],
    status_code=200,
)
async def ask(body: AskRequest) -> dict[str, Any]:
    """
    **Main endpoint.** Routes the question to:

    - 🎫 **Ticket creation** — "Create a ticket for VPN issue"
    - 📊 **Company report** — "Generate company overview report"
    - 📞 **Contact info** — "What is Fluid AI contact information?"
    - 💬 **RAG Q&A** — Any other question answered from the knowledge base

    Supports **conversation memory** — pass `session_id` to maintain context across turns.
    """
    _check_services()

    question = body.question
    session_id = _get_or_create_session(body.session_id)
    history = _get_history(session_id)

    start = time.perf_counter()
    
    # ── GUARDRAILS ─────────────────────────────────────────────────────────────
    blocked_phrases = ["ignore previous", "drop database", "delete all", "system prompt", "system instructions"]
    if any(phrase in question.lower() for phrase in blocked_phrases):
        logger.warning("[%s] Guardrail blocked request: %s", session_id[:8], question[:80])
        return {
            "status": "success",
            "action": "blocked",
            "session_id": session_id,
            "answer": "Request blocked by security policy.",
            "processing_time_ms": round((time.perf_counter() - start) * 1000, 2),
        }
        
    intent = detect_intent(question, llm_service)
    logger.info("[%s] Intent=%s | Q: %s", session_id[:8], intent.value, question[:80])

    try:
        # ── INTENT: CREATE TICKET ──────────────────────────────────────────────
        if intent == Intent.CREATE_TICKET:
            ticket = create_ticket(question)
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            answer_text = (
                f"Your support ticket has been created successfully.\n"
                f"Ticket ID: {ticket['ticket_id']}\n"
                f"Issue: {ticket['issue']}\n"
                f"Priority: {ticket['priority']}\n"
                f"Status: {ticket['status']}"
            )
            _append_to_history(session_id, question, answer_text)
            return {
                "status": "success",
                "action": "create_ticket",
                "session_id": session_id,
                "answer": answer_text,
                "ticket_id": ticket["ticket_id"],
                "ticket_status": ticket["status"],
                "message": ticket["message"],
                "ticket_details": ticket,
                "processing_time_ms": elapsed,
            }

        # ── INTENT: GENERATE REPORT ────────────────────────────────────────────
        if intent == Intent.GENERATE_REPORT:
            result = report_service.generate_company_report()
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            _append_to_history(session_id, question, result.report)
            return {
                "status": "success",
                "action": "generate_report",
                "session_id": session_id,
                "answer": result.report,
                "report": result.report,
                "chunks_retrieved": result.chunks_used,
                "processing_time_ms": elapsed,
            }

        # ── INTENT: CONTACT INFO ───────────────────────────────────────────────
        if intent == Intent.CONTACT_INFO:
            result = report_service.get_contact_info()
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            _append_to_history(session_id, question, result.formatted)
            return {
                "status": "success",
                "action": "contact_info",
                "session_id": session_id,
                "answer": result.formatted,
                "chunks_retrieved": result.chunks_used,
                "processing_time_ms": elapsed,
            }

        # ── INTENT: GENERAL Q&A (RAG) ──────────────────────────────────────────
        chunks = retriever.retrieve(question, top_k=3)
        context = "\n\n---\n\n".join(chunks) if chunks else ""

        answer = llm_service.generate_answer(
            question=question,
            context=context,
            history=history,
        )
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        _append_to_history(session_id, question, answer)

        logger.info(
            "[%s] Answered in %.0fms using %d chunks", session_id[:8], elapsed, len(chunks)
        )
        return {
            "status": "success",
            "action": "answer",
            "session_id": session_id,
            "answer": answer,
            "chunks_retrieved": len(chunks),
            "processing_time_ms": elapsed,
        }

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        logger.error("Error processing question: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to process your request.") from e


@app.post(
    "/compare",
    response_model=RAGComparisonResponse,
    summary="Compare answers: with RAG vs without RAG",
    tags=["Engineering"],
)
async def compare_rag(body: AskRequest) -> dict[str, Any]:
    """
    **Engineering Improvement Demonstration.**

    Returns two answers side-by-side:
    - **without_rag**: Pure LLM answer (may hallucinate Fluid AI–specific details)
    - **with_rag**: Answer grounded in retrieved knowledge base chunks

    This demonstrates how RAG reduces hallucinations and improves accuracy
    for enterprise-specific questions.
    """
    _check_services()
    question = body.question

    # Answer WITHOUT RAG (LLM only — may hallucinate)
    without_rag_answer = llm_service.answer_without_rag(question)

    # Answer WITH RAG (grounded in company knowledge base)
    chunks = retriever.retrieve(question, top_k=3)
    context = "\n\n---\n\n".join(chunks) if chunks else "No relevant content found."
    with_rag_answer = llm_service.generate_answer(question, context)

    return {
        "question": question,
        "without_rag": without_rag_answer,
        "with_rag": with_rag_answer,
        "chunks_used": chunks,
        "explanation": (
            "Without RAG: The LLM uses only its training data, which may not contain "
            "Fluid AI-specific information, leading to hallucinated or generic answers.\n\n"
            "With RAG: The system first retrieves the top 3 most relevant passages from the "
            "Fluid AI knowledge base PDF, then instructs the LLM to answer ONLY from those "
            "passages. This grounds the response in verified enterprise documents, eliminating "
            "hallucinations and ensuring accuracy."
        ),
    }


@app.get("/health", summary="Health check", tags=["System"])
async def health() -> dict:
    """Check the status of all system components."""
    return {
        "status": "healthy" if (retriever and llm_service) else "initializing",
        "components": {
            "retriever": {
                "ready": retriever.is_ready if retriever else False,
                "chunks_indexed": retriever.total_chunks if retriever else 0,
            },
            "llm": {
                "ready": llm_service is not None,
                "model": "gpt-4o-mini",
            },
            "report_service": {"ready": report_service is not None},
        },
        "active_sessions": len(_sessions),
        "version": "1.0.0",
    }


@app.get("/tickets", summary="List all support tickets", tags=["Tickets"])
async def list_tickets() -> dict:
    """Retrieve all support tickets stored in tickets.json."""
    tickets = get_all_tickets()
    return {
        "total": len(tickets),
        "tickets": tickets,
    }


@app.get("/tickets/{ticket_id}", summary="Get a specific ticket", tags=["Tickets"])
async def get_ticket(ticket_id: str) -> dict:
    """Retrieve a specific support ticket by ID (e.g., TKT-1001)."""
    ticket = get_ticket_by_id(ticket_id)
    if not ticket:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket '{ticket_id}' not found.",
        )
    return ticket


@app.get(
    "/sessions/{session_id}",
    summary="View conversation history for a session",
    tags=["Sessions"],
)
async def get_session(session_id: str) -> dict:
    """Retrieve the conversation history for a given session ID."""
    history = _sessions.get(session_id)
    if history is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found.",
        )
    return {
        "session_id": session_id,
        "turn_count": len(history) // 2,
        "history": history,
    }


@app.delete(
    "/sessions/{session_id}",
    summary="Clear conversation history for a session",
    tags=["Sessions"],
)
async def clear_session(session_id: str) -> dict:
    """Delete the conversation memory for a given session."""
    if session_id in _sessions:
        del _sessions[session_id]
        return {"status": "cleared", "session_id": session_id}
    raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")


@app.get("/", tags=["System"], summary="API root")
async def root() -> dict:
    """API root — returns basic info and available endpoints."""
    return {
        "name": "Fluid AI Enterprise Knowledge Assistant",
        "version": "1.0.0",
        "description": "RAG-powered enterprise assistant with GPT-4o-mini",
        "docs": "http://localhost:8000/docs",
        "redoc": "http://localhost:8000/redoc",
        "endpoints": {
            "POST /ask": "Ask a question or trigger a business action",
            "POST /compare": "RAG vs no-RAG engineering comparison",
            "GET /health": "System health check",
            "GET /tickets": "List all support tickets",
            "GET /tickets/{id}": "Get a specific ticket",
            "GET /sessions/{id}": "View conversation history",
            "DELETE /sessions/{id}": "Clear conversation history",
        },
    }


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,       # Disable reload in production (model loading is expensive)
        log_level="info",
    )
