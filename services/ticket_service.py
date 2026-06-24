"""
services/ticket_service.py
Support ticket creation and retrieval with persistent JSON storage.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

TICKETS_FILE = Path(__file__).parent.parent / "data" / "tickets.json"

# Phrases stripped when extracting the issue summary
_STRIP_PREFIXES = [
    r"please\s+",
    r"can\s+you\s+(please\s+)?",
    r"could\s+you\s+(please\s+)?",
    r"i\s+need\s+(to\s+)?",
    r"i\s+want\s+(to\s+)?",
    r"help\s+me\s+(with\s+)?",
    r"create\s+a\s+(support\s+)?ticket\s+(for\s+)?",
    r"open\s+a\s+(support\s+)?ticket\s+(for\s+)?",
    r"raise\s+a\s+(support\s+)?ticket\s+(for\s+)?",
    r"log\s+a\s+(support\s+)?ticket\s+(for\s+)?",
    r"submit\s+a\s+(support\s+)?ticket\s+(for\s+)?",
    r"file\s+a\s+(support\s+)?ticket\s+(for\s+)?",
]
_COMPILED_PREFIXES = [re.compile(p, re.IGNORECASE) for p in _STRIP_PREFIXES]


# ── Storage helpers ────────────────────────────────────────────────────────────

def _load_tickets() -> list[dict]:
    """Load tickets from JSON file; returns [] on missing/corrupt file."""
    try:
        if TICKETS_FILE.exists():
            with open(TICKETS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Could not read tickets.json: %s", e)
    return []


def _save_tickets(tickets: list[dict]) -> None:
    """Write tickets to JSON file (atomic via temp-file rename)."""
    tmp = TICKETS_FILE.with_suffix(".tmp")
    try:
        TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(tickets, f, indent=2, ensure_ascii=False)
        tmp.replace(TICKETS_FILE)
    except OSError as e:
        logger.error("Failed to save tickets.json: %s", e)
        raise


def _next_ticket_id(tickets: list[dict]) -> str:
    """Generate the next sequential TKT-XXXX ID."""
    if not tickets:
        return "TKT-1001"
    nums = [
        int(t["ticket_id"].split("-")[1])
        for t in tickets
        if re.fullmatch(r"TKT-\d+", t.get("ticket_id", ""))
    ]
    return f"TKT-{(max(nums) + 1) if nums else 1001}"


def _extract_issue(question: str) -> str:
    """Strip action verbs/phrases to surface the core issue."""
    cleaned = question.strip().rstrip("?!.")
    for pattern in _COMPILED_PREFIXES:
        cleaned = pattern.sub("", cleaned, count=1).strip()
    return (cleaned[:150].capitalize()) if cleaned else question.strip()[:150]


def _infer_priority(question: str) -> str:
    """Heuristic priority from question keywords."""
    q = question.lower()
    if any(k in q for k in ["urgent", "critical", "emergency", "down", "outage", "production", "asap"]):
        return "HIGH"
    if any(k in q for k in ["vpn", "password", "locked", "access", "login", "email", "cannot"]):
        return "MEDIUM"
    return "LOW"


# ── Public API ─────────────────────────────────────────────────────────────────

def create_ticket(question: str) -> dict:
    """
    Create and persist a support ticket.

    Returns:
        {
            "ticket_id":   "TKT-1001",
            "status":      "OPEN",
            "message":     "Ticket created successfully",
            "issue":       "Enterprise demo request",
            "priority":    "LOW",
            "created_at":  "2025-01-15T10:30:00Z"
        }
    """
    issue = _extract_issue(question)
    priority = _infer_priority(question)

    tickets = _load_tickets()
    ticket_id = _next_ticket_id(tickets)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    ticket = {
        "ticket_id": ticket_id,
        "status": "OPEN",
        "issue": issue,
        "original_question": question,
        "priority": priority,
        "created_at": now,
        "updated_at": now,
    }
    tickets.append(ticket)
    _save_tickets(tickets)

    logger.info("Ticket created: %s — %s [%s]", ticket_id, issue, priority)

    return {
        "ticket_id": ticket_id,
        "status": "OPEN",
        "message": "Ticket created successfully",
        "issue": issue,
        "priority": priority,
        "created_at": now,
    }


def get_all_tickets() -> list[dict]:
    """Return all stored support tickets."""
    return _load_tickets()


def get_ticket_by_id(ticket_id: str) -> dict | None:
    """Find a ticket by its ID; returns None if not found."""
    return next(
        (t for t in _load_tickets() if t.get("ticket_id") == ticket_id),
        None,
    )
