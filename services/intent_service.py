"""
services/intent_service.py
Intent detection for the Fluid AI Enterprise Assistant.

Supported intents:
  - CREATE_TICKET   → user wants to open a support ticket
  - GENERATE_REPORT → user wants a company overview / report
  - CONTACT_INFO    → user wants contact details
  - GENERAL_QA      → default: RAG-powered Q&A
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from services.llm_service import LLMService

logger = logging.getLogger(__name__)


class Intent(str, Enum):
    CREATE_TICKET = "create_ticket"
    GENERATE_REPORT = "generate_report"
    CONTACT_INFO = "contact_info"
    GENERAL_QA = "general_qa"


# ── Public API ─────────────────────────────────────────────────────────────────

def detect_intent(question: str, llm_service: LLMService) -> Intent:
    """
    Classify the user's question into one of four intent categories using the LLM.

    Args:
        question: The raw user question string.
        llm_service: The LLM service instance.

    Returns:
        An Intent enum value.
    """
    try:
        intent_str = llm_service.classify_intent(question).lower()
        # Clean up any potential markdown or quotes
        intent_str = intent_str.strip().strip("`").strip('"').strip("'")
        
        try:
            return Intent(intent_str)
        except ValueError:
            logger.warning("Unknown intent '%s' from LLM. Falling back to GENERAL_QA.", intent_str)
            return Intent.GENERAL_QA
    except Exception as e:
        logger.error("Error during LLM intent detection: %s. Falling back to GENERAL_QA.", e)
        return Intent.GENERAL_QA


def intent_label(intent: Intent) -> str:
    """Human-readable action label for responses."""
    return {
        Intent.CREATE_TICKET: "create_ticket",
        Intent.GENERATE_REPORT: "generate_report",
        Intent.CONTACT_INFO: "contact_info",
        Intent.GENERAL_QA: "answer",
    }[intent]
