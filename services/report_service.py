"""
services/report_service.py
Company report and contact information generation using RAG context.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag.retriever import Retriever
    from services.llm_service import LLMService

logger = logging.getLogger(__name__)

# ── Report queries ─────────────────────────────────────────────────────────────
# Multi-query retrieval ensures we surface all relevant sections of the PDF

_REPORT_QUERIES = [
    "Fluid AI company overview history founded",
    "Fluid AI founders CEO leadership team",
    "Fluid AI industries served customers clients",
    "Fluid AI deployment models cloud on-premise hybrid",
    "Fluid AI products solutions AI platform",
    "Fluid AI customer count enterprise clients",
]

_CONTACT_QUERIES = [
    "Fluid AI contact information address phone email",
    "Fluid AI website URL demo link booking",
    "Fluid AI headquarters office location",
    "Fluid AI sales support contact reach",
]


@dataclass
class ReportResult:
    report: str
    chunks_used: int


@dataclass
class ContactResult:
    formatted: str
    chunks_used: int


class ReportService:
    """Generates structured company reports and contact info cards via LLM + RAG."""

    def __init__(self, retriever: "Retriever", llm: "LLMService") -> None:
        self.retriever = retriever
        self.llm = llm

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _multi_retrieve(self, queries: list[str], top_k: int = 2) -> list[str]:
        """
        Run multiple retrieval queries and return deduplicated chunks.
        Each query contributes up to top_k chunks; duplicates are removed.
        """
        seen: set[str] = set()
        unique: list[str] = []

        for query in queries:
            try:
                chunks = self.retriever.retrieve(query, top_k=top_k)
                for chunk in chunks:
                    if chunk not in seen:
                        seen.add(chunk)
                        unique.append(chunk)
            except Exception as e:
                logger.warning("Retrieval failed for query '%s': %s", query, e)

        logger.debug("Multi-retrieve: %d unique chunks from %d queries", len(unique), len(queries))
        return unique

    @staticmethod
    def _build_context(chunks: list[str], max_chars: int = 8000) -> str:
        """Join chunks into a context string, truncated to max_chars."""
        context = "\n\n---\n\n".join(chunks)
        if len(context) > max_chars:
            context = context[:max_chars] + "\n\n[Context truncated for length]"
        return context

    # ── Public methods ─────────────────────────────────────────────────────────

    def generate_company_report(self) -> ReportResult:
        """
        Generate a comprehensive company overview report.

        Uses multi-query retrieval across all report-relevant topics,
        then asks the LLM to synthesise a structured markdown report.

        Returns:
            ReportResult with the formatted report and chunk count.
        """
        logger.info("Generating company report …")
        chunks = self._multi_retrieve(_REPORT_QUERIES, top_k=3)

        if not chunks:
            return ReportResult(
                report=(
                    "Unable to generate report — no relevant content found "
                    "in the Fluid AI knowledge base."
                ),
                chunks_used=0,
            )

        context = self._build_context(chunks)
        report_text = self.llm.generate_report(context)

        logger.info("Report generated using %d chunks", len(chunks))
        return ReportResult(report=report_text, chunks_used=len(chunks))

    def get_contact_info(self) -> ContactResult:
        """
        Retrieve and format Fluid AI contact information.

        Returns:
            ContactResult with formatted contact string and chunk count.
        """
        logger.info("Retrieving contact information …")
        chunks = self._multi_retrieve(_CONTACT_QUERIES, top_k=3)

        if not chunks:
            return ContactResult(
                formatted=(
                    "Contact information not found in the enterprise knowledge base.\n"
                    "Please visit the official Fluid AI website or contact your HR/IT department."
                ),
                chunks_used=0,
            )

        context = self._build_context(chunks, max_chars=3000)
        formatted = self.llm.extract_contact_info(context)

        logger.info("Contact info retrieved using %d chunks", len(chunks))
        return ContactResult(formatted=formatted, chunks_used=len(chunks))
