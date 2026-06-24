"""
services/llm_service.py
OpenAI GPT-4o-mini service for the Fluid AI Enterprise Assistant.

Responsibilities:
  - Grounded Q&A with retrieved context
  - Report generation
  - Contact info extraction
  - Conversation history (multi-turn)
  - Raw prompt execution (for specialised tasks)
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from openai import OpenAI, OpenAIError

logger = logging.getLogger(__name__)

# ── Prompt Templates ───────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are the Fluid AI Enterprise Knowledge Assistant — a professional, \
accurate, and helpful AI assistant for Fluid AI employees and clients.

Your strict rules:
1. Answer ONLY using the retrieved context provided in each message.
2. If the context does not contain enough information, respond exactly:
   "Information not found in enterprise knowledge base."
3. Do NOT hallucinate, invent facts, or use external knowledge.
4. Be concise, professional, and well-structured.
5. Use bullet points or numbered lists when listing multiple items.
6. Always maintain the context of the conversation history when answering follow-up questions."""

_REPORT_SYSTEM_PROMPT = """You are a professional business analyst generating a structured \
company overview report for Fluid AI.

Using ONLY the provided company knowledge base content, generate a comprehensive report \
with the following sections:

## 1. Company Overview
## 2. Founders & Leadership
## 3. Industries Served
## 4. Supported Deployment Models
## 5. Customer Count & Notable Clients
## 6. Key Products & Solutions

For any section where information is unavailable in the context, write:
"[Information not available in knowledge base]"

Do NOT invent or assume any details."""

_CONTACT_SYSTEM_PROMPT = """You are a helpful enterprise assistant. Extract and present \
Fluid AI's contact information from the provided context.

Present the information in this exact format:
📍 Address: [address or "Not found"]
📞 Phone: [phone or "Not found"]
📧 Email: [email or "Not found"]
🌐 Website: [website or "Not found"]
🔗 Demo Link: [demo booking link or "Not found"]

If any field is not in the context, write "Not found in knowledge base".
Do NOT invent contact details."""

_INTENT_SYSTEM_PROMPT = """You are an intent classification assistant.
Classify the user's question into EXACTLY ONE of the following four intents.
Return ONLY the intent string and nothing else.

Intents:
- create_ticket : user wants to open a support ticket, report a bug, or needs technical support
- generate_report : user wants a company overview or business report
- contact_info : user wants contact details, phone, email, or a demo link
- general_qa : default intent for any other general questions or knowledge base inquiries"""


class LLMService:
    """
    GPT-4o-mini–powered service for all text generation tasks.
    """

    MODEL = "gpt-4o-mini"
    MAX_TOKENS = 1024
    TEMPERATURE = 0.2         # Low temperature for factual accuracy
    HISTORY_WINDOW = 8        # Keep last N messages (= 4 Q&A pairs) for context

    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Add it to your .env file.\n"
                "Get a key at: https://platform.openai.com/api-keys"
            )
        self.client = OpenAI(api_key=api_key)
        logger.info("LLMService initialized with model: %s", self.MODEL)

    # ── Core generation ────────────────────────────────────────────────────────

    def _chat(
        self,
        system: str,
        user_message: str,
        history: Optional[list[dict]] = None,
        max_tokens: int = MAX_TOKENS,
        temperature: float = TEMPERATURE,
    ) -> str:
        """
        Low-level chat completion call.

        Args:
            system: System prompt string.
            user_message: The final user message to append.
            history: Prior conversation turns as OpenAI message dicts.
            max_tokens: Max completion tokens.
            temperature: Sampling temperature.

        Returns:
            The assistant's reply text.
        """
        messages: list[dict] = [{"role": "system", "content": system}]

        if history:
            # Trim to the last HISTORY_WINDOW messages
            messages.extend(history[-self.HISTORY_WINDOW :])

        messages.append({"role": "user", "content": user_message})

        try:
            response = self.client.chat.completions.create(
                model=self.MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()

        except OpenAIError as e:
            logger.error("OpenAI API error: %s", e)
            raise RuntimeError(f"LLM call failed: {e}") from e

    # ── Public Methods ─────────────────────────────────────────────────────────

    def generate_answer(
        self,
        question: str,
        context: str,
        history: Optional[list[dict]] = None,
    ) -> str:
        """
        Answer a question grounded strictly in the retrieved context.

        Args:
            question: User's question.
            context: Concatenated retrieved chunks from FAISS.
            history: Prior conversation messages for follow-up support.

        Returns:
            Grounded answer string.
        """
        user_message = (
            f"Retrieved Context from Fluid AI Knowledge Base:\n"
            f"{'=' * 60}\n"
            f"{context}\n"
            f"{'=' * 60}\n\n"
            f"Question: {question}"
        )
        return self._chat(_SYSTEM_PROMPT, user_message, history=history)

    def generate_report(self, context: str) -> str:
        """
        Generate a structured company overview report from retrieved content.

        Args:
            context: Concatenated knowledge base chunks about the company.

        Returns:
            Formatted markdown report string.
        """
        user_message = (
            f"Company Knowledge Base Content:\n"
            f"{'=' * 60}\n"
            f"{context}\n"
            f"{'=' * 60}\n\n"
            "Generate the complete company overview report now."
        )
        return self._chat(
            _REPORT_SYSTEM_PROMPT,
            user_message,
            max_tokens=2048,
            temperature=0.1,
        )

    def extract_contact_info(self, context: str) -> str:
        """
        Extract and format Fluid AI contact details from retrieved context.

        Args:
            context: Retrieved chunks likely containing contact information.

        Returns:
            Formatted contact information string.
        """
        user_message = (
            f"Knowledge Base Content:\n"
            f"{'=' * 60}\n"
            f"{context}\n"
            f"{'=' * 60}\n\n"
            "Extract and present Fluid AI's contact information."
        )
        return self._chat(
            _CONTACT_SYSTEM_PROMPT,
            user_message,
            max_tokens=512,
            temperature=0.0,
        )

    def generate_raw(self, prompt: str) -> str:
        """
        Execute a raw prompt without a system prompt (for custom use cases).

        Args:
            prompt: Full prompt string.

        Returns:
            Model response text.
        """
        return self._chat(
            "You are a helpful assistant. Answer accurately and concisely.",
            prompt,
        )

    def answer_without_rag(self, question: str) -> str:
        """
        Answer a question using ONLY the LLM's built-in knowledge (no RAG).
        Used for the engineering comparison endpoint to demonstrate hallucination risk.

        Args:
            question: User's question.

        Returns:
            Answer that may contain hallucinations (no grounding).
        """
        return self._chat(
            (
                "You are a general AI assistant. Answer the user's question "
                "using your general knowledge. Be concise."
            ),
            question,
            temperature=0.7,
        )

    def classify_intent(self, question: str) -> str:
        """
        Classify the intent of the user's question.

        Args:
            question: User's question.

        Returns:
            The intent string.
        """
        return self._chat(
            _INTENT_SYSTEM_PROMPT,
            f"Question: {question}",
            temperature=0.0,
            max_tokens=10,
        ).strip()
