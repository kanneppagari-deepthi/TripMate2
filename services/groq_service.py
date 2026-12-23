"""Reusable Groq LLM service using LangChain with safe error/rate-limit handling."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional, Type, TypeVar

# pyrefly: ignore[missing-import]
from pydantic import BaseModel

from app.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_groq import ChatGroq

    LANGCHAIN_GROQ_AVAILABLE = True
except ImportError:  # pragma: no cover
    HumanMessage = None  # type: ignore[assignment]
    SystemMessage = None  # type: ignore[assignment]
    ChatGroq = None  # type: ignore[assignment]
    LANGCHAIN_GROQ_AVAILABLE = False


class GroqService:
    """Wrapper around LangChain ChatGroq with structured JSON extraction."""

    def __init__(self) -> None:
        self._client: Optional[Any] = None

    @property
    def is_available(self) -> bool:
        settings = get_settings()
        return LANGCHAIN_GROQ_AVAILABLE and settings.groq_configured

    def get_llm(self) -> Optional[Any]:
        """Return configured ChatGroq client or None if unavailable."""
        if not self.is_available:
            return None
        if self._client is None:
            settings = get_settings()
            self._client = ChatGroq(
                api_key=settings.groq_api_key,
                model=settings.groq_model,
                temperature=settings.groq_temperature,
                max_retries=settings.groq_max_retries,
                timeout=35.0,
            )
        return self._client

    def reset(self) -> None:
        """Reset cached client (useful after config changes or tests)."""
        self._client = None

    def invoke_text(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        """Invoke Groq LLM for plain text response; returns None on error/unavailable."""
        llm = self.get_llm()
        if llm is None:
            return None
        try:
            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            content = getattr(response, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Groq LLM call failed (%s). Falling back.", type(exc).__name__)
            return None

    def invoke_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Type[T],
    ) -> Optional[T]:
        """Invoke Groq LLM and validate the JSON response against a Pydantic schema."""
        llm = self.get_llm()
        if llm is None:
            return None
        strict_system = (
            f"{system_prompt}\n\n"
            "CRITICAL: Respond with ONLY valid JSON matching the requested structure. "
            "Do not include markdown code fences, commentary, or trailing text."
        )
        raw_text = self.invoke_text(strict_system, user_prompt)
        if not raw_text:
            return None
        parsed = _extract_json(raw_text)
        if parsed is None:
            logger.warning("Groq returned non-JSON payload for %s.", schema.__name__)
            return None
        try:
            return schema.model_validate(parsed)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Groq JSON failed schema validation for %s (%s).",
                schema.__name__,
                type(exc).__name__,
            )
            return None


def _extract_json(text: str) -> Optional[dict[str, Any]]:
    """Safely parse raw JSON or JSON enclosed in markdown fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


groq_service = GroqService()
