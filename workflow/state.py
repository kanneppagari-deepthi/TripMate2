"""Shared LangGraph state definition for TripMate AI multi-agent workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


def merge_sources(left: dict[str, str], right: dict[str, str]) -> dict[str, str]:
    """Merge per-agent data source labels."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class TripMateState(TypedDict, total=False):
    """State passed across all specialized LangGraph agent nodes."""

    thread_id: str
    request: dict[str, Any]
    natural_language_prompt: str
    follow_up_note: Optional[str]
    budget_tight: bool
    flight_research: dict[str, Any]
    hotel_research: dict[str, Any]
    itinerary: dict[str, Any]
    final_recommendation: dict[str, Any]
    agent_sources: Annotated[dict[str, str], merge_sources]
    warnings: Annotated[list[str], operator.add]
    conversation_history: Annotated[list[dict[str, str]], operator.add]
