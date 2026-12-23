"""Agent 2: Hotel Research Agent using Tavily Search API + Groq synthesis."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.schemas import HotelResearchOutput, TravelRequest
from app.services.groq_service import groq_service
from app.services.tavily_service import tavily_service
from app.workflow.state import TripMateState


def hotel_research_agent(state: TripMateState) -> dict[str, Any]:
    """Search and recommend affordable & premium accommodations."""
    req = TravelRequest.model_validate(state["request"])
    budget_tight = bool(state.get("budget_tight", False))

    # If the conditional workflow flagged a tight budget after flight research,
    # prioritize affordable stays while still displaying mid-range & premium options.
    effective_pref = req.accommodation_preference
    if budget_tight and effective_pref not in ("hostel", "budget", "affordable"):
        effective_pref = "budget"

    output: HotelResearchOutput = tavily_service.search_hotels(
        destination=req.destination,
        accommodation_preference=effective_pref,
        nights=req.nights,
        travelers=req.travelers,
        budget_inr=req.budget_inr,
    )

    warnings: list[str] = []
    if output.data_source == "mock":
        warnings.append(
            "Hotel listings are from the clearly-labelled mock catalogue "
            "(Tavily Search API key missing or returned no results)."
        )

    if groq_service.is_available and output.hotels:
        hotel_lines = "\n".join(
            f"- {h.name} ({h.tier}) at {h.location}: ~₹{h.estimated_price_per_night_inr:,.0f}/night"
            for h in output.hotels[:5]
        )
        llm_summary = groq_service.invoke_text(
            system_prompt=(
                "You are the Hotel Research Agent inside TripMate AI. "
                "Write a concise 2-sentence recommendation explaining which stay suits "
                "the user best based on budget, preferences, and group type. "
                "Do not invent hotel names or prices."
            ),
            user_prompt=(
                f"Destination: {req.destination}, nights: {req.nights}, travelers: {req.travelers}, "
                f"budget: ₹{req.budget_inr:,.0f}, accommodation preference: {effective_pref}, "
                f"tight budget mode: {budget_tight}.\nHotels:\n{hotel_lines}"
            ),
        )
        if llm_summary:
            output.summary = llm_summary

    return {
        "hotel_research": output.model_dump(mode="json"),
        "agent_sources": {"hotel_agent": output.data_source},
        "warnings": warnings,
        "conversation_history": [
            {
                "role": "hotel_agent",
                "content": output.summary,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }
