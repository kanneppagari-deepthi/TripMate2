"""Agent 1: Flight Research Agent using AviationStack API + Groq summary enrichment."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.schemas import FlightResearchOutput, TravelRequest
from app.services.aviation_service import aviation_service
from app.services.groq_service import groq_service
from app.workflow.state import TripMateState


def flight_research_agent(state: TripMateState) -> dict[str, Any]:
    """Retrieve and analyze flights for the requested route and budget."""
    req = TravelRequest.model_validate(state["request"])

    output: FlightResearchOutput = aviation_service.search_flights(
        origin=req.origin,
        destination=req.destination,
        departure_date=req.departure_date,
        travelers=req.travelers,
        budget_inr=req.budget_inr,
    )

    warnings: list[str] = []
    if output.data_source == "mock":
        warnings.append(
            "Flight data is generated using the clearly-labelled mock adapter "
            "(AviationStack API key missing or returned no schedules)."
        )

    # Optional Groq LLM enrichment for a crisp, helpful flight insight
    if groq_service.is_available and output.flights:
        flights_preview = "\n".join(
            f"- {f.airline} ({f.flight_number}): {f.departure_iata} {f.departure_time} -> "
            f"{f.arrival_iata} {f.arrival_time}, ~₹{f.estimated_price_per_person_inr:,.0f}/person"
            for f in output.flights[:4]
        )
        llm_summary = groq_service.invoke_text(
            system_prompt=(
                "You are the Flight Research Agent inside TripMate AI. "
                "Write a concise 2-sentence travel tip analyzing the flight options "
                "for the user's INR budget. Do not invent flight numbers or prices."
            ),
            user_prompt=(
                f"Route: {req.origin} to {req.destination}, {req.travelers} traveler(s), "
                f"total budget ₹{req.budget_inr:,.0f}, duration {req.duration_days} days.\n"
                f"Options:\n{flights_preview}"
            ),
        )
        if llm_summary:
            output.summary = llm_summary

    budget_tight = output.estimated_round_trip_total_inr > (req.budget_inr * 0.50)
    if budget_tight:
        warnings.append(
            f"Estimated round-trip flights (₹{output.estimated_round_trip_total_inr:,.0f}) "
            f"exceed 50% of your total budget (₹{req.budget_inr:,.0f}). "
            "Switching hotel recommendation mode toward budget-friendly stays."
        )

    return {
        "flight_research": output.model_dump(mode="json"),
        "budget_tight": budget_tight,
        "agent_sources": {"flight_agent": output.data_source},
        "warnings": warnings,
        "conversation_history": [
            {
                "role": "flight_agent",
                "content": output.summary,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }
