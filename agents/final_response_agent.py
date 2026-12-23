"""Agent 4: Final Response Agent consolidating all outputs and calculating INR budget."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.schemas import (
    BudgetBreakdown,
    DataSource,
    FinalRecommendation,
    FlightResearchOutput,
    HotelResearchOutput,
    ItineraryOutput,
    TravelRequest,
)
from app.services.groq_service import groq_service
from app.workflow.state import TripMateState


def final_response_agent(state: TripMateState) -> dict[str, Any]:
    """Synthesize outputs from all agents and compute the final INR budget breakdown."""
    req = TravelRequest.model_validate(state["request"])
    flights = FlightResearchOutput.model_validate(state["flight_research"])
    hotels = HotelResearchOutput.model_validate(state["hotel_research"])
    itinerary = ItineraryOutput.model_validate(state["itinerary"])

    flights_cost = round(flights.estimated_round_trip_total_inr, 0)
    stay_cost = round(hotels.estimated_stay_total_inr, 0)
    act_cost = round(itinerary.total_activities_cost_inr, 0)
    transport_cost = round(itinerary.total_local_transport_inr, 0)
    food_cost = round(itinerary.total_food_estimate_inr, 0)
    subtotal = flights_cost + stay_cost + act_cost + transport_cost + food_cost
    contingency = round(subtotal * 0.05, 0)
    total_estimated = round(subtotal + contingency, 0)
    diff = round(req.budget_inr - total_estimated, 0)
    within_budget = diff >= 0

    breakdown = BudgetBreakdown(
        flights_inr=flights_cost,
        accommodation_inr=stay_cost,
        activities_inr=act_cost,
        local_transport_inr=transport_cost,
        food_dining_inr=food_cost,
        contingency_inr=contingency,
        total_estimated_inr=total_estimated,
        user_budget_inr=round(req.budget_inr, 0),
        budget_difference_inr=diff,
        within_budget=within_budget,
    )

    # Determine honest data source indicator
    sources = set((state.get("agent_sources") or {}).values())
    if sources == {"live"}:
        overall_source: DataSource = "live"
    elif "live" in sources and "mock" in sources:
        overall_source = "hybrid"
    else:
        overall_source = "mock"

    budget_opt_note = (
        f"Great news! Your estimated trip total (₹{total_estimated:,.0f}) fits within your "
        f"budget of ₹{req.budget_inr:,.0f}, leaving ₹{diff:,.0f} as buffer for shopping or upgrades."
        if within_budget
        else (
            f"Your estimated total (₹{total_estimated:,.0f}) is ₹{abs(diff):,.0f} above your "
            f"₹{req.budget_inr:,.0f} target. To save quickly: consider an overnight train/bus "
            f"instead of flights, choose a hostel/guesthouse, or share scooter/auto rides."
        )
    )

    headline = (
        f"{req.duration_days}-Day {req.destination.title()} {req.travel_type.title()} Plan "
        f"for {req.travelers} Traveler{'s' if req.travelers > 1 else ''}"
    )
    overview = (
        f"Travel from {req.origin.title()} to {req.destination.title()} "
        f"({req.departure_date.isoformat()} to {req.return_date.isoformat()}) focusing on "
        f"{', '.join(req.travel_preferences)}. Recommended stay: "
        f"{hotels.recommended_stay.name if hotels.recommended_stay else 'see hotel options'}."
    )
    key_tips = [
        "Book round-trip transport 3–4 weeks early for lowest fares.",
        "Use local public transit or shared rentals for daytime sightseeing.",
        "Keep ~5% buffer for entry tickets, tips, and spontaneous local food stops.",
        "Verify live hotel availability and flight timings before confirming bookings.",
    ]
    packing_suggestions = [
        "Government photo ID, tickets, and digital copies of reservations",
        "Weather-appropriate light clothing, comfortable walking shoes, and sunscreen",
        "Reusable water bottle, power bank, and basic first-aid kit",
    ]
    complete_narrative = (
        f"Your personalized TripMate AI itinerary pairs "
        f"{flights.flights[0].airline if flights.flights else 'available transit'} options "
        f"with {hotels.recommended_stay.name if hotels.recommended_stay else 'budget-friendly accommodation'} "
        f"and {req.duration_days} balanced days of Morning, Afternoon, and Evening plans. "
        f"Estimated total expense is ₹{total_estimated:,.0f} (including a 5% contingency buffer "
        f"of ₹{contingency:,.0f}). {budget_opt_note}"
    )

    final_source: DataSource = overall_source
    if groq_service.is_available:
        llm_narrative = groq_service.invoke_text(
            system_prompt=(
                "You are Agent 4: Final Response Agent in TripMate AI. "
                "Write a warm, clear, executive 3–4 sentence travel summary combining flights, "
                "hotel recommendation, itinerary highlights, and the exact INR budget figures provided. "
                "Never alter any numbers."
            ),
            user_prompt=(
                f"Trip: {req.origin} -> {req.destination}, {req.duration_days} days, {req.travelers} travelers.\n"
                f"Flight est: ₹{flights_cost:,.0f}, Hotel est: ₹{stay_cost:,.0f}, "
                f"Activities: ₹{act_cost:,.0f}, Local Transport: ₹{transport_cost:,.0f}, "
                f"Food: ₹{food_cost:,.0f}, Contingency: ₹{contingency:,.0f}, "
                f"Total: ₹{total_estimated:,.0f} vs User Budget: ₹{req.budget_inr:,.0f}.\n"
                f"Top Hotel: {hotels.recommended_stay.name if hotels.recommended_stay else 'N/A'}\n"
                f"Itinerary Summary: {itinerary.summary}\n"
                f"Follow-up note: {state.get('follow_up_note') or 'None'}"
            ),
        )
        if llm_narrative:
            complete_narrative = llm_narrative
            final_source = "live" if overall_source == "live" else "hybrid"

    final_rec = FinalRecommendation(
        headline=headline,
        overview=overview,
        budget_breakdown=breakdown,
        key_tips=key_tips,
        packing_suggestions=packing_suggestions,
        budget_optimization_note=budget_opt_note,
        complete_narrative=complete_narrative,
        data_source=final_source,
    )

    return {
        "final_recommendation": final_rec.model_dump(mode="json"),
        "agent_sources": {"final_response_agent": "live" if groq_service.is_available else "mock"},
        "conversation_history": [
            {
                "role": "final_response_agent",
                "content": complete_narrative,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }
