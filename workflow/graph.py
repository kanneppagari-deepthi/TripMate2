"""LangGraph multi-agent workflow orchestrating all 4 TripMate AI agents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from app.agents.final_response_agent import final_response_agent
from app.agents.flight_agent import flight_research_agent
from app.agents.hotel_agent import hotel_research_agent
from app.agents.itinerary_agent import itinerary_generation_agent
from app.database import db_manager
from app.schemas import (
    DataSource,
    FinalRecommendation,
    FlightResearchOutput,
    HotelResearchOutput,
    ItineraryOutput,
    TravelPlanResponse,
    TravelRequest,
)
from app.workflow.state import TripMateState


def budget_routing_edge(
    state: TripMateState,
) -> Literal["hotel_agent_budget", "hotel_agent_standard"]:
    """Conditional LangGraph edge routing based on flight-to-budget ratio."""
    if state.get("budget_tight"):
        return "hotel_agent_budget"
    return "hotel_agent_standard"


def build_trip_graph():
    """Construct and compile the TripMate AI LangGraph workflow."""
    graph = StateGraph(TripMateState)

    graph.add_node("flight_agent", flight_research_agent)
    graph.add_node("hotel_agent", hotel_research_agent)
    graph.add_node("itinerary_agent", itinerary_generation_agent)
    graph.add_node("final_response_agent", final_response_agent)

    graph.add_edge(START, "flight_agent")
    # Conditional workflow handling: explicitly routes through budget-tight vs standard mode
    graph.add_conditional_edges(
        "flight_agent",
        budget_routing_edge,
        {
            "hotel_agent_budget": "hotel_agent",
            "hotel_agent_standard": "hotel_agent",
        },
    )
    graph.add_edge("hotel_agent", "itinerary_agent")
    graph.add_edge("itinerary_agent", "final_response_agent")
    graph.add_edge("final_response_agent", END)

    return graph.compile(checkpointer=db_manager.checkpointer)


def _compute_overall_source(agent_sources: dict[str, str]) -> DataSource:
    core_values = set(agent_sources.values())
    if not core_values:
        return "mock"
    if core_values == {"live"}:
        return "live"
    if "live" in core_values and "mock" in core_values:
        return "hybrid"
    return "mock"


def run_travel_planning_workflow(
    request: TravelRequest,
    follow_up_note: Optional[str] = None,
) -> TravelPlanResponse:
    """Execute the multi-agent workflow with LangGraph checkpointing and persist result."""
    thread_id = request.thread_id or str(uuid4())
    request.thread_id = thread_id

    prompt_text = request.natural_language_prompt or (
        f"Travel from {request.origin} to {request.destination} for {request.duration_days} days "
        f"with a budget of ₹{request.budget_inr:,.0f} for {request.travelers} traveler(s). "
        f"Preferences: {', '.join(request.travel_preferences)}. "
        f"Accommodation: {request.accommodation_preference}."
    )

    user_message = follow_up_note if follow_up_note else prompt_text
    initial_state: TripMateState = {
        "thread_id": thread_id,
        "request": request.model_dump(mode="json"),
        "natural_language_prompt": prompt_text,
        "follow_up_note": follow_up_note,
        "budget_tight": False,
        "agent_sources": {},
        "warnings": [],
        "conversation_history": [
            {
                "role": "user",
                "content": user_message,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }

    compiled_graph = build_trip_graph()
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    final_state = compiled_graph.invoke(initial_state, config=config)

    agent_sources = dict(final_state.get("agent_sources") or {})
    overall_source = _compute_overall_source(agent_sources)

    # Deduplicate warnings while preserving order
    seen_warnings: set[str] = set()
    warnings: list[str] = []
    for w in final_state.get("warnings") or []:
        if w not in seen_warnings:
            seen_warnings.add(w)
            warnings.append(w)

    if not db_manager.connected:
        warnings.append(
            "PostgreSQL is not reachable locally; session & checkpoint stored in "
            "clearly-labelled in-memory fallback mode."
        )

    plan = TravelPlanResponse(
        thread_id=thread_id,
        created_at=datetime.now(timezone.utc),
        request=request,
        duration_days=request.duration_days,
        overall_data_source=overall_source,
        agent_sources=agent_sources,
        persistence_mode=db_manager.persistence_mode,
        checkpoint_backend=db_manager.checkpoint_backend,
        flight_research=FlightResearchOutput.model_validate(final_state["flight_research"]),
        hotel_research=HotelResearchOutput.model_validate(final_state["hotel_research"]),
        itinerary=ItineraryOutput.model_validate(final_state["itinerary"]),
        final_recommendation=FinalRecommendation.model_validate(
            final_state["final_recommendation"]
        ),
        conversation_history=list(final_state.get("conversation_history") or []),
        warnings=warnings,
    )

    db_manager.save_trip_plan(plan)
    return plan
