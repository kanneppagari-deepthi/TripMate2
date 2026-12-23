"""API endpoints for TripMate AI travel planning, history, and health."""

from __future__ import annotations

import logging
from typing import Any

# pyrefly: ignore[missing-import]
from fastapi import APIRouter, HTTPException, Query, status
# pyrefly: ignore[missing-import]
from pydantic import BaseModel, EmailStr, Field

from app.config import get_settings
from app.data.destinations import (
    CATEGORY_LABELS,
    filter_destinations,
    find_destination,
    get_facets,
)
from app.database import db_manager
from app.services.groq_service import groq_service
from app.schemas import (
    FollowUpRequest,
    HealthResponse,
    TravelPlanResponse,
    TravelRequest,
    TripHistoryItem,
)
from app.services.nl_parser import parse_natural_language_request
from app.workflow.graph import run_travel_planning_workflow

logger = logging.getLogger(__name__)

router = APIRouter()


class NaturalLanguagePlanInput(BaseModel):
    """Natural-language request payload."""

    prompt: str = Field(..., min_length=8, max_length=1200)


class ContactInput(BaseModel):
    """Validated contact form submission."""

    name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=5, max_length=160)
    subject: str = Field(..., min_length=3, max_length=150)
    message: str = Field(..., min_length=10, max_length=2000)


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service, PostgreSQL, checkpoint, and integration status (no secrets)."""
    settings = get_settings()
    db_ok = db_manager.ping()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        database_connected=db_ok,
        database_backend=db_manager.persistence_mode,
        checkpoint_backend=db_manager.checkpoint_backend,
        integrations=settings.safe_status_summary(),
        message=db_manager.status_message(),
    )


@router.post(
    "/api/plan-trip",
    response_model=TravelPlanResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Travel Planning"],
)
def plan_trip(request: TravelRequest) -> TravelPlanResponse:
    """Execute the 4-agent LangGraph travel planning workflow."""
    try:
        return run_travel_planning_workflow(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error in /api/plan-trip: %s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Unable to generate travel plan right now. Please try again.",
        ) from exc


@router.post(
    "/api/plan-trip/natural",
    response_model=TravelPlanResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Travel Planning"],
)
def plan_trip_natural(payload: NaturalLanguagePlanInput) -> TravelPlanResponse:
    """Parse a natural-language prompt and execute the multi-agent workflow."""
    try:
        parsed_request = parse_natural_language_request(payload.prompt)
        return run_travel_planning_workflow(parsed_request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error in /api/plan-trip/natural: %s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Could not process the natural-language travel request.",
        ) from exc


@router.post(
    "/api/trip/{thread_id}/continue",
    response_model=TravelPlanResponse,
    tags=["Travel Planning"],
)
def continue_trip(thread_id: str, payload: FollowUpRequest) -> TravelPlanResponse:
    """Continue an existing checkpointed trip planning thread with follow-up input."""
    existing = db_manager.get_trip_plan(thread_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Travel session thread not found.")

    updated_request = existing.request.model_copy(update={"thread_id": thread_id})
    try:
        return run_travel_planning_workflow(
            updated_request,
            follow_up_note=payload.message,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error continuing thread %s: %s", thread_id, type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to refine this travel plan session.",
        ) from exc


@router.get(
    "/api/trip/{thread_id}",
    response_model=TravelPlanResponse,
    tags=["Travel Planning"],
)
def get_trip(thread_id: str) -> TravelPlanResponse:
    """Retrieve a saved travel plan by its session thread_id."""
    plan = db_manager.get_trip_plan(thread_id)
    if not plan:
        raise HTTPException(
            status_code=404,
            detail=f"No travel plan found for thread_id '{thread_id}'.",
        )
    return plan


@router.get("/api/destinations", tags=["Destinations"])
def list_destinations(
    scope: str | None = Query(default=None, description="world or state"),
    category: str | None = Query(default=None, description="temples, hills, beaches, or famous"),
    region: str | None = Query(default=None),
    country: str | None = Query(default=None),
    state: str | None = Query(default=None),
    q: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return curated destinations filtered world-wise, country-wise, state-wise, or by category."""
    items = filter_destinations(
        scope=scope,
        category=category,
        region=region,
        country=country,
        state=state,
        query=q,
    )
    return {
        "count": len(items),
        "categories": CATEGORY_LABELS,
        "facets": get_facets(),
        "destinations": items,
    }


class AssistantQueryInput(BaseModel):
    """Side AI Travel Assistant query payload."""

    question: str = Field(..., min_length=2, max_length=800)
    place: str | None = Field(default=None, max_length=120)
    budget_level: str | None = Field(default="medium", description="low, medium, or high")


@router.post("/api/assistant", tags=["AI Assistant"])
def ask_travel_assistant(payload: AssistantQueryInput) -> dict[str, Any]:
    """Answer questions about any destination with surrounding places & Low/Medium/High budget tiers."""
    place_obj = find_destination(payload.place or payload.question)
    question = payload.question.strip()
    level = (payload.budget_level or "medium").strip().lower()
    if level not in ("low", "medium", "high"):
        level = "medium"

    if groq_service.is_available:
        context_block = ""
        if place_obj:
            tier_info = (place_obj.get("budget_tiers") or {}).get(level, {})
            context_block = (
                f"Known destination details: {place_obj['name']} ({place_obj['state']}, {place_obj['country']}, "
                f"{place_obj['region']}), Category: {place_obj['category']}, "
                f"Selected Budget Level: {level.upper()} ({tier_info.get('scope_title', '')}), "
                f"Suggested Surrounding Places for this level: {', '.join(tier_info.get('places', []))}, "
                f"Nearest Airport: {place_obj.get('nearest_airport')}, "
                f"Nearest Train Station: {place_obj.get('nearest_station')}, "
                f"Nearest Bus Stand: {place_obj.get('nearest_bus')}, "
                f"Best Time: {place_obj['best_time']}."
            )
        reply = groq_service.invoke_text(
            system_prompt=(
                "You are TripMate AI's friendly side travel guide. Give concise, practical, "
                "scannable answers about how the place is, AI-suggested surrounding places based on "
                "the selected budget level (low=main place only, medium=main+surrounding main, high=main+all surrounding), "
                "and Flight/Train/Bus reaching details. Keep under 190 words."
            ),
            user_prompt=f"{context_block}\nUser question: {question}",
        )
        if reply:
            return {
                "reply": reply,
                "source": "live",
                "budget_level": level,
                "place": place_obj,
            }

    if place_obj:
        cat_label = CATEGORY_LABELS.get(place_obj["category"], place_obj["category"].title())
        tier_info = (place_obj.get("budget_tiers") or {}).get(level, {})
        tier_places = tier_info.get("places") or place_obj.get("must_see", [])
        places_bullets = "\n".join(f"• {p}" for p in tier_places)
        reply = (
            f"{place_obj['emoji']} **{place_obj['name']}** ({cat_label} • {place_obj['state']}, {place_obj['country']})\n\n"
            f"**Explore {place_obj['name']}:** {place_obj['description']}\n\n"
            f"**{tier_info.get('label', level.title() + ' Budget')} — {tier_info.get('scope_title', '')}** "
            f"(~₹{tier_info.get('estimated_inr', place_obj['budget_inr']):,.0f}):\n"
            f"{places_bullets}\n\n"
            f"**Best time:** {place_obj['best_time']}\n"
            f"**Transportation (Air, Rail & Bus):**\n"
            f"• ✈️ Airport: {place_obj['nearest_airport']}\n"
            f"• 🚆 Train: {place_obj['nearest_station']}\n"
            f"• 🚌 Bus: {place_obj['nearest_bus']}\n"
            f"• 🧭 Coordinates: {place_obj.get('coordinates', 'Available on Google Maps')}\n\n"
            f"**Local tip:** {place_obj['local_tip']}"
        )
        return {
            "reply": reply,
            "source": "catalog",
            "budget_level": level,
            "place": place_obj,
        }

    return {
        "reply": (
            "I can help you explore **Temples** (Tirupati, Golden Temple, Meenakshi Temple, Kedarnath, Rameshwaram, Puri, Angkor Wat), "
            "**Beaches** (Goa, Andaman, Pondicherry, Gokarna, Varkala, Bali, Maldives, Santorini), "
            "**Hill Stations** (Manali, Munnar, Ooty, Darjeeling, Leh, Shillong, Switzerland), and "
            "**Famous Places** (Jaipur, Taj Mahal, Hyderabad, Dubai, Tokyo, Paris, London, New York).\n\n"
            "Click any destination card or **Ask AI** to explore it with **Low / Medium / High** surrounding places!"
        ),
        "source": "catalog",
        "budget_level": level,
        "place": None,
    }


@router.get(
    "/api/history",
    response_model=list[TripHistoryItem],
    tags=["Travel Planning"],
)
def get_history(limit: int = Query(default=20, ge=1, le=100)) -> list[TripHistoryItem]:
    """Return recent saved travel planning sessions."""
    return db_manager.list_trip_history(limit=limit)


@router.get("/api/feedback", tags=["Support"])
def list_feedback(limit: int = Query(default=20, ge=1, le=50)) -> list[dict[str, Any]]:
    """Return recent user feedback and contact messages."""
    items = db_manager.list_contact_messages(limit=limit)
    return [
        {
            "id": item["id"],
            "name": item["name"],
            "subject": item["subject"],
            "message": item["message"],
            "created_at": item["created_at"],
        }
        for item in items
    ]


@router.post("/api/contact", status_code=status.HTTP_201_CREATED, tags=["Support"])
def submit_contact(payload: ContactInput) -> dict[str, Any]:
    """Persist a contact / feedback message and return it for live display."""
    if "@" not in payload.email or "." not in payload.email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    saved = db_manager.save_contact_message(
        name=payload.name.strip(),
        email=payload.email.strip(),
        subject=payload.subject.strip(),
        message=payload.message.strip(),
    )
    return {
        "status": "received",
        "message": "Thank you for your feedback! It has been forwarded and recorded.",
        "reference_id": saved["id"],
        "storage": saved["storage"],
        "feedback": {
            "id": saved["id"],
            "name": payload.name.strip(),
            "subject": payload.subject.strip(),
            "message": payload.message.strip(),
            "created_at": saved["created_at"],
        },
    }
