"""Pydantic schemas for request validation, agent outputs, and API responses."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Literal, Optional
from uuid import uuid4

# pyrefly: ignore[missing-import]
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DataSource = Literal["live", "mock", "hybrid"]
TravelType = Literal[
    "solo",
    "couple",
    "family",
    "friends",
    "business",
    "adventure",
    "relaxation",
]
AccommodationPref = Literal[
    "budget",
    "affordable",
    "mid-range",
    "boutique",
    "luxury",
    "hostel",
    "resort",
]


class TravelRequest(BaseModel):
    """Validated user travel planning request."""

    model_config = ConfigDict(str_strip_whitespace=True)

    origin: str = Field(..., min_length=2, max_length=80, examples=["Hyderabad"])
    destination: str = Field(..., min_length=2, max_length=80, examples=["Goa"])
    departure_date: date = Field(
        default_factory=lambda: date.today() + timedelta(days=14)
    )
    return_date: date = Field(
        default_factory=lambda: date.today() + timedelta(days=17)
    )
    travelers: int = Field(default=2, ge=1, le=20)
    budget_inr: float = Field(..., ge=1000, le=10_000_000, examples=[20000])
    travel_preferences: list[str] = Field(
        default_factory=lambda: ["beaches", "sightseeing"]
    )
    accommodation_preference: AccommodationPref = "affordable"
    travel_type: TravelType = "friends"
    natural_language_prompt: Optional[str] = Field(default=None, max_length=1200)
    thread_id: Optional[str] = Field(default=None, max_length=120)

    @field_validator("origin", "destination")
    @classmethod
    def validate_location(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 2:
            raise ValueError("Location name must contain at least 2 characters.")
        return cleaned

    @field_validator("travel_preferences", mode="before")
    @classmethod
    def parse_preferences(cls, value: Any) -> list[str]:
        if value is None or value == "":
            return ["sightseeing"]
        if isinstance(value, str):
            items = [p.strip() for p in value.split(",") if p.strip()]
            return items or ["sightseeing"]
        if isinstance(value, list):
            items = [str(p).strip() for p in value if str(p).strip()]
            return items or ["sightseeing"]
        raise ValueError("travel_preferences must be a list or comma-separated string.")

    @field_validator("accommodation_preference", mode="before")
    @classmethod
    def normalize_accommodation(cls, value: Any) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("travel_type", mode="before")
    @classmethod
    def normalize_travel_type(cls, value: Any) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @model_validator(mode="after")
    def validate_trip_constraints(self) -> "TravelRequest":
        if self.origin.lower() == self.destination.lower():
            raise ValueError("Origin and destination must be different locations.")
        if self.return_date < self.departure_date:
            raise ValueError("Return date cannot be earlier than departure date.")
        days = (self.return_date - self.departure_date).days + 1
        if days > 30:
            raise ValueError("Trip duration cannot exceed 30 days.")
        if not self.thread_id:
            self.thread_id = str(uuid4())
        return self

    @property
    def duration_days(self) -> int:
        return (self.return_date - self.departure_date).days + 1

    @property
    def nights(self) -> int:
        return max(1, (self.return_date - self.departure_date).days)


class FlightOption(BaseModel):
    """Normalized flight entry from AviationStack or mock adapter."""

    airline: str
    flight_number: str
    departure_airport: str
    departure_iata: str
    departure_time: str
    arrival_airport: str
    arrival_iata: str
    arrival_time: str
    status: str = "scheduled"
    estimated_price_per_person_inr: float = Field(ge=0)
    duration: Optional[str] = None
    notes: Optional[str] = None


class FlightResearchOutput(BaseModel):
    """Structured output produced by Agent 1: Flight Research Agent."""

    origin_iata: str
    destination_iata: str
    flights: list[FlightOption] = Field(default_factory=list)
    estimated_round_trip_total_inr: float = Field(default=0.0, ge=0)
    summary: str
    data_source: Literal["live", "mock"] = "mock"
    api_status_note: str = ""


class HotelRecommendation(BaseModel):
    """Normalized hotel recommendation from Tavily Search or mock adapter."""

    name: str
    location: str
    tier: Literal["affordable", "mid-range", "premium"] = "affordable"
    estimated_price_per_night_inr: float = Field(ge=0)
    rating_note: str = "Well-rated by travelers"
    highlights: list[str] = Field(default_factory=list)
    source_url: Optional[str] = None
    source_title: Optional[str] = None


class HotelResearchOutput(BaseModel):
    """Structured output produced by Agent 2: Hotel Research Agent."""

    hotels: list[HotelRecommendation] = Field(default_factory=list)
    recommended_stay: Optional[HotelRecommendation] = None
    estimated_stay_total_inr: float = Field(default=0.0, ge=0)
    summary: str
    data_source: Literal["live", "mock"] = "mock"
    api_status_note: str = ""


class ActivitySlot(BaseModel):
    """Single period within a travel day."""

    time_of_day: Literal["Morning", "Afternoon", "Evening"]
    title: str
    description: str
    location: str
    estimated_cost_inr: float = Field(default=0.0, ge=0)
    transport_cost_inr: float = Field(default=0.0, ge=0)


class DayItinerary(BaseModel):
    """Complete plan for one day of the trip."""

    day_number: int = Field(ge=1)
    date_label: str
    theme: str
    activities: list[ActivitySlot] = Field(default_factory=list)
    day_food_estimate_inr: float = Field(default=0.0, ge=0)
    day_total_inr: float = Field(default=0.0, ge=0)


class ItineraryOutput(BaseModel):
    """Structured output produced by Agent 3: Itinerary Generation Agent."""

    days: list[DayItinerary] = Field(default_factory=list)
    recommended_activities: list[str] = Field(default_factory=list)
    total_activities_cost_inr: float = Field(default=0.0, ge=0)
    total_local_transport_inr: float = Field(default=0.0, ge=0)
    total_food_estimate_inr: float = Field(default=0.0, ge=0)
    summary: str
    data_source: Literal["live", "mock"] = "mock"


class BudgetBreakdown(BaseModel):
    """Categorized cost breakdown in Indian Rupees (INR)."""

    flights_inr: float = Field(default=0.0, ge=0)
    accommodation_inr: float = Field(default=0.0, ge=0)
    activities_inr: float = Field(default=0.0, ge=0)
    local_transport_inr: float = Field(default=0.0, ge=0)
    food_dining_inr: float = Field(default=0.0, ge=0)
    contingency_inr: float = Field(default=0.0, ge=0)
    total_estimated_inr: float = Field(default=0.0, ge=0)
    user_budget_inr: float = Field(default=0.0, ge=0)
    budget_difference_inr: float = 0.0
    within_budget: bool = True


class FinalRecommendation(BaseModel):
    """Structured output produced by Agent 4: Final Response Agent."""

    headline: str
    overview: str
    budget_breakdown: BudgetBreakdown
    key_tips: list[str] = Field(default_factory=list)
    packing_suggestions: list[str] = Field(default_factory=list)
    budget_optimization_note: str
    complete_narrative: str
    data_source: DataSource = "mock"


class TravelPlanResponse(BaseModel):
    """Full response returned by POST /api/plan-trip and GET /api/trip/{thread_id}."""

    thread_id: str
    created_at: datetime
    request: TravelRequest
    duration_days: int
    overall_data_source: DataSource
    agent_sources: dict[str, str]
    persistence_mode: Literal["postgresql", "in-memory-fallback"]
    checkpoint_backend: Literal["postgresql", "memory-fallback"]
    flight_research: FlightResearchOutput
    hotel_research: HotelResearchOutput
    itinerary: ItineraryOutput
    final_recommendation: FinalRecommendation
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TripHistoryItem(BaseModel):
    """Compact summary item for GET /api/history."""

    thread_id: str
    origin: str
    destination: str
    departure_date: str
    return_date: str
    travelers: int
    budget_inr: float
    total_estimated_inr: float
    overall_data_source: str
    created_at: str


class FollowUpRequest(BaseModel):
    """Optional follow-up message to continue an existing trip planning thread."""

    message: str = Field(..., min_length=3, max_length=1000)


class HealthResponse(BaseModel):
    """Health check payload returned by GET /health."""

    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    database_connected: bool
    database_backend: str
    checkpoint_backend: str
    integrations: dict[str, bool]
    message: str
