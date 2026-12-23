"""Natural-language travel request parser (Groq LLM + deterministic regex fallback)."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Optional

from app.schemas import TravelRequest
from app.services.groq_service import groq_service

KNOWN_PREFERENCES = [
    "beaches",
    "beach",
    "sightseeing",
    "adventure",
    "heritage",
    "history",
    "culture",
    "food",
    "nightlife",
    "nature",
    "mountains",
    "hill station",
    "shopping",
    "relaxation",
    "photography",
    "backwaters",
    "temples",
    "wildlife",
    "trekking",
]


def parse_natural_language_request(text: str) -> TravelRequest:
    """Parse a free-text travel request into a validated TravelRequest."""
    cleaned = text.strip()
    if groq_service.is_available:
        today = date.today().isoformat()
        parsed = groq_service.invoke_json(
            system_prompt=(
                "Extract structured travel parameters from the user's request. "
                f"Today is {today}. If dates are omitted, set departure_date to 14 days from today "
                "and compute return_date from the requested duration (default 4 days). "
                "Return JSON with keys: origin, destination, departure_date (YYYY-MM-DD), "
                "return_date (YYYY-MM-DD), travelers (int), budget_inr (number), "
                "travel_preferences (list of strings), "
                "accommodation_preference (budget|affordable|mid-range|boutique|luxury|hostel|resort), "
                "travel_type (solo|couple|family|friends|business|adventure|relaxation)."
            ),
            user_prompt=cleaned,
            schema=TravelRequest,
        )
        if parsed is not None:
            parsed.natural_language_prompt = cleaned
            return parsed

    return _regex_parse(cleaned)


def _clean_place_name(raw: str) -> str:
    """Strip accidental leading verb phrases like 'go to', 'visit', 'travel to'."""
    value = raw.strip(" ,.")
    value = re.sub(
        r"^(?:want\s+to\s+|plan\s+(?:a\s+)?(?:trip\s+)?(?:to\s+)?|travel(?:ling|ing)?\s+to\s+|go(?:ing)?\s+to\s+|visit(?:ing)?\s+|to\s+)+",
        "",
        value,
        flags=re.IGNORECASE,
    )
    return " ".join(value.split()).title()


def _regex_parse(text: str) -> TravelRequest:
    lower = text.lower()

    origin = "Hyderabad"
    destination = "Goa"
    route_match = re.search(
        r"\bfrom\s+([a-zA-Z\s]{2,35}?)\s+to\s+([a-zA-Z\s]{2,40}?)(?=\s+(?:for|with|on|in|under|budget|by|prefer|trip|plan|\d|,|\.)|$)",
        text,
        flags=re.IGNORECASE,
    )
    if route_match:
        origin = _clean_place_name(route_match.group(1))
        destination = _clean_place_name(route_match.group(2))
    else:
        # Handle "want to go to Pondicherry", "visit Pondicherry", "trip to Pondicherry"
        to_matches = re.findall(
            r"\b(?:go(?:ing)?\s+to|travel(?:ling|ing)?\s+to|trip\s+to|visit(?:ing)?|to)\s+([a-zA-Z][a-zA-Z\s]{1,35}?)(?=\s+(?:for|with|on|in|under|budget|by|prefer|trip|plan|\d|,|\.)|$)",
            text,
            flags=re.IGNORECASE,
        )
        # Filter out verb captures like "go", "travel", "plan"
        stop_words = {"go", "travel", "visit", "plan", "see", "explore", "book", "stay"}
        cleaned_candidates = [
            _clean_place_name(m)
            for m in to_matches
            if _clean_place_name(m).lower() not in stop_words and len(_clean_place_name(m)) >= 2
        ]
        if cleaned_candidates:
            destination = cleaned_candidates[-1]

    days = 4
    days_match = re.search(r"(\d{1,2})[\s-]*(?:days?|nights?|d)\b", lower)
    if days_match:
        days = max(1, min(int(days_match.group(1)), 30))

    travelers = 2
    explicit_trav = re.search(
        r"\b(\d{1,2})\s*(?:(?:family|more|other|total|adult)\s+)?(?:members?|mem|people|persons?|travelers?|travellers?|adults?|friends?|passengers?|pax|guests?|folks?|boys?|girls?|guys?|ppl|of\s+us)\b",
        lower,
    )
    group_trav = re.search(
        r"\b(?:group\s+of|team\s+of|party\s+of)\s+(\d{1,2})\b",
        lower,
    )
    if explicit_trav:
        travelers = max(1, min(int(explicit_trav.group(1)), 20))
    elif group_trav:
        travelers = max(1, min(int(group_trav.group(1)), 20))
    elif "solo" in lower:
        travelers = 1

    budget_inr = 20000.0
    budget_match = re.search(
        r"(?:₹|rs\.?|inr|budget\s*(?:of|is|:)?\s*(?:₹|rs\.?|inr)?)\s*([0-9][0-9,]*(?:\.\d+)?)\s*(k)?",
        lower,
    )
    if budget_match:
        raw_val = float(budget_match.group(1).replace(",", ""))
        if budget_match.group(2):
            raw_val *= 1000
        if raw_val >= 1000:
            budget_inr = raw_val

    found_prefs: list[str] = []
    for pref in KNOWN_PREFERENCES:
        if pref in lower:
            canonical = "beaches" if pref == "beach" else pref
            if canonical not in found_prefs:
                found_prefs.append(canonical)
    if not found_prefs:
        found_prefs = ["sightseeing", "local culture"]

    accommodation = "affordable"
    if "luxury" in lower:
        accommodation = "luxury"
    elif "resort" in lower:
        accommodation = "resort"
    elif "hostel" in lower:
        accommodation = "hostel"
    elif "boutique" in lower:
        accommodation = "boutique"
    elif "mid-range" in lower or "mid range" in lower:
        accommodation = "mid-range"
    elif "budget" in lower and "affordable" not in lower:
        accommodation = "budget"

    travel_type: str = "friends"
    if travelers == 1 or "solo" in lower:
        travel_type = "solo"
    elif "family" in lower:
        travel_type = "family"
    elif "couple" in lower or "honeymoon" in lower or "romantic" in lower:
        travel_type = "couple"
    elif "business" in lower or "work" in lower:
        travel_type = "business"
    elif "adventure" in lower or "trek" in lower:
        travel_type = "adventure"
    elif "relax" in lower:
        travel_type = "relaxation"

    dep_date = date.today() + timedelta(days=14)
    ret_date = dep_date + timedelta(days=max(0, days - 1))

    # Avoid identical origin/destination edge case
    if origin.lower() == destination.lower():
        origin = "Delhi" if destination.lower() != "delhi" else "Mumbai"

    return TravelRequest(
        origin=origin,
        destination=destination,
        departure_date=dep_date,
        return_date=ret_date,
        travelers=travelers,
        budget_inr=budget_inr,
        travel_preferences=found_prefs,
        accommodation_preference=accommodation,  # type: ignore[arg-type]
        travel_type=travel_type,  # type: ignore[arg-type]
        natural_language_prompt=cleaned_prompt(text),
    )


def cleaned_prompt(text: str) -> Optional[str]:
    val = text.strip()
    return val[:1200] if val else None
