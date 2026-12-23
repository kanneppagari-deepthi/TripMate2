"""Tavily Search API client with clearly-labelled mock hotel adapter."""

from __future__ import annotations

import logging
import re
from typing import Any

# pyrefly: ignore[missing-import]
import httpx

from app.config import get_settings
from app.schemas import HotelRecommendation, HotelResearchOutput

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

# Curated sample hotel catalogue for popular destinations when Tavily is unavailable
DESTINATION_MOCK_HOTELS: dict[str, list[dict[str, Any]]] = {
    "goa": [
        {
            "name": "Zostel Goa (Anjuna)",
            "location": "Anjuna, North Goa",
            "tier": "affordable",
            "price": 1400,
            "highlights": ["Near Anjuna Beach", "Social cafe", "Free Wi-Fi"],
        },
        {
            "name": "Calangute Beachwalk Inn",
            "location": "Calangute, North Goa",
            "tier": "affordable",
            "price": 1800,
            "highlights": ["5 min walk to beach", "AC rooms", "Scooter rentals"],
        },
        {
            "name": "Bloom Hotel Calangute",
            "location": "Calangute Road, North Goa",
            "tier": "mid-range",
            "price": 3200,
            "highlights": ["Poolside lounge", "Breakfast available", "Clean modern rooms"],
        },
        {
            "name": "Alila Diwa Goa",
            "location": "Majorda, South Goa",
            "tier": "premium",
            "price": 8500,
            "highlights": ["Infinity pool", "Private beach shuttle", "Luxury spa"],
        },
    ],
    "jaipur": [
        {
            "name": "Moustache Hostel Jaipur",
            "location": "MI Road, Central Jaipur",
            "tier": "affordable",
            "price": 1200,
            "highlights": ["Rooftop city views", "Heritage tours", "Central transit access"],
        },
        {
            "name": "Hotel Pearl Palace",
            "location": "Hari Kishan Somani Marg",
            "tier": "affordable",
            "price": 1900,
            "highlights": ["Iconic budget stay", "Peacock rooftop dining", "Friendly staff"],
        },
        {
            "name": "Dera Rawatsar Heritage Hotel",
            "location": "Bani Park, Jaipur",
            "tier": "mid-range",
            "price": 3600,
            "highlights": ["Courtyard pool", "Rajasthani decor", "Complimentary breakfast"],
        },
        {
            "name": "Taj Rambagh Palace",
            "location": "Bhawani Singh Road, Jaipur",
            "tier": "premium",
            "price": 18000,
            "highlights": ["Royal heritage palace", "Lush gardens", "Fine dining"],
        },
    ],
    "manali": [
        {
            "name": "The Hosteller Old Manali",
            "location": "Old Manali, Himachal Pradesh",
            "tier": "affordable",
            "price": 1100,
            "highlights": ["Mountain view terrace", "Near cafes", "Bonfire evenings"],
        },
        {
            "name": "Hotel Mountain Face",
            "location": "Mall Road vicinity, Manali",
            "tier": "affordable",
            "price": 1850,
            "highlights": ["Heated rooms", "Walkable to Mall Road", "Scenic balcony"],
        },
        {
            "name": "Snow Valley Resorts",
            "location": "Log Huts Area, Manali",
            "tier": "mid-range",
            "price": 3800,
            "highlights": ["Valley panorama", "In-house restaurant", "Apple orchard views"],
        },
        {
            "name": "The Himalayan Resort & Spa",
            "location": "Hadimba Road, Manali",
            "tier": "premium",
            "price": 9800,
            "highlights": ["Castle-style architecture", "Heated pool", "Spa & fireplace"],
        },
    ],
    "kerala": [
        {
            "name": "Zostel Fort Kochi",
            "location": "Fort Kochi, Kerala",
            "tier": "affordable",
            "price": 1300,
            "highlights": ["Walk to Chinese Fishing Nets", "Artistic lounge", "Cafe"],
        },
        {
            "name": "Emerald Isle Heritage Villa",
            "location": "Alleppey Backwaters, Kerala",
            "tier": "affordable",
            "price": 2100,
            "highlights": ["Backwater views", "Home-cooked Kerala meals", "Canoe rides"],
        },
        {
            "name": "Marari Beach Retreat",
            "location": "Mararikulam, Kerala",
            "tier": "mid-range",
            "price": 4200,
            "highlights": ["Quiet shoreline", "Ayurvedic massage", "Palm gardens"],
        },
        {
            "name": "Kumarakom Lake Resort",
            "location": "Kumarakom, Kerala",
            "tier": "premium",
            "price": 14500,
            "highlights": ["Lakeside villas", "Houseboat excursions", "Infinity pool"],
        },
    ],
}


class TavilyService:
    """Searches accommodations using Tavily Search API or curated mock adapter."""

    def search_hotels(
        self,
        destination: str,
        accommodation_preference: str,
        nights: int,
        travelers: int,
        budget_inr: float,
    ) -> HotelResearchOutput:
        settings = get_settings()
        target_rooms = max(1, (travelers + 1) // 2)
        target_nightly_budget = max(900.0, (budget_inr * 0.32) / max(1, nights * target_rooms))

        if settings.tavily_configured:
            try:
                live_result = self._fetch_live(
                    destination=destination,
                    accommodation_preference=accommodation_preference,
                    nights=nights,
                    travelers=travelers,
                    target_rooms=target_rooms,
                    target_nightly_budget=target_nightly_budget,
                )
                if live_result is not None:
                    return live_result
            except Exception as exc:  # noqa: BLE001
                logger.warning("Tavily Search API error: %s", type(exc).__name__)
                if not settings.allow_mock_fallback:
                    return HotelResearchOutput(
                        hotels=[],
                        recommended_stay=None,
                        estimated_stay_total_inr=0.0,
                        summary=f"Unable to fetch live hotel results for {destination}.",
                        data_source="live",
                        api_status_note="Tavily request failed; mock fallback disabled.",
                    )

        reason = (
            "USE_MOCK_DATA is enabled."
            if settings.use_mock_data
            else "TAVILY_API_KEY is not configured or returned no results."
        )
        return self._build_mock_hotels(
            destination=destination,
            accommodation_preference=accommodation_preference,
            nights=nights,
            target_rooms=target_rooms,
            target_nightly_budget=target_nightly_budget,
            reason=reason,
        )

    def _fetch_live(
        self,
        destination: str,
        accommodation_preference: str,
        nights: int,
        travelers: int,
        target_rooms: int,
        target_nightly_budget: float,
    ) -> HotelResearchOutput | None:
        settings = get_settings()
        query = (
            f"best {accommodation_preference} and premium hotels in {destination} India "
            "with approximate price per night INR"
        )
        payload = {
            "api_key": settings.tavily_api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": settings.tavily_max_results,
            "include_answer": False,
        }
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(TAVILY_SEARCH_URL, json=payload)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()

        results = data.get("results") or []
        if not results:
            return None

        hotels: list[HotelRecommendation] = []
        for idx, item in enumerate(results[:5]):
            title = str(item.get("title") or f"{destination} Stay Option {idx + 1}").strip()
            snippet = str(item.get("content") or "")
            url = item.get("url")
            price = _extract_price_inr(snippet)
            if price is None:
                multiplier = 0.85 if idx < 2 else (1.35 if idx < 4 else 2.2)
                price = round(target_nightly_budget * multiplier, -2)

            tier = "affordable" if price <= 2500 else ("mid-range" if price <= 5500 else "premium")
            hotels.append(
                HotelRecommendation(
                    name=title[:90],
                    location=f"{destination.title()} (verify exact locality via link)",
                    tier=tier,
                    estimated_price_per_night_inr=max(800.0, price),
                    rating_note="Live search result from Tavily",
                    highlights=[
                        snippet[:110].strip() + ("..." if len(snippet) > 110 else "")
                    ]
                    if snippet
                    else ["See source link for full amenities and reviews"],
                    source_url=url,
                    source_title=title[:60],
                )
            )

        hotels.sort(key=lambda h: h.estimated_price_per_night_inr)
        recommended = hotels[0]
        if accommodation_preference in ("luxury", "resort"):
            recommended = hotels[-1]
        elif accommodation_preference in ("mid-range", "boutique") and len(hotels) > 1:
            recommended = hotels[len(hotels) // 2]

        total_stay = round(recommended.estimated_price_per_night_inr * nights * target_rooms, 0)
        return HotelResearchOutput(
            hotels=hotels,
            recommended_stay=recommended,
            estimated_stay_total_inr=total_stay,
            summary=(
                f"Found {len(hotels)} hotel sources for {destination} via Tavily Search. "
                f"Top pick: {recommended.name} (~₹{recommended.estimated_price_per_night_inr:,.0f}/night "
                f"for {nights} night(s), {target_rooms} room(s) for {travelers} traveler(s))."
            ),
            data_source="live",
            api_status_note="Live web search results retrieved from Tavily Search API.",
        )

    def _build_mock_hotels(
        self,
        destination: str,
        accommodation_preference: str,
        nights: int,
        target_rooms: int,
        target_nightly_budget: float,
        reason: str,
    ) -> HotelResearchOutput:
        key = destination.strip().lower()
        catalogue = None
        for dest_key, entries in DESTINATION_MOCK_HOTELS.items():
            if dest_key in key or key in dest_key:
                catalogue = entries
                break

        if catalogue is None:
            base = max(1200.0, min(target_nightly_budget, 2600.0))
            catalogue = [
                {
                    "name": f"{destination.title()} Backpackers & Budget Inn (Sample)",
                    "location": f"City Centre, {destination.title()}",
                    "tier": "affordable",
                    "price": round(base * 0.8, -2),
                    "highlights": ["Central access", "Free Wi-Fi", "Clean AC rooms"],
                },
                {
                    "name": f"Hotel Comfort Stay {destination.title()} (Sample)",
                    "location": f"Main Market Area, {destination.title()}",
                    "tier": "affordable",
                    "price": round(base, -2),
                    "highlights": ["Family friendly", "24/7 check-in", "Local tour desk"],
                },
                {
                    "name": f"{destination.title()} Orchid Residency (Sample)",
                    "location": f"Prime District, {destination.title()}",
                    "tier": "mid-range",
                    "price": round(base * 1.85, -2),
                    "highlights": ["In-house dining", "Breakfast included", "Modern decor"],
                },
                {
                    "name": f"The Grand {destination.title()} Resort & Spa (Sample)",
                    "location": f"Scenic View Road, {destination.title()}",
                    "tier": "premium",
                    "price": round(base * 4.2, -2),
                    "highlights": ["Swimming pool", "Full-service spa", "Fine dining"],
                },
            ]

        hotels = [
            HotelRecommendation(
                name=entry["name"],
                location=entry["location"],
                tier=entry["tier"],
                estimated_price_per_night_inr=float(entry["price"]),
                rating_note="Sample demo listing (not live availability)",
                highlights=list(entry["highlights"]),
                source_url=None,
                source_title="Sample catalogue (offline mock adapter)",
            )
            for entry in catalogue
        ]

        preferred_tier = "affordable"
        if accommodation_preference in ("luxury", "resort"):
            preferred_tier = "premium"
        elif accommodation_preference in ("mid-range", "boutique"):
            preferred_tier = "mid-range"

        matching = [h for h in hotels if h.tier == preferred_tier]
        recommended = matching[0] if matching else hotels[0]
        total_stay = round(recommended.estimated_price_per_night_inr * nights * target_rooms, 0)

        return HotelResearchOutput(
            hotels=hotels,
            recommended_stay=recommended,
            estimated_stay_total_inr=total_stay,
            summary=(
                f"Showing {len(hotels)} sample accommodation options in {destination} "
                f"(affordable, mid-range, and premium). Recommended pick: {recommended.name} "
                f"(~₹{recommended.estimated_price_per_night_inr:,.0f}/night × {nights} night(s) "
                f"× {target_rooms} room(s) = ₹{total_stay:,.0f})."
            ),
            data_source="mock",
            api_status_note=(
                f"MOCK ADAPTER ACTIVE — {reason} Add TAVILY_API_KEY in .env for live web hotel links."
            ),
        )


def _extract_price_inr(text: str) -> float | None:
    """Attempt to extract an INR price per night from a search snippet."""
    matches = re.findall(r"(?:₹|INR|Rs\.?)\s*([0-9][0-9,]{2,6})", text, flags=re.IGNORECASE)
    for raw in matches:
        try:
            value = float(raw.replace(",", ""))
            if 600 <= value <= 60000:
                return value
        except ValueError:
            continue
    return None


tavily_service = TavilyService()
