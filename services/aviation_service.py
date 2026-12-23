"""AviationStack API client with clearly-labelled mock flight adapter."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

# pyrefly: ignore[missing-import]
import httpx

from app.config import get_settings
from app.schemas import FlightOption, FlightResearchOutput

logger = logging.getLogger(__name__)

# Common Indian & international city -> (IATA, Airport Name) mapping
AIRPORT_CODES: dict[str, tuple[str, str]] = {
    "hyderabad": ("HYD", "Rajiv Gandhi International Airport"),
    "goa": ("GOI", "Goa International Airport (Dabolim)"),
    "delhi": ("DEL", "Indira Gandhi International Airport"),
    "new delhi": ("DEL", "Indira Gandhi International Airport"),
    "mumbai": ("BOM", "Chhatrapati Shivaji Maharaj International Airport"),
    "bengaluru": ("BLR", "Kempegowda International Airport"),
    "bangalore": ("BLR", "Kempegowda International Airport"),
    "chennai": ("MAA", "Chennai International Airport"),
    "kolkata": ("CCU", "Netaji Subhas Chandra Bose International Airport"),
    "jaipur": ("JAI", "Jaipur International Airport"),
    "kochi": ("COK", "Cochin International Airport"),
    "kerala": ("COK", "Cochin International Airport"),
    "munnar": ("COK", "Cochin International Airport"),
    "alleppey": ("COK", "Cochin International Airport"),
    "manali": ("KUU", "Kullu-Manali Airport (Bhuntar)"),
    "shimla": ("SLV", "Shimla Airport"),
    "udaipur": ("UDR", "Maharana Pratap Airport"),
    "varanasi": ("VNS", "Lal Bahadur Shastri International Airport"),
    "pune": ("PNQ", "Pune International Airport"),
    "ahmedabad": ("AMD", "Sardar Vallabhbhai Patel International Airport"),
    "vizag": ("VTZ", "Visakhapatnam International Airport"),
    "visakhapatnam": ("VTZ", "Visakhapatnam International Airport"),
    "srinagar": ("SXR", "Sheikh ul-Alam International Airport"),
    "leh": ("IXL", "Kushok Bakula Rimpochee Airport"),
    "amritsar": ("ATQ", "Sri Guru Ram Dass Jee International Airport"),
    "lucknow": ("LKO", "Chaudhary Charan Singh International Airport"),
    "dubai": ("DXB", "Dubai International Airport"),
    "singapore": ("SIN", "Singapore Changi Airport"),
    "bangkok": ("BKK", "Suvarnabhumi Airport"),
    "bali": ("DPS", "Ngurah Rai International Airport"),
    "paris": ("CDG", "Charles de Gaulle Airport"),
    "london": ("LHR", "Heathrow Airport"),
    "tokyo": ("HND", "Tokyo Haneda Airport"),
}


def resolve_airport(city: str) -> tuple[str, str]:
    """Map city name to best-guess (IATA, airport name)."""
    key = city.strip().lower()
    if key in AIRPORT_CODES:
        return AIRPORT_CODES[key]
    for name, info in AIRPORT_CODES.items():
        if name in key or key in name:
            return info
    code = "".join(ch for ch in city.upper() if ch.isalpha())[:3].ljust(3, "X")
    return (code, f"{city.title()} Airport")


class AviationService:
    """Retrieves flight schedules from AviationStack API or mock adapter."""

    def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: date,
        travelers: int,
        budget_inr: float,
    ) -> FlightResearchOutput:
        settings = get_settings()
        dep_iata, dep_airport = resolve_airport(origin)
        arr_iata, arr_airport = resolve_airport(destination)

        if settings.aviation_configured:
            try:
                live_result = self._fetch_live(
                    origin=origin,
                    destination=destination,
                    dep_iata=dep_iata,
                    dep_airport=dep_airport,
                    arr_iata=arr_iata,
                    arr_airport=arr_airport,
                    departure_date=departure_date,
                    travelers=travelers,
                    budget_inr=budget_inr,
                )
                if live_result is not None:
                    return live_result
            except Exception as exc:  # noqa: BLE001
                logger.warning("AviationStack API error: %s", type(exc).__name__)
                if not settings.allow_mock_fallback:
                    return FlightResearchOutput(
                        origin_iata=dep_iata,
                        destination_iata=arr_iata,
                        flights=[],
                        estimated_round_trip_total_inr=0.0,
                        summary=(
                            f"Unable to retrieve live flights from {origin} to {destination} "
                            "at this moment."
                        ),
                        data_source="live",
                        api_status_note="AviationStack request failed; mock fallback disabled.",
                    )

        reason = (
            "USE_MOCK_DATA is enabled."
            if settings.use_mock_data
            else (
                "AVIATIONSTACK_API_KEY is not configured or no live schedules were returned."
            )
        )
        return self._build_mock_flights(
            origin=origin,
            destination=destination,
            dep_iata=dep_iata,
            dep_airport=dep_airport,
            arr_iata=arr_iata,
            arr_airport=arr_airport,
            departure_date=departure_date,
            travelers=travelers,
            budget_inr=budget_inr,
            reason=reason,
        )

    def _fetch_live(
        self,
        origin: str,
        destination: str,
        dep_iata: str,
        dep_airport: str,
        arr_iata: str,
        arr_airport: str,
        departure_date: date,
        travelers: int,
        budget_inr: float,
    ) -> FlightResearchOutput | None:
        settings = get_settings()
        url = f"{settings.aviationstack_base_url.rstrip('/')}/flights"
        params = {
            "access_key": settings.aviationstack_api_key,
            "dep_iata": dep_iata,
            "arr_iata": arr_iata,
            "limit": 5,
        }
        with httpx.Client(timeout=12.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload: dict[str, Any] = resp.json()

        if "error" in payload:
            logger.warning("AviationStack returned API error payload.")
            return None

        raw_flights = payload.get("data") or []
        if not raw_flights:
            logger.info("AviationStack returned 0 flights for %s -> %s", dep_iata, arr_iata)
            return None

        # AviationStack free tier does not include ticket pricing; estimate transparently.
        per_person_est = self._estimate_one_way_fare(budget_inr, travelers)
        flights: list[FlightOption] = []
        for idx, item in enumerate(raw_flights[:5]):
            airline_info = item.get("airline") or {}
            flight_info = item.get("flight") or {}
            dep_info = item.get("departure") or {}
            arr_info = item.get("arrival") or {}

            dep_time = str(dep_info.get("scheduled") or f"{departure_date}T08:00:00")
            arr_time = str(arr_info.get("scheduled") or f"{departure_date}T09:45:00")
            flights.append(
                FlightOption(
                    airline=airline_info.get("name") or "Partner Airline",
                    flight_number=flight_info.get("iata")
                    or flight_info.get("number")
                    or f"FL-{101 + idx}",
                    departure_airport=dep_info.get("airport") or dep_airport,
                    departure_iata=dep_info.get("iata") or dep_iata,
                    departure_time=_format_time(dep_time),
                    arrival_airport=arr_info.get("airport") or arr_airport,
                    arrival_iata=arr_info.get("iata") or arr_iata,
                    arrival_time=_format_time(arr_time),
                    status=str(item.get("flight_status") or "scheduled"),
                    estimated_price_per_person_inr=round(per_person_est + idx * 350, -1),
                    duration="Approx. 1h 30m – 2h 30m",
                    notes="Live schedule from AviationStack; fare is an indicative estimate.",
                )
            )

        best_one_way = min(f.estimated_price_per_person_inr for f in flights)
        est_round_trip = round(best_one_way * 2 * travelers, 0)
        return FlightResearchOutput(
            origin_iata=dep_iata,
            destination_iata=arr_iata,
            flights=flights,
            estimated_round_trip_total_inr=est_round_trip,
            summary=(
                f"Retrieved {len(flights)} live flight schedules from {origin} ({dep_iata}) "
                f"to {destination} ({arr_iata}) via AviationStack."
            ),
            data_source="live",
            api_status_note=(
                "Live schedule data from AviationStack API. Fares are estimated as the "
                "API does not return live ticket pricing."
            ),
        )

    def _estimate_one_way_fare(self, budget_inr: float, travelers: int) -> float:
        per_person_budget = budget_inr / max(1, travelers)
        # Keep flight estimate realistic for Indian domestic trips (₹2,200 - ₹7,500 one-way)
        candidate = per_person_budget * 0.22
        return round(max(2100.0, min(candidate, 7500.0)), -1)

    def _build_mock_flights(
        self,
        origin: str,
        destination: str,
        dep_iata: str,
        dep_airport: str,
        arr_iata: str,
        arr_airport: str,
        departure_date: date,
        travelers: int,
        budget_inr: float,
        reason: str,
    ) -> FlightResearchOutput:
        base_fare = self._estimate_one_way_fare(budget_inr, travelers)
        date_str = departure_date.isoformat()
        options = [
            FlightOption(
                airline="IndiGo (Sample)",
                flight_number="6E-6412",
                departure_airport=dep_airport,
                departure_iata=dep_iata,
                departure_time=f"{date_str} 06:45",
                arrival_airport=arr_airport,
                arrival_iata=arr_iata,
                arrival_time=f"{date_str} 08:10",
                status="scheduled (mock)",
                estimated_price_per_person_inr=round(base_fare, 0),
                duration="1h 25m",
                notes="MOCK DATA: Economy saver morning departure.",
            ),
            FlightOption(
                airline="Air India Express (Sample)",
                flight_number="IX-1408",
                departure_airport=dep_airport,
                departure_iata=dep_iata,
                departure_time=f"{date_str} 11:20",
                arrival_airport=arr_airport,
                arrival_iata=arr_iata,
                arrival_time=f"{date_str} 12:55",
                status="scheduled (mock)",
                estimated_price_per_person_inr=round(base_fare + 350, 0),
                duration="1h 35m",
                notes="MOCK DATA: Mid-day direct option with cabin baggage.",
            ),
            FlightOption(
                airline="Akasa Air (Sample)",
                flight_number="QP-1823",
                departure_airport=dep_airport,
                departure_iata=dep_iata,
                departure_time=f"{date_str} 17:15",
                arrival_airport=arr_airport,
                arrival_iata=arr_iata,
                arrival_time=f"{date_str} 18:45",
                status="scheduled (mock)",
                estimated_price_per_person_inr=round(base_fare + 700, 0),
                duration="1h 30m",
                notes="MOCK DATA: Evening flight suited for post-work departures.",
            ),
        ]
        # Budget-aware recommendation note for tight budgets
        round_trip_total = round(options[0].estimated_price_per_person_inr * 2 * travelers, 0)
        summary = (
            f"Showing {len(options)} sample flights from {origin} ({dep_iata}) to "
            f"{destination} ({arr_iata}). Estimated round-trip for {travelers} traveler(s): "
            f"₹{round_trip_total:,.0f}."
        )
        if round_trip_total > budget_inr * 0.65:
            summary += (
                " Tip: Flights consume a large share of your budget — consider overnight "
                "train/bus alternatives or booking early to save."
            )
        return FlightResearchOutput(
            origin_iata=dep_iata,
            destination_iata=arr_iata,
            flights=options,
            estimated_round_trip_total_inr=round_trip_total,
            summary=summary,
            data_source="mock",
            api_status_note=f"MOCK ADAPTER ACTIVE — {reason} Add AVIATIONSTACK_API_KEY in .env for live schedules.",
        )


def _format_time(raw: str) -> str:
    return raw.replace("T", " ")[:16]


aviation_service = AviationService()
