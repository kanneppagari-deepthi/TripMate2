"""Agent 3: Itinerary Generation Agent using Groq LLM with curated fallback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from app.schemas import ActivitySlot, DayItinerary, ItineraryOutput, TravelRequest
from app.services.groq_service import groq_service
from app.workflow.state import TripMateState

# Destination-specific curated activities for rich offline demo output
CURATED_DESTINATIONS: dict[str, list[dict[str, Any]]] = {
    "goa": [
        {
            "theme": "Arrival & North Goa Coastal Vibes",
            "morning": ("Arrive & Check-in + Calangute Beach Walk", "Drop bags, rent a scooter, and unwind on Calangute Beach.", "Calangute", 0, 400),
            "afternoon": ("Baga Beach & Beach Shack Lunch", "Relax by the waves and enjoy fresh Goan seafood or coastal thali.", "Baga", 400, 150),
            "evening": ("Anjuna Sunset & Curlies Promenade", "Watch the golden Arabian Sea sunset and stroll local flea lanes.", "Anjuna", 300, 200),
        },
        {
            "theme": "Forts, Sunsets & Heritage",
            "morning": ("Fort Aguada & Lighthouse Viewpoint", "Explore the 17th-century Portuguese fort overlooking the sea.", "Candolim", 100, 300),
            "afternoon": ("Chapora Fort & Vagator Cliffside", "Famous panoramic sea views and breezy coastal cafes.", "Vagator", 150, 250),
            "evening": ("Arambol Drum Circle or Night Market", "Soak up Goan nightlife, street shopping, and live music.", "Arambol / Arpora", 350, 250),
        },
        {
            "theme": "Old Goa Culture & Panjim",
            "morning": ("Basilica of Bom Jesus & Se Cathedral", "UNESCO heritage churches with stunning baroque architecture.", "Old Goa", 50, 350),
            "afternoon": ("Fontainhas Latin Quarter Walk", "Colorful Portuguese lanes, bakeries, and heritage photography.", "Panjim", 250, 200),
            "evening": ("Mandovi Riverfront Sunset Stroll", "Optional budget ferry/cruise views and Goan street snacks.", "Panjim Jetty", 500, 200),
        },
        {
            "theme": "South Goa Serenity & Departure",
            "morning": ("Colva or Palolem Beach Morning", "Calm turquoise waters ideal for swimming and souvenir shopping.", "South Goa", 100, 450),
            "afternoon": ("Local Spice & Cashew Souvenir Stop", "Pick up Goan cashews, kokum, and local spices before checkout.", "Margao Market", 400, 250),
            "evening": ("Airport Transfer & Departure", "Return scooter, collect luggage, and head to the airport.", "Dabolim (GOI)", 0, 500),
        },
    ],
    "jaipur": [
        {
            "theme": "Pink City Icons",
            "morning": ("Hawa Mahal & Old City Bazaar", "Photograph the Palace of Winds in morning light and browse Johari Bazaar.", "Badi Choupad", 200, 250),
            "afternoon": ("City Palace & Jantar Mantar", "Royal courtyards, museums, and UNESCO astronomical instruments.", "Old City", 600, 150),
            "evening": ("Nahargarh Fort Sunset View", "Panoramic views of illuminated Jaipur at dusk.", "Nahargarh", 200, 350),
        },
        {
            "theme": "Forts & Royal Lakes",
            "morning": ("Amber Fort & Sheesh Mahal", "Walk up the grand ramparts and admire mirror-work palaces.", "Amer", 350, 300),
            "afternoon": ("Jal Mahal Photo Stop & Lunch", "Scenic lake palace views paired with authentic Rajasthani thali.", "Man Sagar Lake", 200, 200),
            "evening": ("Albert Hall Museum & MI Road", "Evening floodlit architecture and famous lassi stops.", "Ram Niwas Garden", 150, 200),
        },
        {
            "theme": "Art, Crafts & Departure",
            "morning": ("Patrika Gate & Birla Mandir", "Intricate colorful arches and serene white marble temple.", "JLN Marg", 0, 250),
            "afternoon": ("Bapu Bazaar Block-Print Shopping", "Shop textiles, juttis, and handicrafts within budget.", "Bapu Bazaar", 500, 150),
            "evening": ("Departure Transfer", "Head to Jaipur Airport with local sweets.", "Jaipur (JAI)", 0, 400),
        },
    ],
    "manali": [
        {
            "theme": "Old Manali & River Cafes",
            "morning": ("Hadimba Devi Temple & Cedar Forest", "Ancient wooden temple set amid towering deodar pines.", "Hadimba Road", 50, 200),
            "afternoon": ("Old Manali Village & Cafe Hopping", "Cross the bridge to riverside cafes and artisan shops.", "Old Manali", 400, 150),
            "evening": ("Mall Road Evening Stroll", "Local woollens, hot momos, and mountain town energy.", "Mall Road", 250, 100),
        },
        {
            "theme": "Snow Peaks & Solang Valley",
            "morning": ("Solang Valley Scenic Excursion", "Snow views, ropeway vistas, and optional adventure sports.", "Solang Valley", 700, 600),
            "afternoon": ("Atal Tunnel Drive & Sissu Viewpoint", "Dramatic high-altitude scenery across the Pir Panjal range.", "Rohtang / Sissu", 200, 400),
            "evening": ("Vashisht Hot Springs & Dinner", "Unwind in natural hot water springs before cozy dinner.", "Vashisht", 150, 200),
        },
        {
            "theme": "Monasteries & Departure",
            "morning": ("Jogini Waterfall Trek", "Refreshing short pine-forest hike with valley panoramas.", "Vashisht Trail", 0, 200),
            "afternoon": ("Tibetan Monastery & Van Vihar", "Peaceful lakeside park and local Himalayan souvenirs.", "Mall Road", 100, 150),
            "evening": ("Departure Transfer", "Wrap up packing and transfer to airport or bus stand.", "Manali", 0, 500),
        },
    ],
    "kerala": [
        {
            "theme": "Fort Kochi Heritage",
            "morning": ("Chinese Fishing Nets & Coastal Walk", "Watch traditional cantilevered nets along the waterfront.", "Fort Kochi", 0, 200),
            "afternoon": ("Mattancherry Palace & Jew Town", "Spice warehouses, murals, and antique street lanes.", "Mattancherry", 150, 200),
            "evening": ("Kathakali Performance & Sunset", "Classic Kerala performing arts and harbor views.", "Fort Kochi", 450, 150),
        },
        {
            "theme": "Alleppey Backwaters",
            "morning": ("Drive to Alappuzha & Shikara Ride", "Cruise emerald palm-lined canals on a budget shikara boat.", "Alleppey", 700, 450),
            "afternoon": ("Backwater Sadya Lunch & Village Walk", "Enjoy banana-leaf Kerala meals and quiet paddy fields.", "Punnamada", 250, 150),
            "evening": ("Alleppey Beach Pier Sunset", "Relaxed golden hour along the historic sea pier.", "Alleppey Beach", 100, 150),
        },
        {
            "theme": "Hills, Spices & Departure",
            "morning": ("Marari Beach Morning Swim", "Peaceful golden sands before your onward journey.", "Mararikulam", 0, 300),
            "afternoon": ("Spice & Tea Souvenir Stop", "Buy cardamom, pepper, banana chips, and local tea.", "Kochi", 400, 350),
            "evening": ("Airport Transfer & Departure", "Check out and proceed to Cochin International Airport.", "Kochi (COK)", 0, 450),
        },
    ],
}


def itinerary_generation_agent(state: TripMateState) -> dict[str, Any]:
    """Generate a personalized day-by-day schedule with expense estimates."""
    req = TravelRequest.model_validate(state["request"])
    follow_up = state.get("follow_up_note")
    prefs_str = ", ".join(req.travel_preferences)
    daily_food_per_person = 450 if req.budget_inr / max(1, req.travelers) < 15000 else 700

    output: ItineraryOutput | None = None
    warnings: list[str] = []

    if groq_service.is_available:
        system_prompt = (
            "You are Agent 3: the Itinerary Generation Agent in TripMate AI. "
            "Create a practical, personalized day-by-day travel schedule in India or abroad. "
            "Every day must have exactly 3 activities: Morning, Afternoon, and Evening. "
            "Keep activity and local transport costs realistic in INR and respectful of the "
            "user's budget. Return ONLY JSON matching this schema:\n"
            "{\n"
            '  "days": [{\n'
            '    "day_number": 1, "date_label": "YYYY-MM-DD", "theme": "str",\n'
            '    "activities": [{\n'
            '      "time_of_day": "Morning"|"Afternoon"|"Evening", "title": "str",\n'
            '      "description": "str", "location": "str",\n'
            '      "estimated_cost_inr": 0, "transport_cost_inr": 0\n'
            "    }],\n"
            '    "day_food_estimate_inr": 0, "day_total_inr": 0\n'
            "  }],\n"
            '  "recommended_activities": ["str"],\n'
            '  "total_activities_cost_inr": 0, "total_local_transport_inr": 0,\n'
            '  "total_food_estimate_inr": 0, "summary": "str", "data_source": "live"\n'
            "}"
        )
        user_prompt = (
            f"Origin: {req.origin}\nDestination: {req.destination}\n"
            f"Dates: {req.departure_date} to {req.return_date} ({req.duration_days} days)\n"
            f"Travelers: {req.travelers}\nTotal Budget: ₹{req.budget_inr:,.0f}\n"
            f"Preferences: {prefs_str}\nAccommodation Style: {req.accommodation_preference}\n"
            f"Travel Type: {req.travel_type}\n"
            f"Natural Language Request: {state.get('natural_language_prompt') or 'N/A'}\n"
            f"Follow-up Refinement: {follow_up or 'None'}\n"
            f"Generate {req.duration_days} day(s) with total costs for ALL {req.travelers} travelers combined."
        )
        llm_output = groq_service.invoke_json(system_prompt, user_prompt, ItineraryOutput)
        if llm_output is not None and len(llm_output.days) > 0:
            llm_output.data_source = "live"
            _recalculate_itinerary_totals(llm_output)
            output = llm_output

    if output is None:
        output = _build_fallback_itinerary(req, daily_food_per_person, follow_up)
        warnings.append(
            "Itinerary generated with the structured offline template (Groq LLM key "
            "not configured or unavailable)."
        )

    return {
        "itinerary": output.model_dump(mode="json"),
        "agent_sources": {"itinerary_agent": output.data_source},
        "warnings": warnings,
        "conversation_history": [
            {
                "role": "itinerary_agent",
                "content": output.summary,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }


def _recalculate_itinerary_totals(itinerary: ItineraryOutput) -> None:
    total_act = 0.0
    total_trans = 0.0
    total_food = 0.0
    for day in itinerary.days:
        day_act = sum(max(0.0, a.estimated_cost_inr) for a in day.activities)
        day_trans = sum(max(0.0, a.transport_cost_inr) for a in day.activities)
        day.day_total_inr = round(day_act + day_trans + max(0.0, day.day_food_estimate_inr), 0)
        total_act += day_act
        total_trans += day_trans
        total_food += max(0.0, day.day_food_estimate_inr)
    itinerary.total_activities_cost_inr = round(total_act, 0)
    itinerary.total_local_transport_inr = round(total_trans, 0)
    itinerary.total_food_estimate_inr = round(total_food, 0)


def _build_fallback_itinerary(
    req: TravelRequest,
    daily_food_per_person: float,
    follow_up: str | None,
) -> ItineraryOutput:
    key = req.destination.strip().lower()
    templates = None
    for dest_key, entries in CURATED_DESTINATIONS.items():
        if dest_key in key or key in dest_key:
            templates = entries
            break

    days: list[DayItinerary] = []
    rec_activities: list[str] = []
    prefs_label = ", ".join(req.travel_preferences)

    for day_idx in range(req.duration_days):
        day_date = req.departure_date + timedelta(days=day_idx)
        if templates is not None:
            tpl = templates[day_idx % len(templates)]
            theme = tpl["theme"]
            if day_idx == 0:
                theme = f"Arrival in {req.destination.title()} & {theme.split('&')[-1].strip()}"
            morning_data = tpl["morning"]
            afternoon_data = tpl["afternoon"]
            evening_data = tpl["evening"]
        else:
            pref_focus = req.travel_preferences[day_idx % len(req.travel_preferences)]
            theme = f"Day {day_idx + 1}: {req.destination.title()} {pref_focus.title()} Exploration"
            if day_idx == 0:
                theme = f"Arrival & Highlights of {req.destination.title()}"
            elif day_idx == req.duration_days - 1:
                theme = f"Local Gems & Departure from {req.destination.title()}"
            morning_data = (
                f"{req.destination.title()} Landmark Sightseeing",
                f"Start early exploring top attractions matching your interest in {pref_focus}.",
                f"Central {req.destination.title()}",
                200,
                250,
            )
            afternoon_data = (
                f"Local Culture & {pref_focus.title()} Experience",
                f"Enjoy local cuisine, markets, or scenic viewpoints in {req.destination.title()}.",
                f"Old Town, {req.destination.title()}",
                300,
                200,
            )
            evening_data = (
                "Sunset Promenade & Local Dining",
                "Unwind at a popular evening hangout, promenade, or night bazaar.",
                f"Downtown {req.destination.title()}",
                250,
                200,
            )

        scale = max(1, req.travelers)
        slots = [
            ActivitySlot(
                time_of_day="Morning",
                title=morning_data[0],
                description=morning_data[1],
                location=morning_data[2],
                estimated_cost_inr=round(morning_data[3] * scale, 0),
                transport_cost_inr=round(morning_data[4], 0),
            ),
            ActivitySlot(
                time_of_day="Afternoon",
                title=afternoon_data[0],
                description=afternoon_data[1],
                location=afternoon_data[2],
                estimated_cost_inr=round(afternoon_data[3] * scale, 0),
                transport_cost_inr=round(afternoon_data[4], 0),
            ),
            ActivitySlot(
                time_of_day="Evening",
                title=evening_data[0],
                description=evening_data[1],
                location=evening_data[2],
                estimated_cost_inr=round(evening_data[3] * scale, 0),
                transport_cost_inr=round(evening_data[4], 0),
            ),
        ]
        for s in slots:
            if s.title not in rec_activities:
                rec_activities.append(s.title)

        day_food = round(daily_food_per_person * scale, 0)
        days.append(
            DayItinerary(
                day_number=day_idx + 1,
                date_label=day_date.isoformat(),
                theme=theme,
                activities=slots,
                day_food_estimate_inr=day_food,
                day_total_inr=0.0,
            )
        )

    summary = (
        f"Created a {req.duration_days}-day {req.travel_type} itinerary for "
        f"{req.destination.title()} focused on {prefs_label}."
    )
    if follow_up:
        summary += f" Noted follow-up request: \"{follow_up}\"."

    result = ItineraryOutput(
        days=days,
        recommended_activities=rec_activities[:10],
        summary=summary,
        data_source="mock",
    )
    _recalculate_itinerary_totals(result)
    return result
