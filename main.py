"""Main FastAPI application entry point for TripMate AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from urllib.parse import quote_plus

# pyrefly: ignore[missing-import]
from fastapi import FastAPI, HTTPException, Request
# pyrefly: ignore[missing-import]
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
# pyrefly: ignore[missing-import]
from fastapi.staticfiles import StaticFiles
# pyrefly: ignore[missing-import]
from fastapi.templating import Jinja2Templates

from app.config import get_settings
from app.data.destinations import DESTINATIONS, find_destination, get_facets
from app.database import db_manager
from app.routes.auth_routes import router as auth_router
from app.routes.trip_routes import router as trip_router
from app.services.auth_service import clear_session_cookie, get_current_user

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize PostgreSQL & LangGraph checkpointer on startup; close on shutdown."""
    logger.info("Starting %s (%s mode)", settings.app_name, settings.app_env)
    db_manager.initialize()
    yield
    db_manager.close()
    logger.info("Stopped %s", settings.app_name)


app = FastAPI(
    title="TripMate AI",
    description=(
        "Intelligent Multi-Agent Travel Planning and Recommendation System "
        "powered by FastAPI, LangGraph, LangChain, Groq LLM, AviationStack, Tavily, and PostgreSQL."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Mount static assets and Jinja2 templates
STATIC_DIR.mkdir(parents=True, exist_ok=True)
(STATIC_DIR / "images").mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Register API routes
app.include_router(auth_router)
app.include_router(trip_router)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Catch unexpected errors without leaking stack traces or secrets."""
    logger.exception("Unhandled exception: %s", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred."},
    )


def _safe_bg_path(raw_bg: str | None, fallback_dest: str | None = None) -> str:
    """Allow only safe local image paths under /static/images/ (including places/)."""
    allowed_root = (STATIC_DIR / "images").resolve()
    if raw_bg:
        candidate = raw_bg.strip()
        if candidate.startswith("/static/images/") and ".." not in candidate and "\\" not in candidate:
            rel_path = candidate.removeprefix("/static/images/").split("?", 1)[0]
            target = (allowed_root / rel_path).resolve()
            if allowed_root in target.parents and target.is_file():
                return f"/static/images/{rel_path.replace(chr(92), '/')}"
    if fallback_dest:
        found = find_destination(fallback_dest)
        if found and found.get("image_url"):
            return found["image_url"]
    return ""


def _base_context(request: Request, active_page: str) -> dict:
    return {
        "request": request,
        "app_name": settings.app_name,
        "active_page": active_page,
        "db_connected": db_manager.connected,
        "integrations": settings.safe_status_summary(),
        "current_user": get_current_user(request),
    }


def _bento_context(request: Request) -> dict:
    """Populate featured cards, regions, top picks, landmarks, and favorites for the bento dashboard."""
    user = get_current_user(request)
    favorites = db_manager.get_favorites(user["email"]) if user else []
    history = db_manager.list_trip_history(limit=5)
    budget_left_k = 12
    if history:
        latest = history[0]
        diff = max(0, latest.budget_inr - latest.total_estimated_inr)
        budget_left_k = max(1, round(diff / 1000))

    featured_names = [
        "Goa",
        "Jaipur",
        "Kochi & Alleppey",
        "Manali",
        "Tirupati Balaji",
        "Bali",
        "Paris",
        "Dubai",
        "Santorini",
    ]
    featured = [d for d in DESTINATIONS if d["name"] in featured_names]
    featured.sort(key=lambda d: featured_names.index(d["name"]))

    top_pick_names = ["Golden Temple (Amritsar)", "Rishikesh", "Singapore"]
    top_picks = [d for d in DESTINATIONS if d["name"] in top_pick_names]

    landmark_names = [
        "Tirupati Balaji",
        "Agra & Varanasi",
        "Paris",
        "Dubai",
        "Kyoto",
        "Rome & Amalfi",
    ]
    landmarks = [d for d in DESTINATIONS if d["name"] in landmark_names]

    return {
        "bento_destinations": featured,
        "bento_regions": sorted({d["region"] for d in DESTINATIONS}),
        "bento_top_picks": top_picks or DESTINATIONS[:3],
        "bento_landmarks": landmarks or DESTINATIONS[:6],
        "bento_budget_left_k": budget_left_k,
        "user_favorites": favorites,
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home_page(request: Request) -> HTMLResponse:
    ctx = _base_context(request, "home")
    ctx.update(_bento_context(request))
    return templates.TemplateResponse(request, "index.html", ctx)


@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
def dashboard_page(request: Request) -> HTMLResponse:
    ctx = _base_context(request, "dashboard")
    ctx.update(_bento_context(request))
    return templates.TemplateResponse(request, "dashboard.html", ctx)


@app.get("/login", response_class=HTMLResponse, include_in_schema=False)
def login_page(request: Request) -> HTMLResponse:
    mode = request.query_params.get("mode", "user").lower()
    default_tab = "register" if mode == "register" else "user"
    next_url = request.query_params.get("next", "")
    ctx = _base_context(request, "login")
    ctx["default_tab"] = default_tab
    ctx["next_url"] = next_url if next_url.startswith("/") and not next_url.startswith("/admin") else ""
    ctx["auth_bg"] = "/static/images/goa-hero.jpg"
    return templates.TemplateResponse(request, "login.html", ctx)


@app.get("/logout", include_in_schema=False)
def logout_redirect() -> RedirectResponse:
    resp = RedirectResponse(url="/", status_code=303)
    clear_session_cookie(resp)
    return resp


@app.get("/hub", response_class=HTMLResponse, include_in_schema=False)
def hub_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "hub.html", _base_context(request, "hub"))


@app.get("/explore", response_class=HTMLResponse, include_in_schema=False)
def explore_page(request: Request) -> HTMLResponse:
    ctx = _base_context(request, "explore")
    ctx["destinations"] = DESTINATIONS
    ctx["facets"] = get_facets()
    ctx["total_count"] = len(DESTINATIONS)
    return templates.TemplateResponse(request, "explore.html", ctx)


@app.get("/planner", response_class=HTMLResponse, include_in_schema=False)
def planner_page(request: Request) -> HTMLResponse:
    history = db_manager.list_trip_history(limit=8)
    prefill_dest = request.query_params.get("dest", "").strip()
    raw_bg = request.query_params.get("bg", "").strip()
    effective_dest = prefill_dest or "Goa"
    ctx = _base_context(request, "planner")
    ctx["recent_trips"] = history
    ctx["prefill_dest"] = effective_dest
    ctx["active_bg"] = _safe_bg_path(raw_bg, effective_dest)
    return templates.TemplateResponse(request, "planner.html", ctx)


def _build_surface_transport(plan) -> dict:
    """Build indicative train & bus options alongside flight data for any travel plan."""
    if not plan:
        return {"trains": [], "buses": [], "dest_info": None}
    origin = plan.request.origin
    destination = plan.request.destination
    dest_info = find_destination(destination)
    dep_date = str(plan.request.departure_date)
    base_flight = (
        min(f.estimated_price_per_person_inr for f in plan.flight_research.flights)
        if plan.flight_research.flights
        else 3200.0
    )
    train_station = (
        dest_info["nearest_station"] if dest_info else f"{destination} Junction"
    )
    bus_stand = (
        dest_info["nearest_bus"] if dest_info else f"{destination} Central Bus Stand"
    )

    trains = [
        {
            "name": f"{origin} – {destination} Superfast Express",
            "number": "12741",
            "travel_class": "3A AC / Sleeper",
            "departure_station": f"{origin} Junction",
            "departure_time": f"{dep_date} 18:15",
            "arrival_station": train_station,
            "arrival_time": "Next Day 06:40",
            "duration": "12h 25m (est.)",
            "fare_inr": round(max(450.0, base_flight * 0.28), -1),
            "note": "Budget-friendly overnight rail option; verify live seats on IRCTC.",
        },
        {
            "name": f"Vande Bharat / Shatabdi Style Express",
            "number": "20833",
            "travel_class": "AC Chair Car / 2A",
            "departure_station": f"{origin} Central",
            "departure_time": f"{dep_date} 06:00",
            "arrival_station": train_station,
            "arrival_time": f"{dep_date} 14:15",
            "duration": "8h 15m (est.)",
            "fare_inr": round(max(780.0, base_flight * 0.44), -1),
            "note": "Faster daytime rail alternative with scenic views.",
        },
    ]

    buses = [
        {
            "operator": "State RTC / Garib Rath Volvo AC",
            "service_type": "AC Multi-Axle Seater / Semi-Sleeper",
            "boarding": f"{origin} Central Bus Stand",
            "departure_time": f"{dep_date} 20:30",
            "drop_off": bus_stand,
            "arrival_time": "Next Day 08:15",
            "duration": "11h 45m (est.)",
            "fare_inr": round(max(420.0, base_flight * 0.24), -1),
            "note": "Reliable public/intercity coach with direct highway connectivity.",
        },
        {
            "operator": "Private AC Sleeper Coach (Sample)",
            "service_type": "AC Sleeper (2+1 Berth)",
            "boarding": f"{origin} City Pickup Points",
            "departure_time": f"{dep_date} 21:45",
            "drop_off": bus_stand,
            "arrival_time": "Next Day 09:00",
            "duration": "11h 15m (est.)",
            "fare_inr": round(max(650.0, base_flight * 0.34), -1),
            "note": "Comfortable overnight berth option with flexible city pickups.",
        },
    ]
    return {"trains": trains, "buses": buses, "dest_info": dest_info}


@app.get("/results", response_class=HTMLResponse, include_in_schema=False)
def results_landing(request: Request) -> HTMLResponse:
    history = db_manager.list_trip_history(limit=10)
    latest_plan = (
        db_manager.get_trip_plan(history[0].thread_id) if history else None
    )
    ctx = _base_context(request, "results")
    ctx["plan"] = latest_plan
    ctx["history"] = history
    ctx["surface_transport"] = _build_surface_transport(latest_plan)
    return templates.TemplateResponse(request, "results.html", ctx)


@app.get("/results/{thread_id}", response_class=HTMLResponse, include_in_schema=False)
def results_page(request: Request, thread_id: str) -> HTMLResponse:
    plan = db_manager.get_trip_plan(thread_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Travel plan session not found.")
    history = db_manager.list_trip_history(limit=10)
    ctx = _base_context(request, "results")
    ctx["plan"] = plan
    ctx["history"] = history
    ctx["surface_transport"] = _build_surface_transport(plan)
    return templates.TemplateResponse(request, "results.html", ctx)


@app.get("/about", response_class=HTMLResponse, include_in_schema=False)
def about_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "about.html", _base_context(request, "about"))


@app.get("/contact", response_class=HTMLResponse, include_in_schema=False)
def contact_page(request: Request) -> HTMLResponse:
    ctx = _base_context(request, "contact")
    ctx["feedback_list"] = db_manager.list_contact_messages(limit=12)
    return templates.TemplateResponse(request, "contact.html", ctx)
