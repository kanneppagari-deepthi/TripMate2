"""Authentication and Favorites API endpoints for TripMate AI."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from app.database import db_manager
from app.services.auth_service import (
    clear_session_cookie,
    get_current_user,
    hash_password,
    set_session_cookie,
    verify_password,
)

router = APIRouter(tags=["Authentication"])


class RegisterInput(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)
    location: str = Field(default="Hyderabad, India", max_length=100)


class LoginInput(BaseModel):
    email: str = Field(..., min_length=4, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


class FavoriteToggleInput(BaseModel):
    destination: str = Field(..., min_length=2, max_length=100)


@router.post("/api/auth/register", status_code=status.HTTP_201_CREATED)
def register_user(payload: RegisterInput, response: Response) -> dict[str, Any]:
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    try:
        user = db_manager.create_user(
            email=email,
            name=payload.name.strip(),
            password_hash=hash_password(payload.password),
            location=payload.location.strip() or "India",
            role="user",
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    set_session_cookie(response, user)
    return {"status": "registered", "user": user}


@router.post("/api/auth/login")
def login_user(payload: LoginInput, response: Response) -> dict[str, Any]:
    email = payload.email.strip().lower()
    record = db_manager.get_user_by_email(email)
    if not record or not verify_password(payload.password, record["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    safe_user = {
        "email": record["email"],
        "name": record["name"],
        "role": record["role"],
        "location": record["location"],
    }
    set_session_cookie(response, safe_user)
    return {"status": "authenticated", "user": safe_user}


@router.post("/api/auth/logout")
def logout_user(response: Response) -> dict[str, str]:
    clear_session_cookie(response)
    return {"status": "logged_out"}


@router.get("/api/auth/me")
def auth_me(request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    if not user:
        return {"authenticated": False, "user": None}
    return {
        "authenticated": True,
        "user": {
            "email": user["email"],
            "name": user["name"],
            "role": user["role"],
            "location": user.get("location", "India"),
        },
        "favorites": db_manager.get_favorites(user["email"]),
    }


@router.get("/api/favorites")
def list_favorites(request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    if not user:
        return {"authenticated": False, "favorites": []}
    return {"authenticated": True, "favorites": db_manager.get_favorites(user["email"])}


@router.post("/api/favorites/toggle")
def toggle_favorite(payload: FavoriteToggleInput, request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Please log in to save favorite destinations to your account.",
        )
    added, favorites = db_manager.toggle_favorite(user["email"], payload.destination)
    return {"added": added, "destination": payload.destination, "favorites": favorites}
