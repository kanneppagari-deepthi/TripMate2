"""PostgreSQL persistence layer and LangGraph checkpointer manager.

Strictly uses PostgreSQL (psycopg3 + ConnectionPool + langgraph-checkpoint-postgres)
when reachable. If PostgreSQL is unavailable and ALLOW_MOCK_FALLBACK=true, falls back
to a clearly-labelled in-memory store and MemorySaver so local demos and tests work
without falsely claiming PostgreSQL connectivity.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any, Literal, Optional

# pyrefly: ignore[missing-import]
from langgraph.checkpoint.memory import MemorySaver

from app.config import get_settings
from app.schemas import TravelPlanResponse, TripHistoryItem

logger = logging.getLogger(__name__)

try:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool
    from langgraph.checkpoint.postgres import PostgresSaver

    PSYCOPG_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    psycopg = None  # type: ignore[assignment]
    dict_row = None  # type: ignore[assignment]
    ConnectionPool = None  # type: ignore[assignment]
    PostgresSaver = None  # type: ignore[assignment]
    PSYCOPG_AVAILABLE = False


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS travel_sessions (
    thread_id TEXT PRIMARY KEY,
    origin TEXT NOT NULL,
    destination TEXT NOT NULL,
    departure_date DATE NOT NULL,
    return_date DATE NOT NULL,
    travelers INTEGER NOT NULL,
    budget_inr DOUBLE PRECISION NOT NULL,
    accommodation_preference TEXT,
    travel_type TEXT,
    travel_preferences JSONB NOT NULL DEFAULT '[]'::jsonb,
    request_payload JSONB NOT NULL,
    plan_payload JSONB NOT NULL,
    conversation_history JSONB NOT NULL DEFAULT '[]'::jsonb,
    overall_data_source TEXT NOT NULL,
    total_estimated_inr DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS contact_messages (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    subject TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_users (
    email TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user',
    location TEXT NOT NULL DEFAULT 'India',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS user_favorites (
    email TEXT NOT NULL,
    destination TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (email, destination)
);

CREATE INDEX IF NOT EXISTS idx_travel_sessions_created_at
    ON travel_sessions (created_at DESC);
"""


class DatabaseManager:
    """Manages PostgreSQL connections, session storage, and LangGraph checkpointing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pool: Optional[Any] = None
        self.checkpointer: Any = MemorySaver()
        self.connected: bool = False
        self.persistence_mode: Literal["postgresql", "in-memory-fallback"] = (
            "in-memory-fallback"
        )
        self.checkpoint_backend: Literal["postgresql", "memory-fallback"] = (
            "memory-fallback"
        )
        self._memory_sessions: dict[str, dict[str, Any]] = {}
        self._memory_contacts: list[dict[str, Any]] = []
        self._memory_users: dict[str, dict[str, Any]] = {}
        self._memory_favorites: dict[str, set[str]] = {}
        self._last_error: Optional[str] = None
        self._seed_default_users_memory()

    def _seed_default_users_memory(self) -> None:
        from app.services.auth_service import hash_password

        settings = get_settings()
        now_iso = datetime.now(timezone.utc).isoformat()
        admin_email = settings.admin_email.strip().lower()
        demo_email = settings.demo_user_email.strip().lower()
        if admin_email not in self._memory_users:
            self._memory_users[admin_email] = {
                "email": admin_email,
                "name": settings.admin_name,
                "password_hash": hash_password(settings.admin_password),
                "role": "admin",
                "location": "Hyderabad, India",
                "created_at": now_iso,
            }
        if demo_email not in self._memory_users:
            self._memory_users[demo_email] = {
                "email": demo_email,
                "name": settings.demo_user_name,
                "password_hash": hash_password(settings.demo_user_password),
                "role": "user",
                "location": "Hyderabad, India",
                "created_at": now_iso,
            }

    def _seed_default_users_pg(self, conn: Any) -> None:
        from app.services.auth_service import hash_password

        settings = get_settings()
        defaults = [
            (
                settings.admin_email.strip().lower(),
                settings.admin_name,
                hash_password(settings.admin_password),
                "admin",
                "Hyderabad, India",
            ),
            (
                settings.demo_user_email.strip().lower(),
                settings.demo_user_name,
                hash_password(settings.demo_user_password),
                "user",
                "Hyderabad, India",
            ),
        ]
        for email, name, pw_hash, role, location in defaults:
            conn.execute(
                """
                INSERT INTO app_users (email, name, password_hash, role, location)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (email) DO NOTHING;
                """,
                (email, name, pw_hash, role, location),
            )

    def initialize(self) -> None:
        """Attempt PostgreSQL initialization and checkpoint table setup."""
        settings = get_settings()
        if not PSYCOPG_AVAILABLE:
            self._last_error = "psycopg or langgraph-checkpoint-postgres not installed."
            logger.warning("%s Using in-memory fallback.", self._last_error)
            return

        dsn = settings.resolved_database_url
        try:
            pool = ConnectionPool(
                conninfo=dsn,
                min_size=1,
                max_size=10,
                timeout=3.0,
                kwargs={"autocommit": True, "row_factory": dict_row},
                open=False,
            )
            pool.open(wait=True, timeout=3.0)
            with pool.connection() as conn:
                conn.execute(SCHEMA_SQL)
                self._seed_default_users_pg(conn)

            saver = PostgresSaver(pool)
            saver.setup()

            with self._lock:
                self.pool = pool
                self.checkpointer = saver
                self.connected = True
                self.persistence_mode = "postgresql"
                self.checkpoint_backend = "postgresql"
                self._last_error = None
            logger.info("Connected to PostgreSQL and initialized LangGraph PostgresSaver.")
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: PostgreSQL unavailable"
            logger.warning(
                "PostgreSQL connection failed (%s). Falling back to in-memory storage=%s",
                type(exc).__name__,
                settings.allow_mock_fallback,
            )
            if not settings.allow_mock_fallback:
                raise RuntimeError(
                    "PostgreSQL is required (ALLOW_MOCK_FALLBACK=false) but unreachable."
                ) from exc
            with self._lock:
                self.pool = None
                self.checkpointer = MemorySaver()
                self.connected = False
                self.persistence_mode = "in-memory-fallback"
                self.checkpoint_backend = "memory-fallback"

    def close(self) -> None:
        """Cleanly close the PostgreSQL pool on shutdown."""
        with self._lock:
            if self.pool is not None:
                try:
                    self.pool.close()
                except Exception:  # noqa: BLE001
                    pass
                self.pool = None
            self.connected = False

    def ping(self) -> bool:
        """Verify live PostgreSQL connectivity."""
        if not self.connected or self.pool is None:
            return False
        try:
            with self.pool.connection() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:  # noqa: BLE001
            return False

    def save_trip_plan(self, plan: TravelPlanResponse) -> None:
        """Persist or update a generated travel plan by thread_id."""
        req = plan.request
        request_json = req.model_dump(mode="json")
        plan_json = plan.model_dump(mode="json")
        history_json = plan.conversation_history
        total_est = plan.final_recommendation.budget_breakdown.total_estimated_inr

        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO travel_sessions (
                        thread_id, origin, destination, departure_date, return_date,
                        travelers, budget_inr, accommodation_preference, travel_type,
                        travel_preferences, request_payload, plan_payload,
                        conversation_history, overall_data_source, total_estimated_inr,
                        created_at, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s::jsonb, %s::jsonb, %s::jsonb,
                        %s::jsonb, %s, %s,
                        %s, NOW()
                    )
                    ON CONFLICT (thread_id) DO UPDATE SET
                        origin = EXCLUDED.origin,
                        destination = EXCLUDED.destination,
                        departure_date = EXCLUDED.departure_date,
                        return_date = EXCLUDED.return_date,
                        travelers = EXCLUDED.travelers,
                        budget_inr = EXCLUDED.budget_inr,
                        accommodation_preference = EXCLUDED.accommodation_preference,
                        travel_type = EXCLUDED.travel_type,
                        travel_preferences = EXCLUDED.travel_preferences,
                        request_payload = EXCLUDED.request_payload,
                        plan_payload = EXCLUDED.plan_payload,
                        conversation_history = EXCLUDED.conversation_history,
                        overall_data_source = EXCLUDED.overall_data_source,
                        total_estimated_inr = EXCLUDED.total_estimated_inr,
                        updated_at = NOW();
                    """,
                    (
                        plan.thread_id,
                        req.origin,
                        req.destination,
                        req.departure_date,
                        req.return_date,
                        req.travelers,
                        req.budget_inr,
                        req.accommodation_preference,
                        req.travel_type,
                        json.dumps(req.travel_preferences),
                        json.dumps(request_json),
                        json.dumps(plan_json),
                        json.dumps(history_json),
                        plan.overall_data_source,
                        total_est,
                        plan.created_at,
                    ),
                )
            return

        with self._lock:
            self._memory_sessions[plan.thread_id] = {
                "thread_id": plan.thread_id,
                "origin": req.origin,
                "destination": req.destination,
                "departure_date": req.departure_date.isoformat(),
                "return_date": req.return_date.isoformat(),
                "travelers": req.travelers,
                "budget_inr": req.budget_inr,
                "total_estimated_inr": total_est,
                "overall_data_source": plan.overall_data_source,
                "created_at": plan.created_at.isoformat(),
                "plan_payload": plan_json,
            }

    def get_trip_plan(self, thread_id: str) -> Optional[TravelPlanResponse]:
        """Retrieve a previously saved travel plan by thread_id."""
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                row = conn.execute(
                    "SELECT plan_payload FROM travel_sessions WHERE thread_id = %s",
                    (thread_id,),
                ).fetchone()
            if not row:
                return None
            payload = row["plan_payload"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            return TravelPlanResponse.model_validate(payload)

        with self._lock:
            entry = self._memory_sessions.get(thread_id)
        if not entry:
            return None
        return TravelPlanResponse.model_validate(entry["plan_payload"])

    def list_trip_history(self, limit: int = 25) -> list[TripHistoryItem]:
        """List recent travel planning sessions."""
        safe_limit = max(1, min(limit, 100))
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT thread_id, origin, destination, departure_date, return_date,
                           travelers, budget_inr, total_estimated_inr,
                           overall_data_source, created_at
                    FROM travel_sessions
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (safe_limit,),
                ).fetchall()
            return [
                TripHistoryItem(
                    thread_id=r["thread_id"],
                    origin=r["origin"],
                    destination=r["destination"],
                    departure_date=str(r["departure_date"]),
                    return_date=str(r["return_date"]),
                    travelers=int(r["travelers"]),
                    budget_inr=float(r["budget_inr"]),
                    total_estimated_inr=float(r["total_estimated_inr"]),
                    overall_data_source=str(r["overall_data_source"]),
                    created_at=(
                        r["created_at"].isoformat()
                        if hasattr(r["created_at"], "isoformat")
                        else str(r["created_at"])
                    ),
                )
                for r in rows
            ]

        with self._lock:
            items = list(self._memory_sessions.values())
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return [
            TripHistoryItem(
                thread_id=item["thread_id"],
                origin=item["origin"],
                destination=item["destination"],
                departure_date=item["departure_date"],
                return_date=item["return_date"],
                travelers=item["travelers"],
                budget_inr=item["budget_inr"],
                total_estimated_inr=item["total_estimated_inr"],
                overall_data_source=item["overall_data_source"],
                created_at=item["created_at"],
            )
            for item in items[:safe_limit]
        ]

    def save_contact_message(
        self, name: str, email: str, subject: str, message: str
    ) -> dict[str, Any]:
        """Store contact form submission."""
        created_at = datetime.now(timezone.utc).isoformat()
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                row = conn.execute(
                    """
                    INSERT INTO contact_messages (name, email, subject, message)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id, created_at
                    """,
                    (name, email, subject, message),
                ).fetchone()
            return {
                "id": row["id"],
                "created_at": row["created_at"].isoformat(),
                "storage": "postgresql",
            }

        with self._lock:
            record = {
                "id": len(self._memory_contacts) + 1,
                "name": name,
                "email": email,
                "subject": subject,
                "message": message,
                "created_at": created_at,
                "storage": "in-memory-fallback",
            }
            self._memory_contacts.append(record)
        return {
            "id": record["id"],
            "created_at": record["created_at"],
            "storage": "in-memory-fallback",
        }

    def status_message(self) -> str:
        if self.connected:
            return "PostgreSQL connected with LangGraph PostgresSaver checkpointing active."
        return (
            "PostgreSQL is unreachable; running with clearly-labelled in-memory "
            "fallback storage and MemorySaver checkpointing for local testing."
        )

    # --- User, Auth, Favorites & Admin Queries ---

    def get_user_by_email(self, email: str) -> Optional[dict[str, Any]]:
        clean = email.strip().lower()
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                row = conn.execute(
                    "SELECT email, name, password_hash, role, location, created_at FROM app_users WHERE email = %s",
                    (clean,),
                ).fetchone()
            if not row:
                return None
            return {
                "email": row["email"],
                "name": row["name"],
                "password_hash": row["password_hash"],
                "role": row["role"],
                "location": row["location"],
                "created_at": row["created_at"].isoformat()
                if hasattr(row["created_at"], "isoformat")
                else str(row["created_at"]),
            }
        with self._lock:
            user = self._memory_users.get(clean)
            return dict(user) if user else None

    def create_user(
        self,
        email: str,
        name: str,
        password_hash: str,
        location: str = "India",
        role: str = "user",
    ) -> dict[str, Any]:
        clean = email.strip().lower()
        now_iso = datetime.now(timezone.utc).isoformat()
        if self.get_user_by_email(clean) is not None:
            raise ValueError("An account with this email already exists.")
        safe_role = "user" if role != "admin" else "admin"
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO app_users (email, name, password_hash, role, location)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (clean, name.strip(), password_hash, safe_role, location.strip() or "India"),
                )
        else:
            with self._lock:
                self._memory_users[clean] = {
                    "email": clean,
                    "name": name.strip(),
                    "password_hash": password_hash,
                    "role": safe_role,
                    "location": location.strip() or "India",
                    "created_at": now_iso,
                }
        return {
            "email": clean,
            "name": name.strip(),
            "role": safe_role,
            "location": location.strip() or "India",
            "created_at": now_iso,
        }

    def list_users_safe(self) -> list[dict[str, Any]]:
        """List all registered accounts without exposing password hashes."""
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                rows = conn.execute(
                    "SELECT email, name, role, location, created_at FROM app_users ORDER BY created_at DESC"
                ).fetchall()
            return [
                {
                    "email": r["email"],
                    "name": r["name"],
                    "role": r["role"],
                    "location": r["location"],
                    "created_at": r["created_at"].isoformat()
                    if hasattr(r["created_at"], "isoformat")
                    else str(r["created_at"]),
                }
                for r in rows
            ]
        with self._lock:
            items = list(self._memory_users.values())
        items.sort(key=lambda u: u["created_at"], reverse=True)
        return [
            {
                "email": u["email"],
                "name": u["name"],
                "role": u["role"],
                "location": u["location"],
                "created_at": u["created_at"],
            }
            for u in items
        ]

    def list_contact_messages(self, limit: int = 25) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 100))
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, name, email, subject, message, created_at
                    FROM contact_messages
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (safe_limit,),
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "email": r["email"],
                    "subject": r["subject"],
                    "message": r["message"],
                    "created_at": r["created_at"].isoformat()
                    if hasattr(r["created_at"], "isoformat")
                    else str(r["created_at"]),
                }
                for r in rows
            ]
        with self._lock:
            items = list(reversed(self._memory_contacts))
        return items[:safe_limit]

    def get_favorites(self, email: str) -> list[str]:
        clean = email.strip().lower()
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                rows = conn.execute(
                    "SELECT destination FROM user_favorites WHERE email = %s ORDER BY created_at DESC",
                    (clean,),
                ).fetchall()
            return [r["destination"] for r in rows]
        with self._lock:
            return sorted(self._memory_favorites.get(clean, set()))

    def toggle_favorite(self, email: str, destination: str) -> tuple[bool, list[str]]:
        clean = email.strip().lower()
        dest = destination.strip()
        if self.connected and self.pool is not None:
            with self.pool.connection() as conn:
                existing = conn.execute(
                    "SELECT 1 FROM user_favorites WHERE email = %s AND destination = %s",
                    (clean, dest),
                ).fetchone()
                if existing:
                    conn.execute(
                        "DELETE FROM user_favorites WHERE email = %s AND destination = %s",
                        (clean, dest),
                    )
                    added = False
                else:
                    conn.execute(
                        "INSERT INTO user_favorites (email, destination) VALUES (%s, %s)",
                        (clean, dest),
                    )
                    added = True
            return added, self.get_favorites(clean)
        with self._lock:
            favs = self._memory_favorites.setdefault(clean, set())
            if dest in favs:
                favs.remove(dest)
                added = False
            else:
                favs.add(dest)
                added = True
            return added, sorted(favs)


db_manager = DatabaseManager()
