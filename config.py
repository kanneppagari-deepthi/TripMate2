"""Application configuration loaded securely from environment variables."""

from functools import lru_cache
from typing import Optional

# pyrefly: ignore[missing-import]
from pydantic import Field
# pyrefly: ignore[missing-import]
from pydantic_settings import BaseSettings, SettingsConfigDict


def _is_placeholder(value: Optional[str]) -> bool:
    if not value:
        return True
    cleaned = value.strip().lower()
    return (
        not cleaned
        or cleaned.startswith("your_")
        or "changeme" in cleaned
        or "placeholder" in cleaned
    )


class Settings(BaseSettings):
    """Centralized settings for TripMate AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "TripMate AI"
    app_env: str = "development"
    app_debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # Groq LLM
    groq_api_key: Optional[str] = Field(default=None)
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = 0.3
    groq_max_retries: int = 2

    # AviationStack API
    aviationstack_api_key: Optional[str] = Field(default=None)
    aviationstack_base_url: str = "http://api.aviationstack.com/v1"

    # Tavily Search API
    tavily_api_key: Optional[str] = Field(default=None)
    tavily_max_results: int = 6

    # PostgreSQL Database
    postgres_user: str = "tripmate"
    postgres_password: str = "tripmate_secure_password"
    postgres_db: str = "tripmate_db"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_url: Optional[str] = Field(default=None)

    # Authentication & Role Access (override in .env for production!)
    auth_secret_key: str = "tripmate-dev-secret-change-in-production-2026"
    auth_cookie_name: str = "tripmate_session"
    auth_session_hours: int = 24
    admin_email: str = "admin@tripmate.ai"
    admin_password: str = "Admin@123"
    admin_name: str = "TripMate Admin"
    demo_user_email: str = "user@tripmate.ai"
    demo_user_password: str = "User@123"
    demo_user_name: str = "Demo Traveler"

    # Mock / Fallback behavior
    use_mock_data: bool = False
    allow_mock_fallback: bool = True

    @property
    def resolved_database_url(self) -> str:
        """Return explicit DATABASE_URL or build one from individual Postgres vars."""
        if self.database_url and not _is_placeholder(self.database_url):
            return self.database_url
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def groq_configured(self) -> bool:
        return not self.use_mock_data and not _is_placeholder(self.groq_api_key)

    @property
    def aviation_configured(self) -> bool:
        return not self.use_mock_data and not _is_placeholder(self.aviationstack_api_key)

    @property
    def tavily_configured(self) -> bool:
        return not self.use_mock_data and not _is_placeholder(self.tavily_api_key)

    def safe_status_summary(self) -> dict[str, bool]:
        """Expose only boolean configuration flags, never credentials."""
        return {
            "groq_configured": self.groq_configured,
            "aviationstack_configured": self.aviation_configured,
            "tavily_configured": self.tavily_configured,
            "use_mock_data": self.use_mock_data,
            "allow_mock_fallback": self.allow_mock_fallback,
        }


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
