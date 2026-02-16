"""Configuration management using pydantic-settings.

Configuration is loaded from environment variables and can be overridden
at runtime via CLI arguments.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Application configuration loaded from environment variables.

    Environment variables are prefixed with LITELLM_ for API settings.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # LiteLLM API configuration
    litellm_url: str = Field(
        default="http://localhost:4000/v1",
        description="LiteLLM proxy base URL",
    )
    litellm_api_key: str = Field(
        default="sk-1234",
        description="LiteLLM API key",
    )
    litellm_model: str = Field(
        default="anthropic/claude-sonnet-4.5-20250929",
        description="Default model to use",
    )

    # Agent configuration
    cwd: Path = Field(
        default_factory=Path.cwd,
        description="Working directory for agent operations",
    )
    thinking_level: Literal["none", "low", "medium", "high"] = Field(
        default="medium",
        description="Extended thinking level",
    )
    continue_session: bool = Field(
        default=False,
        description="Whether to continue from the latest session",
    )
    session_id: str | None = Field(
        default=None,
        description="Specific session ID to resume",
    )

    # Session storage
    session_dir: Path = Field(
        default_factory=lambda: Path.home() / ".agent-dev" / "sessions",
        description="Directory for session storage",
    )

    def __init__(self, **data) -> None:  # type: ignore[no-untyped-def]
        """Initialize config and ensure session directory exists."""
        super().__init__(**data)
        self.session_dir.mkdir(parents=True, exist_ok=True)
