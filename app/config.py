"""
Application configuration.

All env-driven settings live here. Modules import `get_settings()` rather
than reading os.environ directly. This makes settings overridable in tests
(via `Settings(...)` constructor) and means we have one place to add a new
config key.

Loading order:
    1. .env file in project root (via python-dotenv)
    2. Process environment (overrides .env)
    3. Defaults baked into the dataclass

Validation happens at construction time — if a critical env var is missing
or malformed, we fail fast at startup rather than at first request.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class Settings:
    """Typed application settings. Frozen to prevent accidental mutation."""

    # --- OpenAI ---
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"
    # Determinism for the structural LLM calls (router, extractor). The reply
    # handlers override this with a small positive temperature for tone.
    openai_temperature: float = 0.0
    openai_timeout_seconds: float = 30.0
    openai_max_retries: int = 2

    # --- App behavior ---
    # Maximum total LLM calls per /chat request. Defensive cap — if we ever
    # exceed this we have a bug, not legitimate work.
    max_llm_calls_per_request: int = 5

    # Whether to use a mock LLM client instead of OpenAI. Set to True in
    # tests; False in production. The mock returns canned, deterministic
    # responses based on input shape.
    use_mock_llm: bool = False

    # --- Logging ---
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        """
        Build settings from environment. Looks for `.env` in project root.

        Required:
            OPENAI_API_KEY (or USE_MOCK_LLM=true)
        Optional:
            OPENAI_MODEL, OPENAI_TEMPERATURE, OPENAI_TIMEOUT_SECONDS,
            OPENAI_MAX_RETRIES, USE_MOCK_LLM, LOG_LEVEL,
            MAX_LLM_CALLS_PER_REQUEST
        """
        # load_dotenv is idempotent and silent if .env doesn't exist
        load_dotenv(PROJECT_ROOT / ".env")

        use_mock = _env_bool("USE_MOCK_LLM", default=False)
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()

        # If not mocking, we need a real-looking API key. We don't validate
        # the format strictly (OpenAI key prefixes change over time) but a
        # totally empty value with use_mock=False is a startup bug.
        if not use_mock and not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set and USE_MOCK_LLM is not true. "
                "Set one of these in your environment or .env file."
            )

        return cls(
            openai_api_key=api_key or "sk-mock",  # placeholder when mocking
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            openai_temperature=float(os.environ.get("OPENAI_TEMPERATURE", "0.0")),
            openai_timeout_seconds=float(os.environ.get("OPENAI_TIMEOUT_SECONDS", "30.0")),
            openai_max_retries=int(os.environ.get("OPENAI_MAX_RETRIES", "2")),
            max_llm_calls_per_request=int(os.environ.get("MAX_LLM_CALLS_PER_REQUEST", "5")),
            use_mock_llm=use_mock,
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
        )


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "y", "on")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Process-wide settings singleton. Cached so we read env once.

    To override in tests:
        get_settings.cache_clear()
        # then either monkey-patch env and call again, or pass Settings(...)
        # directly to constructors that accept it.
    """
    return Settings.from_env()
