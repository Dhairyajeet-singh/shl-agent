"""
Tests for app.config.

Settings is small but easy to break — its job is to fail loudly when env
is misconfigured, and to expose the right defaults otherwise.
"""

from __future__ import annotations

import os

import pytest

from app.config import Settings, _env_bool, get_settings


class TestEnvBool:
    @pytest.mark.parametrize("value,expected", [
        ("true", True), ("True", True), ("TRUE", True),
        ("1", True), ("yes", True), ("y", True), ("on", True),
        ("false", False), ("0", False), ("no", False),
        ("", False), ("random", False),
    ])
    def test_parses_common_truthy(self, value: str, expected: bool, monkeypatch):
        monkeypatch.setenv("FOO", value)
        assert _env_bool("FOO") is expected

    def test_unset_uses_default(self, monkeypatch):
        monkeypatch.delenv("FOO", raising=False)
        assert _env_bool("FOO", default=True) is True
        assert _env_bool("FOO", default=False) is False


class TestSettingsFromEnv:
    def test_requires_api_key_when_not_mocking(self, monkeypatch, tmp_path):
        # Isolate from any on-disk .env in the project root by pointing
        # the working directory at an empty temp dir while we test.
        monkeypatch.chdir(tmp_path)
        # Also patch PROJECT_ROOT so load_dotenv() inside from_env() can't
        # find the real .env file.
        from app import config as config_module
        monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("USE_MOCK_LLM", raising=False)
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            Settings.from_env()

    def test_mock_mode_does_not_require_key(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("USE_MOCK_LLM", "true")
        s = Settings.from_env()
        assert s.use_mock_llm is True
        # We still expose *some* key value to keep the OpenAI constructor
        # happy if someone instantiates it; it's never actually used.
        assert s.openai_api_key  # non-empty placeholder

    def test_defaults(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        # clear all others
        for k in ("OPENAI_MODEL", "OPENAI_TEMPERATURE", "OPENAI_TIMEOUT_SECONDS",
                  "OPENAI_MAX_RETRIES", "MAX_LLM_CALLS_PER_REQUEST",
                  "USE_MOCK_LLM", "LOG_LEVEL"):
            monkeypatch.delenv(k, raising=False)
        s = Settings.from_env()
        assert s.openai_model == "gpt-4o-mini"
        assert s.openai_temperature == 0.0
        assert s.openai_max_retries == 2
        assert s.use_mock_llm is False

    def test_overrides(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
        monkeypatch.setenv("OPENAI_TEMPERATURE", "0.5")
        monkeypatch.setenv("OPENAI_MAX_RETRIES", "5")
        s = Settings.from_env()
        assert s.openai_model == "gpt-4o"
        assert s.openai_temperature == 0.5
        assert s.openai_max_retries == 5

    def test_settings_frozen(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK_LLM", "true")
        s = Settings.from_env()
        with pytest.raises(Exception):
            s.openai_model = "different"  # type: ignore[misc]


class TestGetSettings:
    def test_caches(self, monkeypatch):
        # Clear LRU cache so this test is hermetic
        get_settings.cache_clear()
        monkeypatch.setenv("USE_MOCK_LLM", "true")
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2  # same instance — cache works
        get_settings.cache_clear()
