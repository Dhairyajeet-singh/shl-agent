"""
LLM client abstraction.

The rest of the app talks to `LLMClient`, never to `openai` directly. This
gives us:

    1. Testability — tests inject a `MockLLMClient` with canned responses.
    2. Provider portability — swap OpenAI for any other chat-completions-
       shaped API by writing one new class.
    3. A single place for retry, timeout, and JSON-parse defenses.

The interface is intentionally narrow: three methods that map to the three
*shapes* of LLM call we make in this agent.

    classify(prompt, allowed) -> str
        One-of-N classification. Returns a single token from `allowed`.
        Used by: router (clarify/recommend/refine/compare/refuse).

    extract_json(prompt, schema_hint) -> dict
        Structured JSON output. Used by: constraint extractor, recommend/
        refine/compare handlers when they need to return both a reply
        and a list of names.

    chat(prompt, temperature) -> str
        Free-form text generation. Used by: clarify handler (writes a
        natural-sounding question).

We deliberately do NOT expose `temperature`, `messages list`, `seed`, etc.
on the public interface. The handler decides which shape of call it
needs; the client decides how to ask the model.
"""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable

from app.config import Settings, get_settings

logger = logging.getLogger("shl-agent.llm")


class LLMError(Exception):
    """Raised when the LLM call fails after retries, or returns unparseable output."""


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LLMCall:
    """Diagnostic record of one LLM call. Useful in tests and logs."""
    kind: str           # "classify" | "extract_json" | "chat"
    system: str
    user: str
    response: str
    latency_ms: float


class LLMClient(ABC):
    """Abstract interface; see module docstring."""

    @abstractmethod
    def classify(
        self,
        system: str,
        user: str,
        allowed: Iterable[str],
        default: str,
    ) -> str:
        """
        Return one token from `allowed`. If the model returns something
        unparseable, return `default` (do not raise — classification is
        used in routing and we want graceful degradation).
        """
        ...

    @abstractmethod
    def extract_json(
        self,
        system: str,
        user: str,
    ) -> dict:
        """
        Return a dict parsed from a JSON-mode response. Raises LLMError if
        the model produces invalid JSON after one retry.
        """
        ...

    @abstractmethod
    def chat(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> str:
        """
        Return a free-form text response. Use only for prose generation
        where structure isn't needed (e.g., the clarify question).
        """
        ...


# ---------------------------------------------------------------------------
# OpenAI implementation
# ---------------------------------------------------------------------------

class OpenAIClient(LLMClient):
    """
    Concrete client backed by the openai SDK.

    Retry policy:
        Transient errors (timeouts, 5xx, rate-limits) are retried with
        exponential backoff up to `max_retries` times. 4xx errors are
        not retried — they're our bug.
    """

    # Errors we'll retry. Imported lazily to avoid hard-binding to a
    # specific openai SDK version at module-load time.
    _RETRY_EXC_NAMES = frozenset({
        "APITimeoutError",
        "APIConnectionError",
        "RateLimitError",
        "InternalServerError",
    })

    def __init__(self, settings: Settings | None = None) -> None:
        from openai import OpenAI
        self.settings = settings or get_settings()
        self._openai = OpenAI(
            api_key=self.settings.openai_api_key,
            timeout=self.settings.openai_timeout_seconds,
        )

    # --- public API ----------------------------------------------------

    def classify(
        self,
        system: str,
        user: str,
        allowed: Iterable[str],
        default: str,
    ) -> str:
        allowed_set = {a.strip().lower() for a in allowed}
        if default.lower() not in allowed_set:
            raise ValueError(f"default {default!r} not in allowed {allowed_set}")

        raw = self._call(
            system=system,
            user=user,
            temperature=0.0,
            json_mode=False,
            # Short ceiling — we want a token, not a sentence.
            max_tokens=20,
        )
        # Be permissive in parsing — model might say "clarify." or "Clarify"
        cleaned = raw.strip().lower().rstrip(".,:;!?\"'")
        # First-word fallback: "clarify because the user has not given..."
        # We only look at the first word.
        first = cleaned.split()[0] if cleaned.split() else ""
        if first in allowed_set:
            return first
        # Sometimes the model wraps in backticks or quotes
        for token in re.findall(r"[a-z_]+", cleaned):
            if token in allowed_set:
                return token
        logger.warning(
            "classify: model output %r did not match any of %s; using default %r",
            raw[:80], allowed_set, default,
        )
        return default

    def extract_json(self, system: str, user: str) -> dict:
        # One retry on parse failure. Some models occasionally wrap JSON
        # in prose despite JSON-mode; we re-ask with a stricter nudge.
        for attempt in (0, 1):
            raw = self._call(
                system=system,
                user=user,
                temperature=0.0,
                json_mode=True,
                max_tokens=1500,
            )
            try:
                return json.loads(raw)
            except json.JSONDecodeError as e:
                # Try to salvage by extracting the first {...} block.
                # Cheap and frequently rescues the call without re-asking.
                block = _first_json_object(raw)
                if block is not None:
                    return block
                if attempt == 0:
                    logger.warning("extract_json: bad JSON on attempt 1, retrying. err=%s", e)
                    user = user + "\n\nIMPORTANT: respond ONLY with a JSON object, nothing else."
                    continue
                raise LLMError(f"model did not return valid JSON: {raw[:200]!r}") from e
        # Unreachable, satisfies type checker
        raise LLMError("unreachable")

    def chat(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> str:
        return self._call(
            system=system,
            user=user,
            temperature=temperature if temperature is not None else 0.3,
            json_mode=False,
            max_tokens=400,
        )

    # --- internals -----------------------------------------------------

    def _call(
        self,
        system: str,
        user: str,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
    ) -> str:
        """Single chat-completions call with retry. Returns the raw assistant content."""
        last_exc: Exception | None = None
        for attempt in range(self.settings.openai_max_retries + 1):
            try:
                t0 = time.perf_counter()
                kwargs: dict[str, Any] = {
                    "model": self.settings.openai_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = self._openai.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000
                content = resp.choices[0].message.content or ""
                logger.debug(
                    "openai call: model=%s tokens<=%d temp=%.2f latency=%.0fms",
                    self.settings.openai_model, max_tokens, temperature, latency_ms,
                )
                return content
            except Exception as e:
                last_exc = e
                # Decide whether to retry based on exception class name —
                # avoids hard-importing openai exception classes which
                # have moved around between SDK versions.
                name = type(e).__name__
                if name not in self._RETRY_EXC_NAMES:
                    logger.error("openai call failed (no retry): %s: %s", name, e)
                    raise LLMError(f"openai call failed: {e}") from e
                if attempt >= self.settings.openai_max_retries:
                    logger.error("openai call failed after %d retries: %s", attempt, e)
                    raise LLMError(f"openai call failed after retries: {e}") from e
                backoff = 0.5 * (2 ** attempt)
                logger.warning(
                    "openai call transient error (%s), retry %d in %.1fs",
                    name, attempt + 1, backoff,
                )
                time.sleep(backoff)
        # Unreachable
        raise LLMError(f"unreachable: {last_exc}")


def _first_json_object(text: str) -> dict | None:
    """
    Salvage a JSON object embedded in prose. Returns None if no balanced
    {...} can be extracted. Handles nested braces correctly via a depth count.
    """
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# Mock implementation — used by tests and `USE_MOCK_LLM=true`
# ---------------------------------------------------------------------------

class MockLLMClient(LLMClient):
    """
    Deterministic mock for tests and offline runs.

    Behavior:
        - classify(): can be programmed via `set_classification(intent)`.
          Defaults to "clarify" if not set, which is the safest agent
          default ("when in doubt, ask").
        - extract_json(): can be programmed via `set_json(payload)`.
          Defaults to an empty constraint object.
        - chat(): returns a deterministic placeholder string. Tests that
          care about the text override via `set_chat_reply(s)`.

    Each call is recorded in `.calls` (a list of LLMCall) so tests can
    assert what the agent asked for.
    """

    def __init__(self) -> None:
        self.calls: list[LLMCall] = []
        self._classification_queue: list[str] = []
        self._json_queue: list[dict] = []
        self._chat_queue: list[str] = []

    # --- programming the mock from tests --------------------------------

    def set_classification(self, *values: str) -> None:
        """Queue one or more classify() return values, in order."""
        self._classification_queue.extend(values)

    def set_json(self, *values: dict) -> None:
        """Queue one or more extract_json() return values, in order."""
        self._json_queue.extend(values)

    def set_chat_reply(self, *values: str) -> None:
        """Queue one or more chat() return values, in order."""
        self._chat_queue.extend(values)

    def reset(self) -> None:
        self.calls.clear()
        self._classification_queue.clear()
        self._json_queue.clear()
        self._chat_queue.clear()

    # --- the public interface -------------------------------------------

    def classify(
        self,
        system: str,
        user: str,
        allowed: Iterable[str],
        default: str,
    ) -> str:
        if self._classification_queue:
            value = self._classification_queue.pop(0)
        else:
            value = default
        self.calls.append(LLMCall(kind="classify", system=system, user=user, response=value, latency_ms=0.0))
        return value

    def extract_json(self, system: str, user: str) -> dict:
        if self._json_queue:
            value = self._json_queue.pop(0)
        else:
            value = {}
        self.calls.append(LLMCall(kind="extract_json", system=system, user=user, response=json.dumps(value), latency_ms=0.0))
        return value

    def chat(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> str:
        if self._chat_queue:
            value = self._chat_queue.pop(0)
        else:
            value = "[mock chat reply]"
        self.calls.append(LLMCall(kind="chat", system=system, user=user, response=value, latency_ms=0.0))
        return value


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_llm_client(settings: Settings | None = None) -> LLMClient:
    """Return an OpenAI or Mock client depending on settings."""
    s = settings or get_settings()
    if s.use_mock_llm:
        logger.info("LLM client: MOCK (USE_MOCK_LLM=true)")
        return MockLLMClient()
    logger.info("LLM client: OpenAI model=%s", s.openai_model)
    return OpenAIClient(s)
