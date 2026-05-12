"""
Constraint extraction.

One LLM call. Reads the full message history. Returns a canonical state
object representing the current set of constraints, with these semantics:

    - Latest value wins per field. If turn 2 says "Java" and turn 6 says
      "actually Python", the output is `role="Python developer"`. This is
      what makes refinement work.

    - "No preference" is a real signal, not a null. If the user says they
      have no preference on seniority, `seniority` stays None but
      `user_no_preference_on` includes "seniority". The router uses this
      to avoid re-asking the same question.

    - Conservative on inference. The extractor only fills a field when
      the user has said something corresponding to it. It does NOT
      invent (e.g., infer seniority from a job title alone unless the
      job title is unambiguous about it).

Why one LLM call, not per-turn extraction
-----------------------------------------
You might think: extract per turn, then merge. That seems clean. It fails
the refinement test because "actually senior" in isolation has no anchor
— the model can't know which field to update. By passing the whole
history, the model sees "senior" as an update to a previous "mid" and
emits the new state correctly.

Why a fixed schema, not free-form
---------------------------------
The router and handlers downstream rely on specific field names. Giving
the LLM a free-form scratchpad would create a coupling the schema can't
enforce. JSON mode with an explicit schema is the contract.

Why JSON mode rather than function calling
------------------------------------------
JSON mode is universally supported (Anthropic, OpenAI, most open models)
and works with our `LLMClient` interface unchanged. Function calling is
provider-specific and would re-introduce vendor lock-in we just removed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

from app.llm import LLMClient
from app.schema import Message

logger = logging.getLogger("shl-agent.constraints")


# ---------------------------------------------------------------------------
# State object — frozen, immutable, the agent's "memory" reconstructed each turn
# ---------------------------------------------------------------------------

# Seniority values are canonical. The extractor prompt maps free-form
# user input ("around 4 years", "10+ yrs", "fresh grad") onto these.
VALID_SENIORITIES: frozenset[str] = frozenset({
    "graduate", "entry", "mid", "senior", "executive",
})

# Constraint axes the router can ask about. Used by the
# user_no_preference_on field as a closed vocabulary.
KNOWN_AXES: frozenset[str] = frozenset({
    "role", "seniority", "skill_focus", "language", "duration", "remote",
})


@dataclass(frozen=True, slots=True)
class Constraints:
    """Canonical state extracted from the conversation history."""

    role: str | None = None
    seniority: str | None = None
    skill_focus: tuple[str, ...] = ()
    job_description: str | None = None
    language: str | None = None
    duration_max_min: int | None = None
    named_products: tuple[str, ...] = ()
    user_no_preference_on: tuple[str, ...] = ()

    # --- convenience predicates used by the router ----------------------

    def has_role(self) -> bool:
        return bool(self.role and self.role.strip())

    def has_seniority_signal(self) -> bool:
        """
        True if we have ANY information about seniority — either an actual
        value or an explicit "no preference" answer. The router uses this
        as the trigger to stop asking about seniority.
        """
        return bool(self.seniority) or "seniority" in self.user_no_preference_on

    def has_jd(self, min_chars: int = 100) -> bool:
        return bool(self.job_description and len(self.job_description) >= min_chars)

    def is_compare_query(self) -> bool:
        """Two or more named products → user wants a comparison."""
        return len(self.named_products) >= 2

    def is_committable(self) -> bool:
        """
        Returns True when we have enough to commit to a recommendation.

        Rule:
          (role known)  AND
          (seniority known OR JD long enough OR user said no-pref on seniority)

        Compare queries bypass this (handled by the router before this
        is consulted).
        """
        if not self.has_role():
            return False
        return self.has_seniority_signal() or self.has_jd()

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "seniority": self.seniority,
            "skill_focus": list(self.skill_focus),
            "job_description": self.job_description,
            "language": self.language,
            "duration_max_min": self.duration_max_min,
            "named_products": list(self.named_products),
            "user_no_preference_on": list(self.user_no_preference_on),
        }


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You extract the current constraints from a conversation between a recruiter and an assistant that recommends SHL assessments.

Read the WHOLE conversation. Return ONE JSON object describing the CURRENT state.

Rules:
1. Latest value wins. If the user changes their mind ("actually senior", "no, French"), the new value replaces the old one. Do not list both.
2. "No preference" is a signal. If the user explicitly says they have no preference on a topic the assistant asked about, set the corresponding field to null AND add the axis name to "user_no_preference_on".
3. Only fill fields the user has actually told you about. Do not invent values. Do not infer seniority from a job title unless the user said it.
4. "named_products" is the list of specific SHL assessment names the user explicitly mentioned. Examples of named products: "OPQ32r", "Occupational Personality Questionnaire OPQ32r", "Verify G+", "Java 8 (New)", "Global Skills Assessment", "GSA", "OPQ". A named product is a SPECIFIC test, not a category. Free-form descriptions like "personality test" or "Java test" are NOT named products. If the user uses phrases like "compare X and Y", "difference between X and Y", or "X vs Y" — extract BOTH X and Y as named_products, even if they are full multi-word names like "Occupational Personality Questionnaire OPQ32r". Include the full name as the user wrote it.5. If the user pasted a job description (>~100 characters of role-describing text), put it verbatim in "job_description".
6. Seniority values must be one of: "graduate", "entry", "mid", "senior", "executive" — or null. Map free-form input:
   - "fresh grad", "new grad", "junior", "0-1 years" → "graduate"
   - "entry level", "1-2 years" → "entry"
   - "mid level", "3-6 years", "intermediate" → "mid"
   - "senior", "7-12 years", "lead" → "senior"
   - "executive", "VP", "director", "head of" → "executive"
7. "skill_focus" is a small list of topic tags drawn from what the user emphasized: e.g., ["coding"], ["personality"], ["cognitive"], ["situational_judgment"], ["language"]. Empty list if not stated.
8. "user_no_preference_on" is a list of axis names from this closed set: ["role", "seniority", "skill_focus", "language", "duration", "remote"]. Use only when the user explicitly declined to specify.

Return JSON ONLY in this schema:
{
  "role": string|null,
  "seniority": "graduate"|"entry"|"mid"|"senior"|"executive"|null,
  "skill_focus": [string],
  "job_description": string|null,
  "language": string|null,
  "duration_max_min": integer|null,
  "named_products": [string],
  "user_no_preference_on": [string]
}
"""


def _format_history(messages: list[Message]) -> str:
    """Render messages as a transcript for the prompt. Truncate long contents."""
    parts: list[str] = []
    for m in messages:
        # Trim each message body to keep the prompt bounded. A 4000-char
        # cap per message is generous (a real JD is 1-2k chars).
        content = m.content if len(m.content) <= 4000 else m.content[:4000] + " […truncated]"
        parts.append(f"[{m.role.upper()}] {content}")
    return "\n".join(parts)


def extract(messages: list[Message], llm: LLMClient) -> Constraints:
    """
    Extract a Constraints object from the full message history.

    On LLM failure (bad JSON after retry) we fall back to an empty
    Constraints rather than raising — the router will treat this as
    "nothing known" and ask a clarifying question. This is the safest
    failure mode: degraded but functional.
    """
    if not messages:
        return Constraints()

    user_prompt = (
        "Conversation so far:\n\n"
        + _format_history(messages)
        + "\n\nExtract the CURRENT constraints. Respond with the JSON object only."
    )

    try:
        payload = llm.extract_json(system=_SYSTEM_PROMPT, user=user_prompt)
    except Exception as e:
        logger.warning("constraint extraction failed; returning empty: %s", e)
        return Constraints()

    return _from_payload(payload)


# ---------------------------------------------------------------------------
# Defensive parsing — never trust LLM output shape
# ---------------------------------------------------------------------------

def _from_payload(payload: dict) -> Constraints:
    """
    Convert an LLM JSON payload into a Constraints object. Defensive on
    every field — bad types, missing keys, unknown enum values all
    degrade to None / empty rather than raising. The agent should never
    crash because the LLM emitted a stray comma.
    """
    if not isinstance(payload, dict):
        logger.warning("extractor returned non-dict: %r", payload)
        return Constraints()

    return Constraints(
        role=_clean_str(payload.get("role")),
        seniority=_clean_seniority(payload.get("seniority")),
        skill_focus=_clean_str_list(payload.get("skill_focus")),
        job_description=_clean_str(payload.get("job_description"), max_len=20_000),
        language=_clean_str(payload.get("language")),
        duration_max_min=_clean_int(payload.get("duration_max_min")),
        named_products=_clean_str_list(payload.get("named_products")),
        user_no_preference_on=_filter_axes(payload.get("user_no_preference_on")),
    )


def _clean_str(value, max_len: int = 500) -> str | None:
    """Normalize to a non-empty stripped string, or None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    # Treat literal "null"/"none"/"n/a" as None — common LLM output
    if stripped.lower() in ("null", "none", "n/a", "na", "unspecified", "not specified"):
        return None
    return stripped[:max_len]


def _clean_seniority(value) -> str | None:
    s = _clean_str(value)
    if s is None:
        return None
    s_lower = s.lower()
    if s_lower in VALID_SENIORITIES:
        return s_lower
    logger.warning("extractor returned non-canonical seniority %r; dropping", value)
    return None


def _clean_str_list(value) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    out: list[str] = []
    for item in value:
        s = _clean_str(item)
        if s is not None:
            out.append(s)
    # Deduplicate while preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for s in out:
        k = s.lower()
        if k not in seen:
            seen.add(k)
            deduped.append(s)
    return tuple(deduped)


def _clean_int(value) -> int | None:
    """Accept int or numeric string. Reject negatives and absurdly large."""
    if value is None:
        return None
    if isinstance(value, bool):  # bool is an int subclass — exclude
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= n <= 600:
        return n
    return None


def _filter_axes(value) -> tuple[str, ...]:
    """Only keep axis names from our closed set."""
    items = _clean_str_list(value)
    return tuple(a.lower() for a in items if a.lower() in KNOWN_AXES)
