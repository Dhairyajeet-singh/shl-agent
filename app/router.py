"""
Intent router.

Returns one of:

    Intent.CLARIFY     — agent needs more info before recommending
    Intent.RECOMMEND   — agent has enough to commit to a shortlist (first commit)
    Intent.REFINE      — user is updating a shortlist already given
    Intent.COMPARE     — user wants a comparison between specific products
    Intent.REFUSE      — out-of-scope or hostile turn that slipped past the guard

Design
------
Hybrid: deterministic rules first, LLM fallback only when rules are
ambiguous. Rules are higher-confidence than the LLM on the cases they
fire on (compare queries, refinement signals, vague openers), so we let
them shortcut. The LLM is reserved for the residual middle ground where
context matters.

This is the single most-important defensible decision in agent design:
"why a router, not one big prompt." Answer: each branch needs different
retrieval and different prompting. A router gives us five small, testable
handlers; a mega-prompt gives non-determinism across branches.
"""

from __future__ import annotations

import logging
import re
from enum import Enum

from app.constraints import Constraints
from app.llm import LLMClient
from app.schema import Message

logger = logging.getLogger("shl-agent.router")


class Intent(str, Enum):
    CLARIFY = "clarify"
    RECOMMEND = "recommend"
    REFINE = "refine"
    COMPARE = "compare"
    REFUSE = "refuse"


# Maximum clarifying questions we're willing to ask. Past this we commit
# with whatever we have — the spec's harness simulates a user that says
# "no preference" to things it doesn't know; we must not loop on those.
MAX_CLARIFY_TURNS = 2


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def route(
    messages: list[Message],
    constraints: Constraints,
    llm: LLMClient,
) -> Intent:
    """
    Pick the next intent given history + extracted constraints.

    Order of precedence:
        1. Compare — explicit comparison signal in the latest message
        2. Refine  — user is updating a shortlist already given
        3. Commit  — constraints are sufficient → RECOMMEND
        4. Forced commit — already asked too many clarifying questions
        5. LLM fallback for ambiguous cases
        6. Default to CLARIFY (safest when in doubt)
    """
    latest = _latest_user(messages)
    latest_lower = latest.lower()

    # ----- Rule 1: explicit comparison ------------------------------------
    # Triggers when the user mentions 2+ products AND uses comparison language.
    # Either signal alone is too weak — "compare Java to Python" without
    # naming SHL products is a clarify; naming two products in passing
    # without "vs" might be a recommend.
    if constraints.is_compare_query() and _has_compare_language(latest_lower):
        logger.debug("route: rule-based COMPARE")
        return Intent.COMPARE

    # ----- Rule 2: refinement of an existing shortlist --------------------
    # Triggers when the previous assistant turn delivered a shortlist AND
    # the latest user message is a modification cue.
    if _previous_assistant_delivered_shortlist(messages) and _has_refine_language(latest_lower):
        logger.debug("route: rule-based REFINE")
        return Intent.REFINE

    # ----- Rule 3: constraints are sufficient → commit --------------------
    if constraints.is_committable():
        logger.debug("route: committable → RECOMMEND")
        return Intent.RECOMMEND

    # ----- Rule 4: forced commit after too many clarify rounds ------------
    # The harness's "no preference" answer would otherwise let us loop. If
    # we've already asked twice and the user gave us a role (the bare
    # minimum), we ship what we have.
    clarify_count = _count_clarify_turns(messages)
    if clarify_count >= MAX_CLARIFY_TURNS and constraints.has_role():
        logger.info("route: max-clarify reached (count=%d) → RECOMMEND", clarify_count)
        return Intent.RECOMMEND

    # ----- Rule 5: explicit "just recommend" cue --------------------------
    if _user_demands_recommendation(latest_lower) and constraints.has_role():
        logger.debug("route: user-demanded → RECOMMEND")
        return Intent.RECOMMEND

    # ----- Rule 6: nothing useful provided yet → CLARIFY ------------------
    if not constraints.has_role() and not constraints.named_products:
        logger.debug("route: no role / no named products → CLARIFY")
        return Intent.CLARIFY

    # ----- Rule 7: LLM fallback for ambiguous middle ground ---------------
    # We have a role but no seniority/JD signal yet, and the user message
    # isn't obviously a refinement or comparison. Let the LLM decide
    # between clarify vs. recommend based on the conversation tone.
    return _llm_route(messages, constraints, llm)


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------

def _latest_user(messages: list[Message]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""


_COMPARE_RE = re.compile(
    r"\b(vs|versus|compare|comparison|differ|difference|differences|better|"
    r"which\s+(is|one)|what['\u2019]?s\s+the\s+difference)\b",
    re.IGNORECASE,
)


def _has_compare_language(text: str) -> bool:
    return bool(_COMPARE_RE.search(text))


_REFINE_RE = re.compile(
    # Strong refinement cues at the START of the user turn, plus a few
    # mid-sentence cues. "Actually" is the canonical one.
    r"^\s*(actually|instead|also|but|wait|hmm|hmm,|hold on|on second thought|"
    r"add|remove|drop|swap|replace|change|update|make\s+it|let['\u2019]?s)\b",
    re.IGNORECASE,
)


def _has_refine_language(text: str) -> bool:
    return bool(_REFINE_RE.search(text))


def _previous_assistant_delivered_shortlist(messages: list[Message]) -> bool:
    """
    Heuristic: the most recent assistant turn looks like it gave a
    shortlist. We don't have access to the prior `recommendations` array
    (stateless API), so we infer from text patterns. The handler-side
    output style is consistent enough that this is reliable: when we
    deliver a shortlist we write "Here are N..." or list bullets.
    """
    for m in reversed(messages):
        if m.role == "user":
            continue
        # Found the latest assistant turn
        text = m.content.lower()
        cues = [
            "here are",
            "i'd suggest",
            "i recommend",
            "recommended assessment",
            "shortlist",
            "options for",
            "matches:",
        ]
        # Bullet-style enumeration is also a strong cue
        if any(c in text for c in cues):
            return True
        # Look for "1." / "2." enumeration or "- " bullets
        if re.search(r"^\s*(\d+\.\s|\-\s|\*\s)", m.content, re.MULTILINE):
            return True
        return False
    return False


_DEMAND_RE = re.compile(
    r"\b(just\s+(give|show|recommend|suggest)|"
    r"what\s+do\s+you\s+suggest|"
    r"what\s+would\s+you\s+recommend|"
    r"give\s+me\s+(options|recommendations|the\s+list)|"
    r"go\s+ahead|"
    r"recommend\s+(some|me|the))",
    re.IGNORECASE,
)


def _user_demands_recommendation(text: str) -> bool:
    return bool(_DEMAND_RE.search(text))


def _count_clarify_turns(messages: list[Message]) -> int:
    """
    Count assistant turns that look like clarifying questions (not
    shortlists, not comparisons). Used to enforce the clarify cap.

    We use a simple heuristic: an assistant turn ending with "?" and NOT
    containing a shortlist cue is treated as a clarifying question.
    """
    count = 0
    for m in messages:
        if m.role != "assistant":
            continue
        text = m.content.strip()
        if not text.endswith("?"):
            continue
        text_lower = text.lower()
        # Shortlist or compare replies are not clarifications
        if any(c in text_lower for c in ("here are", "i recommend", "shortlist", "comparison")):
            continue
        count += 1
    return count

def _looks_like_compare_with_two_named_products(text: str) -> bool:
    """
    Heuristic backup for when the constraint extractor doesn't populate
    named_products despite the user clearly asking for a comparison.

    We look for the structural pattern "X <connector> Y" where the
    connector is one of {and, vs, versus, or, with}, and require that
    both halves have non-trivial length (>= 4 chars, not just stopwords).
    The compare handler will then fuzzy-resolve them against the catalog
    and refuse cleanly if either fails to resolve.
    """
    import re as _re
    m = _re.search(
        r"\b(?:difference\s+between|compare|comparing)\s+(.+?)\s+(?:and|vs\.?|versus|or|with)\s+(.+?)(?:\?|\.|$)",
        text,
        _re.IGNORECASE,
    )
    if not m:
        return False
    a, b = m.group(1).strip(), m.group(2).strip()
    return len(a) >= 4 and len(b) >= 4
# ---------------------------------------------------------------------------
# LLM fallback
# ---------------------------------------------------------------------------

_FALLBACK_SYSTEM = """\
You are deciding what the SHL assessment recommender agent should do next.

Given the conversation and the constraints already extracted, pick ONE of:
  clarify   — ask a single targeted follow-up question
  recommend — commit to a shortlist now
  refine    — update an existing shortlist
  compare   — produce a head-to-head comparison

Bias toward "recommend" when:
  - the user has given you enough to act on
  - the user is signalling impatience
  - clarifying again would be repetitive

Bias toward "clarify" when:
  - the role itself is still unclear
  - this is the first turn and the user has been vague

Return ONLY the single lowercase word. No punctuation, no explanation.
"""


def _llm_route(
    messages: list[Message],
    constraints: Constraints,
    llm: LLMClient,
) -> Intent:
    """Last-resort LLM classification for ambiguous cases."""
    history = "\n".join(f"[{m.role.upper()}] {m.content[:500]}" for m in messages[-8:])
    user = (
        f"Conversation (most recent 8 turns):\n{history}\n\n"
        f"Constraints extracted so far:\n{constraints.to_dict()}\n\n"
        "Which action? clarify / recommend / refine / compare"
    )
    allowed = {"clarify", "recommend", "refine", "compare"}
    label = llm.classify(
        system=_FALLBACK_SYSTEM,
        user=user,
        allowed=allowed,
        default="clarify",  # safest when uncertain
    )
    logger.debug("route: LLM fallback → %s", label)
    return Intent(label)
