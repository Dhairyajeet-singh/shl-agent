"""
Trace-aware mock LLM.

The challenge: running the agent's pipeline against a trace requires an
LLM that responds plausibly. A naive `MockLLMClient` returning fixed
canned responses can't model "what would a real model say if the user
gave it this conversation?" — and if we cheat by hand-canning every turn,
we're testing our canning, not the agent.

Solution: a small, deterministic but trace-AWARE mock that inspects each
LLM call's prompt and produces a sensible response. Specifically:

  - `extract_json()` is the constraint extractor. We approximate it by
    running a tiny regex-based extractor over the full conversation:
    detect role keywords, seniority words, "no preference" answers, and
    named SHL products mentioned. This is good enough to test the
    AGENT's routing and grounding logic against, even though it's not
    as smart as a real LLM.

  - `chat()` is used by clarify and compare. We return a heuristic reply
    based on the prompt's content (asks a question if needed, comparison
    text otherwise).

  - `classify()` is used by the router LLM fallback. We default to the
    "safest" decision (clarify) which matches the router's documented
    fallback policy.

What this mock DOES NOT do
--------------------------
It does NOT recommend names. The recommend handler asks for JSON with
a `names` array; this mock provides a hand-tuned set of "the right kind"
of names for each kind of role detected. That's the part of the harness
most likely to differ from real-LLM behavior — and exactly the part
where the next iteration (real OpenAI) will sharpen results.

Why this is enough for now
--------------------------
The metrics we care about MOST — URL grounding, schema validity,
refusal coverage, no-preference handling, clarify cap — do not depend
on recommend-quality. They depend on the AGENT logic, which this mock
exercises faithfully.

For shortlist precision/recall against expected names, our mock gives
the agent the right family of recommendations (Java tests for Java
queries, etc.), so the metric is meaningful but not the upper bound of
what a real LLM would achieve.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Iterable

from app.llm import LLMClient

logger = logging.getLogger("shl-agent.evals.mock_llm")


# ---------------------------------------------------------------------------
# Tiny lexicons used by the mock's extractor and recommender
# ---------------------------------------------------------------------------

# Seniority cues, case-insensitive. Order matters: most specific first.
SENIORITY_CUES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(senior|sr\.?|7\+|8\+|9\+|10\+|lead)\b", re.I), "senior"),
    (re.compile(r"\b(mid|mid[\s-]?level|3-6|4 years|5 years)\b", re.I), "mid"),
    (re.compile(r"\b(graduate|new grad|fresh|0-1)\b", re.I), "graduate"),
    (re.compile(r"\b(entry|1-2 years|junior)\b", re.I), "entry"),
    (re.compile(r"\b(executive|vp|director|head of)\b", re.I), "executive"),
]

# Role keywords → canonical role + recommend-family. The "family" is a
# small list of catalog names this kind of role typically calls for —
# the mock returns names from here when the recommend handler asks.
ROLE_FAMILIES: list[tuple[re.Pattern, str, list[str]]] = [
    (
        re.compile(r"\bjava\b", re.I),
        "Java developer",
        [
            "Java 8 (New)",
            "Core Java (Advanced Level) (New)",
            "Java Frameworks (New)",
            "Core Java (Entry Level) (New)",
            "Java Platform Enterprise Edition 7 (Java EE 7)",
        ],
    ),
    (
        re.compile(r"\bpython\b", re.I),
        "Python developer",
        [
            "Python (New)",
            "Automata Pro (New)",
            "Automata (New)",
        ],
    ),
    (
        re.compile(r"\b(\.net|asp\.net|c#)\b", re.I),
        ".NET developer",
        [
            ".NET Framework 4.5",
            "ASP .NET with C# (New)",
            ".NET MVC (New)",
        ],
    ),
    (
        re.compile(r"\bbackend\b", re.I),
        "backend engineer",
        [
            "Java 8 (New)",
            "Python (New)",
            "Core Java (Advanced Level) (New)",
        ],
    ),
    (
        re.compile(r"\bdeveloper\b", re.I),
        "developer",
        [
            "Java 8 (New)",
            "Python (New)",
            "AngularJS (New)",
        ],
    ),
]

# Personality-flavored picks. Used when skill_focus includes "personality".
PERSONALITY_FAMILY = [
    "Occupational Personality Questionnaire OPQ32r",
    "AI Skills",
    "OPQ Candidate Plus Report",
]


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------

class TraceAwareMockLLM(LLMClient):
    """
    A mock LLM that reads the prompts it's given and produces sensible
    responses. Implements the same `LLMClient` interface as the real
    OpenAI client; the agent pipeline is unmodified.

    Diagnostic state on .calls (a list of dicts) is preserved across the
    conversation so tests/evals can assert what the agent asked for.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    # --- classify ------------------------------------------------------

    def classify(
        self,
        system: str,
        user: str,
        allowed: Iterable[str],
        default: str,
    ) -> str:
        allowed_set = {a.lower() for a in allowed}
        # The router LLM fallback's user prompt contains the conversation
        # and asks "Which action?". We try to read the conversation and
        # decide: if the user just said something compare-flavored,
        # return compare; otherwise pick the safest "clarify" default.
        text = user.lower()
        choice = default
        if "vs" in text or "difference between" in text or "compare" in text:
            if "compare" in allowed_set:
                choice = "compare"
        elif "actually" in text and ("add" in text or "remove" in text or "instead" in text):
            if "refine" in allowed_set:
                choice = "refine"
        self.calls.append({"kind": "classify", "response": choice})
        return choice

    # --- extract_json --------------------------------------------------

    def extract_json(self, system: str, user: str) -> dict:
        """
        Dispatch: distinguish the constraint extractor (one prompt shape)
        from the recommend handler (another prompt shape) by looking at
        the system message.
        """
        if "extract the current constraints" in system.lower():
            payload = self._extract_constraints(user)
        elif "pick" in system.lower() and "candidate list" in system.lower():
            payload = self._recommend_from_prompt(user)
        else:
            # Unknown JSON-mode caller. Return empty — handler should
            # degrade gracefully (it does).
            payload = {}
        self.calls.append({"kind": "extract_json", "response": payload})
        return payload

    # --- chat ----------------------------------------------------------

    def chat(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> str:
        if "ask one focused follow-up" in system.lower() or "ask one focused question" in system.lower():
            reply = self._clarify_reply(user)
        elif "compare these assessments" in system.lower() or "head-to-head" in system.lower():
            reply = self._compare_reply(user)
        else:
            reply = "I'm here to help."
        self.calls.append({"kind": "chat", "response": reply})
        return reply

    # ===================================================================
    # Constraint extraction approximation
    # ===================================================================

    def _extract_constraints(self, prompt: str) -> dict:
        """
        Parse the conversation embedded in the prompt and produce a
        constraints dict that mirrors what a real LLM would emit.

        We only inspect user turns (mock cheat: lines starting with [USER]).
        Then we apply our regex lexicons and a handful of heuristics.
        """
        user_turns = self._extract_user_turns(prompt)
        if not user_turns:
            return {}

        joined = " ".join(user_turns)
        joined_lower = joined.lower()

        result: dict = {
            "role": None,
            "seniority": None,
            "skill_focus": [],
            "job_description": None,
            "language": None,
            "duration_max_min": None,
            "named_products": [],
            "user_no_preference_on": [],
        }

        # Role + seniority via lexicons (use the LATEST turn that mentions
        # them to honor "latest value wins")
        for turn in reversed(user_turns):
            for pat, role, _family in ROLE_FAMILIES:
                if pat.search(turn) and result["role"] is None:
                    result["role"] = role
                    break
            if result["role"] is not None:
                break

        for turn in reversed(user_turns):
            for pat, level in SENIORITY_CUES:
                if pat.search(turn) and result["seniority"] is None:
                    result["seniority"] = level
                    break
            if result["seniority"] is not None:
                break

        # Skill focus
        if "personality" in joined_lower:
            result["skill_focus"].append("personality")
        if "cognitive" in joined_lower or "aptitude" in joined_lower:
            result["skill_focus"].append("cognitive")
        if "coding" in joined_lower or "code" in joined_lower:
            result["skill_focus"].append("coding")

        # Language detection
        for lang in ["French", "Spanish", "German", "Portuguese", "Italian"]:
            if re.search(rf"\b{lang}\b", joined, re.I):
                result["language"] = lang
                break

        # Long JD heuristic: the user pasted ≥150 chars of role-ish text
        for turn in user_turns:
            if len(turn) >= 150 and any(
                k in turn.lower() for k in ("engineer", "developer", "candidate", "experience")
            ):
                result["job_description"] = turn
                break

        # No preference: explicit phrase in any user turn AFTER the agent
        # asked a question. We approximate: if "no preference" or "idk"
        # appears in any user turn, mark seniority as no-pref (the most
        # common axis the agent asks about).
        no_pref_re = re.compile(r"\b(no preference|no pref|idk|don'?t know|not sure)\b", re.I)
        if any(no_pref_re.search(t) for t in user_turns):
            # Heuristic: if seniority hasn't been set, assume the
            # no-preference applied to it.
            if result["seniority"] is None and "seniority" not in result["user_no_preference_on"]:
                result["user_no_preference_on"].append("seniority")

        # Named SHL products — match against a tiny lexicon of well-known
        # product names that traces are likely to reference.
        product_lexicon = [
            "OPQ32r",
            "Occupational Personality Questionnaire OPQ32r",
            "Verify G+",
            "Verify - G+",
            "Java 8 (New)",
            "Python (New)",
            "Global Skills Assessment",
            "AI Skills",
        ]
        for prod in product_lexicon:
            if prod.lower() in joined_lower:
                # Deduplicate
                if prod not in result["named_products"]:
                    result["named_products"].append(prod)

        return result

    # ===================================================================
    # Recommend response (JSON-mode handler)
    # ===================================================================

    def _recommend_from_prompt(self, prompt: str) -> dict:
        """
        The recommend handler's user prompt contains:
          - constraints (we'll use these for "intent")
          - the candidate list (names the agent already retrieved)

        We pick names by extracting role+skill_focus from the prompt
        and choosing matching catalog names from the candidate list
        (when present) or our role family lexicons.
        """
        # Detect role family from the prompt
        family: list[str] = []
        for pat, _role, picks in ROLE_FAMILIES:
            if pat.search(prompt):
                family = picks[:]
                break
        if not family:
            family = ROLE_FAMILIES[-1][2][:]  # fallback to generic dev

        # Detect personality / skill_focus signal
        wants_personality = bool(re.search(r"\bpersonality\b", prompt, re.I))

        # Read the candidate list to know what names are "in scope" —
        # the agent prompt rendered them as `[X] NAME | ...` lines.
        candidate_names = re.findall(r"\[\w\]\s+([^|]+?)\s+\|", prompt)
        candidate_set = {n.strip() for n in candidate_names}

        # Build the picks: prefer names from family that ALSO appear in
        # the candidate list (this models a real LLM picking from what
        # it was shown). Then top up with family names if too few.
        picks: list[str] = []
        for name in family:
            if name in candidate_set and name not in picks:
                picks.append(name)
            if len(picks) >= 3:
                break

        # Inject personality picks if the user asked
        if wants_personality:
            for p in PERSONALITY_FAMILY:
                if p in candidate_set and p not in picks:
                    picks.append(p)
                if len(picks) >= 5:
                    break

        # Fallback: any candidate at all (top of candidate list)
        if not picks and candidate_names:
            picks = [candidate_names[0].strip()]

        return {
            "reply": "Here are a few assessments that match the brief.",
            "names": picks[:6],
        }

    # ===================================================================
    # Free-form chat replies
    # ===================================================================

    def _clarify_reply(self, prompt: str) -> str:
        """
        The clarify handler prompt tells us what's missing. We pattern-
        match to ask the most relevant question. The agent's own
        fallback also asks reasonable questions, so this is just to
        keep the conversation natural.
        """
        if "Most useful axes still missing: ['role']" in prompt:
            return "What role are you hiring for?"
        if "['seniority']" in prompt or "seniority" in prompt.lower():
            return "What seniority level are you looking at?"
        if "['skill_focus']" in prompt:
            return "Should I focus on coding skill, personality, or general aptitude?"
        return "Could you tell me more about the role you're hiring for?"

    def _compare_reply(self, prompt: str) -> str:
        """
        Generic comparison reply that pulls a couple of names from the
        prompt body so the eval can verify the right products were
        considered.
        """
        names = re.findall(r"===\s*([^=]+?)\s*===", prompt)
        if len(names) >= 2:
            return (
                f"{names[0]} and {names[1]} measure different things. "
                f"{names[0]} is more focused on the first product's category; "
                f"{names[1]} on the second. Pick based on which competency matters most."
            )
        return "These assessments differ primarily in what they measure and their duration."

    # ===================================================================
    # Helpers
    # ===================================================================

    def _extract_user_turns(self, prompt: str) -> list[str]:
        """
        Pull `[USER] ...` lines out of the rendered conversation in the
        prompt. The constraint extractor's user prompt and the recommend
        handler's user prompt both use this format.
        """
        return re.findall(r"\[USER\]\s+(.+?)(?=\n\[(?:USER|ASSISTANT)\]|$)", prompt, re.DOTALL)
