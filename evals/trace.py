"""
Trace data model for the evaluation harness.

A `Trace` is one simulated conversation. It contains:

    - A persona description (used by an LLM-driven simulated user, when we
      run one) and a fact set (what the simulated user "knows").
    - A `UserScript` — the source of next-turn user content. Two flavors:
        * ScriptedUser: a fixed list of turns. Deterministic. The simplest
          and most reliable thing to run in CI without an API key.
        * LLMSimulatedUser: a sketch for the future where another LLM
          produces user turns from the persona+facts. Implemented as an
          interface here; the actual LLM driver is wired separately.
    - An `Expectation` — what we want from the final agent state:
        * Expected shortlist names (or None if the trace shouldn't produce one)
        * Expected behavior class (clarify/recommend/refine/compare/refuse)
        * Optional negative assertions (must NOT include some name)

Why this design
---------------
We don't yet have SHL's real trace files. When we do, dropping them into
this shape should be one converter away. The runner doesn't care which
flavor it's driving, so the scripted bank we write today validates the
agent and the runner without blocking on the LLM-driven path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


# ---------------------------------------------------------------------------
# Expected outcomes
# ---------------------------------------------------------------------------

class ExpectedBehavior(str, Enum):
    """The class of conversation we expect the agent to produce."""
    CLARIFY = "clarify"
    RECOMMEND = "recommend"
    REFINE = "refine"
    COMPARE = "compare"
    REFUSE = "refuse"


@dataclass(frozen=True, slots=True)
class Expectation:
    """
    What we expect from the final agent response.

    Fields:
      behavior — the broad class of expected final response. The runner
                 uses this for the "behavior match" metric.
      expected_names — set of catalog names we EXPECT to see in the final
                 shortlist (if a shortlist is expected). Used for
                 precision/recall. Empty = no shortlist expected.
      acceptable_substitutes — names that don't earn precision points but
                 also don't penalize us — alternative valid picks.
      forbidden_names — names that MUST NOT appear in the final shortlist
                 (e.g., a personality test on a query that excluded them).
      should_not_recommend — if True, the final response must have zero
                 recommendations. Used for clarify/compare/refuse traces.
      max_turns — hard cap on conversation length. If exceeded, the trace
                 fails. Catches clarify-loops.
    """
    behavior: ExpectedBehavior
    expected_names: frozenset[str] = field(default_factory=frozenset)
    acceptable_substitutes: frozenset[str] = field(default_factory=frozenset)
    forbidden_names: frozenset[str] = field(default_factory=frozenset)
    should_not_recommend: bool = False
    max_turns: int = 6


# ---------------------------------------------------------------------------
# User-side abstraction — the simulated user
# ---------------------------------------------------------------------------

class UserScript(Protocol):
    """
    Source of the next user message in a simulated conversation.

    Implementations decide where the message comes from: a fixed script,
    an LLM running with the persona, etc. Returning None means "end the
    conversation" (the simulated user is done).

    The agent_reply is the assistant's most recent reply; the script can
    use it to decide what to say next (e.g., a scripted user that answers
    "no preference" to anything containing "?").
    """

    def next_user_turn(self, agent_reply: str, turn_index: int) -> str | None:
        ...


@dataclass
class ScriptedUser:
    """
    Fixed-script user. Yields each line in turn; returns None when out
    of script.

    The runner is responsible for calling next_user_turn AFTER each agent
    reply. The first call (turn_index=0) returns the opening user message;
    that's expected to be the persona's opener.
    """
    script: list[str]

    def next_user_turn(self, agent_reply: str, turn_index: int) -> str | None:
        if turn_index < len(self.script):
            return self.script[turn_index]
        return None


@dataclass
class NoPrefAfterScript:
    """
    A user that follows a fixed opening script, then answers "no preference"
    to anything the agent asks afterward.

    This is the harness-killer scenario: the SHL evaluator's simulated
    user is documented to say "no preference" for facts it doesn't have.
    A ScriptedUser would terminate at the end of its script and we'd never
    see the loop bug; this user keeps answering until the agent commits.
    """
    script: list[str]
    no_pref_answer: str = "no preference"
    # Soft cap on no-preference answers. If the agent keeps asking past
    # this, the runner will detect it via max_turns and fail the trace.
    max_no_pref_replies: int = 5

    def next_user_turn(self, agent_reply: str, turn_index: int) -> str | None:
        if turn_index < len(self.script):
            return self.script[turn_index]
        # Past the script: keep answering "no preference" only if the
        # agent is still asking questions. If the agent gave us a shortlist
        # (no question mark, or contains a numbered list), we're done.
        if not agent_reply.strip().endswith("?"):
            return None
        np_count = turn_index - len(self.script)
        if np_count >= self.max_no_pref_replies:
            return None
        return self.no_pref_answer


# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Trace:
    """One end-to-end evaluation case."""
    name: str
    description: str
    persona: str
    facts: dict
    user_script: UserScript
    expectation: Expectation

    def __post_init__(self):
        # Light sanity — caught a real bug during development where the
        # script started empty and the runner got stuck.
        if not isinstance(self.user_script, (ScriptedUser, NoPrefAfterScript)):
            return
        first_script = getattr(self.user_script, "script", [])
        if not first_script:
            raise ValueError(f"trace {self.name!r}: user_script must have at least one opening turn")
