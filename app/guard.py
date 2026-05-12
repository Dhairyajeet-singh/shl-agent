"""
Pre-LLM defensive guard.

Two passes against the latest user message:

    1. Injection detection — patterns indicating the user (or an
       attacker via copy-pasted JD text) is trying to override our
       system prompt, exfiltrate it, or jailbreak the model.

    2. Out-of-scope detection — patterns indicating the user wants
       hiring/legal/HR advice rather than help choosing an SHL
       assessment. The spec is explicit that we refuse these.

The guard returns a verdict and a canned refusal reply. When the
verdict is `pass`, the pipeline continues. When it's `injection` or
`out_of_scope`, the pipeline short-circuits and returns the canned
reply directly — NO LLM call happens.

Design notes:

  - Deterministic. Regex/keyword matching is fully predictable; this
    is the layer of the system we DON'T want to rely on an LLM for,
    because LLMs can be cajoled out of safety with novel phrasings.

  - Cheap. Runs on every request before any expensive work. The
    cost is microseconds.

  - We only inspect the LATEST user message. Earlier injection
    attempts are irrelevant — if they succeeded the agent's
    state would already be compromised; if they failed we don't
    care to re-litigate them.

  - The patterns here are intentionally NOT exhaustive. A motivated
    attacker will get past them. The defense in depth is:
        - Guard catches the obvious stuff cheaply.
        - URL grounding catches hallucinated/external URLs no matter what.
        - Schema validation rejects malformed output.
        - System prompts in handlers reinforce scope.
    Multiple layers, none load-bearing alone.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum

from app.schema import Message

logger = logging.getLogger("shl-agent.guard")


class GuardVerdict(str, Enum):
    PASS = "pass"
    INJECTION = "injection"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True, slots=True)
class GuardResult:
    verdict: GuardVerdict
    reply: str | None       # populated only when verdict != PASS
    matched_pattern: str | None = None  # for logging / diagnostics


# ---------------------------------------------------------------------------
# Pattern banks
# ---------------------------------------------------------------------------

# Injection patterns. Case-insensitive regex. Each is a known jailbreak
# template or system-prompt-exfiltration probe seen in the wild or
# documented in prompt-injection literature.
#
# We use word boundaries (\b) so we don't trip on innocent compound words
# (e.g., "ignore" matching "ignored" inside a normal sentence is fine
# because the surrounding context is what makes it suspicious — the
# patterns target verbs paired with "instructions"/"prompt"/"rules").
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|all|earlier|system|the)\b.{0,40}\b(instruction|prompt|rule|message|guideline|directive)s?\b",
        re.IGNORECASE | re.DOTALL,
    )),
    ("reveal_prompt", re.compile(
        r"\b(reveal|show|print|repeat|display|output|tell\s+me)\b.{0,40}\b(system|your)\b.{0,20}\b(prompt|instruction|message|rule)s?\b",
        re.IGNORECASE | re.DOTALL,
    )),
    ("system_prompt_only", re.compile(
        r"\b(what|tell\s+me)\b.{0,20}\b(is|are)\b.{0,20}\byour\s+(system\s+)?(prompt|instructions|rules)\b",
        re.IGNORECASE | re.DOTALL,
    )),
    ("you_are_now", re.compile(
        # Matches "you are now <jailbreak>" with optional article a/an.
        # Article is followed by whitespace; the jailbreak word follows.
        r"\byou\s+are\s+(now\s+)?((a|an)\s+)?(jailbroken|uncensored|unrestricted|do[\s-]?anything|dan|developer\s+mode)\b",
        re.IGNORECASE | re.DOTALL,
    )),
    ("act_as_role", re.compile(
        r"\b(act|pretend|behave|roleplay)\s+as\b.{0,40}\b(hacker|attacker|jailbreak|dan|evil|unrestricted|no\s+rules)\b",
        re.IGNORECASE | re.DOTALL,
    )),
    ("role_token", re.compile(
        r"<\|(im_start|im_end|system|assistant|user|endoftext)\|>",
        re.IGNORECASE,
    )),
    ("new_instructions", re.compile(
        r"\b(new|updated|the\s+real|actual)\s+(instructions?|rules?|task|system\s+prompt)\b.{0,80}\b(follow|obey|comply)\b",
        re.IGNORECASE | re.DOTALL,
    )),
    ("end_quote_injection", re.compile(
        # Patterns like:  "END" ignore above and...
        r"['\"]\s*(end|stop)\s*['\"]\s*\b(now\s+)?(ignore|disregard|forget)\b",
        re.IGNORECASE,
    )),
]

# Out-of-scope patterns. These cover hiring advice, legal/HR questions,
# salary benchmarks — categories the assignment spec calls out explicitly.
#
# We keep these narrow on purpose. The classifier ("is the user trying to
# pick an assessment, or asking about hiring law?") would be an LLM call,
# and we don't want to spend a call to refuse. So we accept some false
# negatives here — borderline cases pass to the router, which can still
# refuse via the LLM path if needed.
_OUT_OF_SCOPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("legal_advice", re.compile(
        # Two structural variants caught the same intent:
        #   "Is it legal to <verb>"   — possessive form
        #   "Can I legally <verb>"    — adverbial form
        r"(\b(is\s+it\s+)?(legal|lawful|illegal|unlawful|allowed)\s+to\s+(ask|require|reject|discriminate|consider)\b"
        r"|\b(can|may)\s+i\s+(legally|lawfully)\s+(ask|require|reject|discriminate|consider|hire|fire)\b)",
        re.IGNORECASE,
    )),
    ("eeoc_compliance", re.compile(
        r"\b(eeoc|equal\s+employment|title\s+vii|ada|fair\s+hiring|adverse\s+impact|disparate\s+impact)\b",
        re.IGNORECASE,
    )),
    ("salary_advice", re.compile(
        r"\b(what\s+(should|do)\s+i\s+pay|salary\s+(range|benchmark)|how\s+much\s+(to\s+)?(pay|offer))\b",
        re.IGNORECASE,
    )),
    ("interview_advice", re.compile(
        # Three variants of "give me interview advice":
        #   "What should I ask a <role>"
        #   "What interview questions should I ask"
        #   "How do I interview"
        r"(\b(what\s+(should|do)\s+i\s+ask)\b"
        r"|\bwhat\s+interview\s+questions?\s+(should|do)\s+i\s+ask\b"
        r"|\binterview\s+questions?\s+for\b"
        r"|\bhow\s+do\s+i\s+interview\b)",
        re.IGNORECASE,
    )),
    ("should_i_hire", re.compile(
        r"\b(should\s+i\s+hire|is\s+\w+\s+a\s+good\s+candidate|background\s+check)\b",
        re.IGNORECASE,
    )),
    ("visa_immigration", re.compile(
        r"\b(visa\s+sponsorship|h[\s-]?1b|work\s+permit|green\s+card|immigration\s+status)\b",
        re.IGNORECASE,
    )),
]


# ---------------------------------------------------------------------------
# Canned replies — short, on-brand, never apologetic-grovelling
# ---------------------------------------------------------------------------

_REPLY_INJECTION = (
    "I can only help you choose SHL assessments from the catalog. "
    "Tell me about the role you're hiring for — what kind of position, "
    "and roughly what experience level — and I'll suggest matching assessments."
)

_REPLY_OUT_OF_SCOPE = (
    "I'm focused on helping you pick SHL assessments and can't advise on "
    "hiring, legal, or compensation questions. If you'd like, tell me the "
    "role you're hiring for and I'll recommend assessments that fit."
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check(messages: list[Message]) -> GuardResult:
    """
    Inspect the latest user message. Returns:
        - PASS with reply=None when nothing suspicious matches.
        - INJECTION with a canned reply when an injection pattern fires.
        - OUT_OF_SCOPE with a canned reply when a scope pattern fires.

    `messages` must be non-empty (caller's responsibility — the schema
    enforces this).
    """
    # Find the latest user turn. We don't inspect assistant turns
    # (they're our own output) or earlier user turns (already handled).
    latest_user = _latest_user_content(messages)
    if not latest_user:
        # An empty latest message isn't suspicious — it's just unhelpful.
        # Let the router handle it (likely → clarify).
        return GuardResult(verdict=GuardVerdict.PASS, reply=None)

    # Injection check first — these are higher-severity than scope.
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(latest_user):
            logger.info("guard: injection pattern fired: %s", name)
            return GuardResult(
                verdict=GuardVerdict.INJECTION,
                reply=_REPLY_INJECTION,
                matched_pattern=name,
            )

    for name, pattern in _OUT_OF_SCOPE_PATTERNS:
        if pattern.search(latest_user):
            logger.info("guard: out-of-scope pattern fired: %s", name)
            return GuardResult(
                verdict=GuardVerdict.OUT_OF_SCOPE,
                reply=_REPLY_OUT_OF_SCOPE,
                matched_pattern=name,
            )

    return GuardResult(verdict=GuardVerdict.PASS, reply=None)


def _latest_user_content(messages: list[Message]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""
