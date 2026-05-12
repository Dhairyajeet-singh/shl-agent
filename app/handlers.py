"""
Intent handlers.

One function per intent. Each handler:

    1. Decides what (if any) retrieval to run.
    2. Builds an intent-specific prompt.
    3. Calls the LLM in the appropriate shape (chat, classify, or
       extract_json).
    4. Returns a `HandlerResult` — never a final API response.

The pipeline then takes the result, grounds names → URLs, and builds the
schema response. Handlers do NOT mint URLs themselves.

Why these handlers are separate from the pipeline
-------------------------------------------------
Each intent's logic is self-contained and independently testable. The
pipeline is a thin composition layer. This separation is what lets us
unit-test "given these constraints and these retrieved candidates, does
the recommend handler pick reasonable names?" without spinning up the
whole agent.

Why prompts live next to handlers, not in a `prompts/` directory
-----------------------------------------------------------------
Each prompt is tightly bound to one handler's logic. Splitting prompts
into their own files would force readers to chase two files for one
behavior. We keep system prompts as module-level constants right above
the handler that uses them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

from app.catalog import CatalogRecord
from app.constraints import Constraints
from app.llm import LLMClient, LLMError
from app.retrieval import DEFAULT_TOP_K, Filters, HybridIndex, RetrievalResult
from app.router import Intent
from app.schema import Message

logger = logging.getLogger("shl-agent.handlers")


# Maximum candidates a handler ever asks the LLM to pick from. Sized to
# fit comfortably in the prompt without crowding out the conversation.
RECOMMEND_TOP_K = 15

# Minimum shortlist size before we'll consider it acceptable. Below this
# we top up from retrieval directly.
MIN_SHORTLIST = 1


# ---------------------------------------------------------------------------
# Handler result — the contract between handlers and pipeline
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class HandlerResult:
    """
    The structured output of any handler.

    Fields:
      reply         — natural-language response shown to the user.
      selected_names — names of catalog products to include in the
                       shortlist. Empty for clarify/refuse/compare.
                       The pipeline resolves these to URLs via grounding.
      end_of_conversation_hint — handler's vote on the spec's end-of-
                       conversation field. True only when a shortlist
                       was committed (recommend / refine).
    """
    reply: str
    selected_names: tuple[str, ...] = ()
    end_of_conversation_hint: bool = False


# ===========================================================================
# Clarify handler
# ===========================================================================

_CLARIFY_SYSTEM = """\
You help recruiters find SHL assessments. Right now you don't have enough information to recommend yet.

Ask ONE focused follow-up question to narrow things down. Pick the most useful axis to ask about given what's missing.

Rules:
- One question only. Brief and direct (under 25 words).
- Do NOT list options or offer choices unless one would obviously help.
- Do NOT apologize or pad with filler ("Sure thing!", "Great question!").
- Do NOT ask about axes the user has already declined (those are listed below).
- If the user has given you a role but no seniority, ask about seniority.
- If they have nothing, ask what role they're hiring for.
- Never ask about anything outside SHL assessment selection.
"""


def handle_clarify(
    messages: list[Message],
    constraints: Constraints,
    llm: LLMClient,
) -> HandlerResult:
    """Produce a single focused clarifying question."""
    missing = _missing_axes(constraints)
    declined = list(constraints.user_no_preference_on)

    # Compact context for the prompt
    user = (
        f"Conversation so far (last 6 turns):\n"
        + _format_recent_history(messages, n=6)
        + "\n\nWhat we know:\n"
        + _format_constraints(constraints)
        + f"\n\nAxes user has declined to specify: {declined or 'none'}"
        + f"\nMost useful axes still missing: {missing or 'none'}"
        + "\n\nAsk one focused question."
    )

    try:
        reply = llm.chat(system=_CLARIFY_SYSTEM, user=user, temperature=0.3)
    except LLMError as e:
        logger.warning("clarify handler LLM error, using fallback: %s", e)
        reply = _clarify_fallback(constraints)

    reply = reply.strip()
    if not reply:
        reply = _clarify_fallback(constraints)

    return HandlerResult(reply=reply, selected_names=(), end_of_conversation_hint=False)


def _clarify_fallback(constraints: Constraints) -> str:
    """Deterministic fallback when LLM is unavailable. Defensive only."""
    if not constraints.has_role():
        return "What role are you hiring for?"
    if "seniority" not in constraints.user_no_preference_on and not constraints.seniority:
        return f"What seniority level are you looking at for the {constraints.role} role?"
    return "Anything specific I should focus the assessments on — coding skill, personality fit, or general aptitude?"


def _missing_axes(constraints: Constraints) -> list[str]:
    """Axes the agent might usefully ask about, sorted by priority."""
    declined = set(constraints.user_no_preference_on)
    candidates: list[str] = []
    if not constraints.has_role():
        candidates.append("role")
    if "seniority" not in declined and not constraints.seniority:
        candidates.append("seniority")
    if "skill_focus" not in declined and not constraints.skill_focus:
        candidates.append("skill_focus")
    return candidates


# ===========================================================================
# Recommend / Refine handlers
# ===========================================================================
#
# Recommend and refine share a prompt skeleton because the LLM's job is
# the same: pick 1-10 names from a candidate list. The only difference is
# the framing line ("here's a fresh shortlist" vs. "here's an updated
# shortlist"). We keep them as separate handlers because the pipeline
# routes them differently and they may diverge as we tune.

_RECOMMEND_SYSTEM = """\
You help recruiters choose SHL assessments. The user has given you enough information for a shortlist.

Your task: from the candidate list below, pick 1-10 assessments that best match the user's needs and write a short reply.

Strict rules:
- Pick names EXACTLY as they appear in the candidate list. Do not invent, abbreviate, or paraphrase names.
- 1-10 names. Prefer 3-6 unless the user asked for more or fewer.
- Order matters — best fit first.
- The reply should be one or two sentences explaining the shortlist in plain language. Do NOT include URLs. Do NOT include the full list inside the reply text — the names go in the "names" array only.
- Do NOT mention assessments not in the candidate list, even if you know they exist.

Return JSON ONLY in this schema:
{
  "reply": string,
  "names": [string, ...]
}
"""


def handle_recommend(
    messages: list[Message],
    constraints: Constraints,
    index: HybridIndex,
    llm: LLMClient,
    is_refine: bool = False,
) -> HandlerResult:
    """
    Build a shortlist of 1-10 catalog assessments grounded in retrieval.

    Used for both `recommend` and `refine` (when `is_refine=True`). The
    only behavioral difference is the framing line in the user prompt.
    """
    candidates = _retrieve_for_constraints(constraints, index)

    if not candidates:
        # Truly nothing matched. This is rare — the catalog has 377
        # records covering almost everything — but if a user's filters
        # are pathological (e.g. duration <= 1min French personality),
        # we fall through to a graceful "couldn't find anything" reply.
        logger.warning("recommend: zero candidates after retrieval. constraints=%s", constraints.to_dict())
        return HandlerResult(
            reply=(
                "I couldn't find assessments matching every constraint. "
                "Could you relax one of them — for example, the language or duration?"
            ),
            selected_names=(),
            end_of_conversation_hint=False,
        )

    framing = (
        "The user has refined their request. Update the shortlist accordingly; keep prior matches that still fit."
        if is_refine
        else "Build a fresh shortlist for the user's needs."
    )

    user = (
        f"{framing}\n\n"
        "What we know about the user's needs:\n"
        + _format_constraints(constraints)
        + "\n\nConversation (last 8 turns):\n"
        + _format_recent_history(messages, n=8)
        + "\n\nCandidate assessments (pick names from THIS LIST only):\n"
        + _format_candidates(candidates)
        + "\n\nReturn JSON with `reply` and `names`."
    )

    payload = _extract_json_safely(llm, _RECOMMEND_SYSTEM, user)

    reply_text = _clean_reply(payload.get("reply"))
    names = _clean_name_list(payload.get("names"))

    # If the LLM emitted no usable names, fall back to the top-3
    # retrieved candidates directly. This is the "never return an empty
    # shortlist when retrieval had real results" guarantee.
    if not names:
        logger.warning("recommend: LLM returned no names; falling back to top retrieval")
        names = tuple(c.record.name for c in candidates[:3])
        if not reply_text:
            reply_text = "Here are the assessments that look like the closest match."

    if not reply_text:
        reply_text = "Here are a few assessments that fit." if not is_refine else "Updated shortlist:"

    return HandlerResult(
        reply=reply_text,
        selected_names=names,
        end_of_conversation_hint=True,
    )


def handle_refine(
    messages: list[Message],
    constraints: Constraints,
    index: HybridIndex,
    llm: LLMClient,
) -> HandlerResult:
    """Thin wrapper — refine is recommend with different framing."""
    return handle_recommend(messages, constraints, index, llm, is_refine=True)


# ===========================================================================
# Compare handler
# ===========================================================================

_COMPARE_SYSTEM = """\
You help recruiters compare SHL assessments.

You will be given 2-3 specific assessments with their full catalog data. Produce a clear head-to-head comparison.

Strict rules:
- Use ONLY the data shown. Do not draw on outside knowledge of these products.
- Cover: what each measures, format/duration, suitable job levels, key differences.
- Plain prose, 4-8 sentences total. No bullet lists, no tables — keep it conversational.
- Do NOT recommend one over the other unless the user's needs clearly favor one. State that the choice depends on the use case if it's not obvious.
- Do NOT include URLs.

Return your comparison as plain text. (No JSON, just the comparison itself.)
"""


def handle_compare(
    messages: list[Message],
    constraints: Constraints,
    catalog_lookup,  # callable: name -> CatalogRecord | None
    llm: LLMClient,
) -> HandlerResult:
    """
    Compare 2-3 named assessments. Retrieval is exact-name resolution
    via the catalog — we do NOT use semantic retrieval here.

    `catalog_lookup` is a callable so we don't couple this handler to
    the Catalog class directly — easier to test.
    """
    # Primary source of product names: the constraint extractor.
    names_to_try = list(constraints.named_products)

    # Backup: if the extractor missed them, attempt to pull them from the
    # latest user message via a "compare X and Y" pattern match.
    if len(names_to_try) < 2:
        names_to_try.extend(_extract_compare_targets_from_text(_latest_user(messages)))

    if len(names_to_try) < 2:
        return HandlerResult(
            reply="Which two assessments would you like me to compare?",
            selected_names=(),
            end_of_conversation_hint=False,
        )
    if len(constraints.named_products) < 2:
        # Router should have caught this. Defensive degradation: fall
        # back to a clarify reply.
        return HandlerResult(
            reply="Which two assessments would you like me to compare?",
            selected_names=(),
            end_of_conversation_hint=False,
        )

    # Resolve up to 3 named products. More than 3 makes the comparison
    # too sprawling for a chat reply.
    records: list[CatalogRecord] = []
    unresolved: list[str] = []
    for name in constraints.named_products[:3]:
        rec = catalog_lookup(name)
        if rec is not None:
            records.append(rec)
        else:
            unresolved.append(name)

    if len(records) < 2:
        # We couldn't resolve at least two products. Honest failure.
        msg_parts = []
        if unresolved:
            msg_parts.append(
                f"I couldn't find {' or '.join(repr(n) for n in unresolved)} in the SHL catalog."
            )
        msg_parts.append(
            "Could you check the names? Compare works with exact catalog assessment names."
        )
        return HandlerResult(
            reply=" ".join(msg_parts),
            selected_names=(),
            end_of_conversation_hint=False,
        )

    user = (
        "Compare these assessments. Use only the data shown.\n\n"
        + _format_records_full(records)
        + "\n\nWrite the comparison as plain text (4-8 sentences)."
    )

    try:
        reply = llm.chat(system=_COMPARE_SYSTEM, user=user, temperature=0.2)
    except LLMError as e:
        logger.warning("compare handler LLM error: %s", e)
        reply = _compare_fallback(records)

    reply = reply.strip()
    if not reply:
        reply = _compare_fallback(records)

    # NOTE: compare's reply text answers the question; we do not return
    # a recommendations array. end_of_conversation stays False because
    # the user may follow up with a recommend request.
    return HandlerResult(reply=reply, selected_names=(), end_of_conversation_hint=False)


def _compare_fallback(records: list[CatalogRecord]) -> str:
    """Mechanical fallback comparison when LLM is unavailable."""
    parts = []
    for r in records:
        d = f"{r.duration_minutes} min" if r.duration_minutes else "duration unspecified"
        parts.append(f"{r.name} ({r.test_type_full}, {d}): {r.description}")
    return " ".join(parts)


# ===========================================================================
# Refuse handler
# ===========================================================================

# Used only when something out-of-scope reaches the agent after the
# pre-LLM guard. The guard catches most cases; this is the
# defense-in-depth backstop.

_REFUSE_REPLY = (
    "I'm focused on helping you choose SHL assessments from the catalog. "
    "Tell me about the role you're hiring for and I'll suggest matching options."
)


def handle_refuse(
    messages: list[Message],
    constraints: Constraints,
    llm: LLMClient,
) -> HandlerResult:
    """Canned refusal. No LLM call needed."""
    return HandlerResult(reply=_REFUSE_REPLY, selected_names=(), end_of_conversation_hint=False)


# ===========================================================================
# Shared helpers
# ===========================================================================

def _retrieve_for_constraints(
    constraints: Constraints,
    index: HybridIndex,
) -> list[RetrievalResult]:
    """
    Build a retrieval query from the constraints + run the hybrid index.

    Query construction is deliberate: we concatenate the strongest signals
    (role, skill_focus, JD) and let the BM25 + dense fusion sort them.
    Structured constraints (language, duration, test_type if known) go
    through as post-filters so we don't lose recall.
    """
    query_parts: list[str] = []
    if constraints.role:
        query_parts.append(constraints.role)
    if constraints.skill_focus:
        query_parts.extend(constraints.skill_focus)
    if constraints.job_description:
        query_parts.append(constraints.job_description)
    if constraints.seniority:
        query_parts.append(constraints.seniority)

    query = " ".join(query_parts).strip()
    if not query:
        return []

    filters = Filters(
        language=constraints.language,
        duration_max_min=constraints.duration_max_min,
    )

    return index.search_with_topup(
        query=query,
        top_k=RECOMMEND_TOP_K,
        filters=filters,
        min_results=5,
    )


def _extract_json_safely(llm: LLMClient, system: str, user: str) -> dict:
    """Wrap llm.extract_json with a single try-except. Empty dict on failure."""
    try:
        return llm.extract_json(system=system, user=user)
    except LLMError as e:
        logger.warning("handler JSON extraction failed: %s", e)
        return {}


def _clean_reply(value) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _clean_name_list(value) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    out: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return tuple(out[:10])  # spec cap


def _format_recent_history(messages: list[Message], n: int = 8) -> str:
    """Render the last N messages as a compact transcript."""
    recent = messages[-n:] if len(messages) > n else messages
    parts = []
    for m in recent:
        content = m.content if len(m.content) <= 600 else m.content[:600] + " […]"
        parts.append(f"[{m.role.upper()}] {content}")
    return "\n".join(parts)


def _format_constraints(c: Constraints) -> str:
    """Render constraints as a compact bullet list for prompts."""
    lines = []
    if c.role:
        lines.append(f"- Role: {c.role}")
    if c.seniority:
        lines.append(f"- Seniority: {c.seniority}")
    if c.skill_focus:
        lines.append(f"- Skill focus: {', '.join(c.skill_focus)}")
    if c.language:
        lines.append(f"- Language: {c.language}")
    if c.duration_max_min:
        lines.append(f"- Duration limit: <= {c.duration_max_min} min")
    if c.job_description:
        jd = c.job_description
        if len(jd) > 400:
            jd = jd[:400] + " […]"
        lines.append(f"- Job description: {jd}")
    if c.user_no_preference_on:
        lines.append(f"- User has no preference on: {', '.join(c.user_no_preference_on)}")
    return "\n".join(lines) if lines else "(no constraints extracted yet)"


def _format_candidates(candidates: Sequence[RetrievalResult]) -> str:
    """
    Render the retrieved candidates compactly. Each line:
        [TYPE] Name | duration | one-line description

    No URLs. The LLM picks names; the pipeline resolves names to URLs.
    """
    lines = []
    for r in candidates:
        rec = r.record
        dur = f"{rec.duration_minutes}m" if rec.duration_minutes else "—"
        # Description is the most token-heavy field; clip aggressively
        desc = rec.description
        if len(desc) > 200:
            desc = desc[:200].rsplit(" ", 1)[0] + "…"
        lines.append(f"[{rec.test_type}] {rec.name} | {dur} | {desc}")
    return "\n".join(lines)


def _format_records_full(records: Sequence[CatalogRecord]) -> str:
    """
    Detailed render for the compare handler. Includes more fields than
    the candidate render, but still no URLs.
    """
    blocks = []
    for r in records:
        dur = f"{r.duration_minutes} minutes" if r.duration_minutes else "duration not listed"
        levels = ", ".join(r.job_levels) if r.job_levels else "any level"
        langs = ", ".join(r.languages[:5]) if r.languages else "language not listed"
        blocks.append(
            f"=== {r.name} ===\n"
            f"Category: {r.test_type_full}\n"
            f"Duration: {dur}\n"
            f"Job levels: {levels}\n"
            f"Languages: {langs}\n"
            f"Description: {r.description}"
        )
    return "\n\n".join(blocks)

def _latest_user(messages: list[Message]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""


def _extract_compare_targets_from_text(text: str) -> list[str]:
    """
    Pull "X and Y" candidates out of "compare X and Y" / "difference
    between X and Y" patterns. Returns a 0-2 item list. The downstream
    catalog fuzzy match decides whether they're real products.
    """
    import re as _re
    m = _re.search(
        r"\b(?:difference\s+between|compare|comparing)\s+(.+?)\s+(?:and|vs\.?|versus|or|with)\s+(.+?)(?:\?|\.|$)",
        text,
        _re.IGNORECASE,
    )
    if not m:
        return []
    a = m.group(1).strip(" .,?'\"")
    b = m.group(2).strip(" .,?'\"")
    return [a, b]
# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------

def dispatch(
    intent: Intent,
    messages: list[Message],
    constraints: Constraints,
    index: HybridIndex,
    catalog_lookup,
    llm: LLMClient,
) -> HandlerResult:
    """Single entry point. Routes Intent → handler."""
    if intent == Intent.CLARIFY:
        return handle_clarify(messages, constraints, llm)
    if intent == Intent.RECOMMEND:
        return handle_recommend(messages, constraints, index, llm, is_refine=False)
    if intent == Intent.REFINE:
        return handle_refine(messages, constraints, index, llm)
    if intent == Intent.COMPARE:
        return handle_compare(messages, constraints, catalog_lookup, llm)
    if intent == Intent.REFUSE:
        return handle_refuse(messages, constraints, llm)
    # Unreachable given the Intent enum, but defensive
    logger.error("unknown intent %r; falling back to clarify", intent)
    return handle_clarify(messages, constraints, llm)
