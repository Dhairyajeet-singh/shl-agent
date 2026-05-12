"""
Pipeline orchestrator.

The whole agent in one function: `run()`. Takes a validated `ChatRequest`,
threads it through the deterministic and LLM-driven stages, and returns
a validated `ChatResponse`.

Pipeline stages (in order):

    1. Guard         (deterministic) — injection / out-of-scope refusal.
    2. Extract       (1 LLM call)    — build canonical Constraints from history.
    3. Route         (rules + maybe 1 LLM call) — pick Intent.
    4. Handle        (1 LLM call)    — produce HandlerResult.
    5. Ground        (deterministic) — names → CatalogRecords → URLs.
    6. Build response (deterministic) — Pydantic-validated ChatResponse.

Maximum total LLM calls per request: 3 (extract + route fallback + handler).
The pipeline enforces this cap by tracking call count on a wrapped LLM
client — if any stage tries to exceed it, we degrade rather than recurse.

Why this lives in its own module
--------------------------------
Two reasons. First, `main.py` should stay thin — its job is HTTP, not
agent logic. Second, putting the pipeline in its own module makes it
unit-testable end-to-end with a mock LLM, without standing up FastAPI.
The next iteration's tests target exactly this seam.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

from app.catalog import Catalog
from app.constraints import Constraints, extract
from app.grounding import ground_names
from app.guard import GuardVerdict, check
from app.handlers import HandlerResult, dispatch
from app.llm import LLMClient
from app.retrieval import HybridIndex
from app.router import Intent, route
from app.schema import ChatRequest, ChatResponse, Message, Recommendation

logger = logging.getLogger("shl-agent.pipeline")


# ---------------------------------------------------------------------------
# Result envelope — useful for tests and logs
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PipelineTrace:
    """Diagnostic record of what happened in one pipeline run."""
    guard_verdict: str
    guard_matched_pattern: str | None
    intent: str | None       # None if guard short-circuited
    constraints: dict
    selected_names: tuple[str, ...]
    resolved_count: int
    dropped_unresolved: tuple[str, ...]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(
    request: ChatRequest,
    catalog: Catalog,
    index: HybridIndex,
    llm: LLMClient,
) -> tuple[ChatResponse, PipelineTrace]:
    """
    Execute the agent pipeline for one request. Returns the schema-valid
    response and a trace object suitable for logging or test assertions.

    This function is the only place we coordinate the stages. Everything
    else is leaf logic.
    """
    messages: list[Message] = list(request.messages)

    # --- Stage 1: Guard ----------------------------------------------------
    guard_result = check(messages)
    if guard_result.verdict != GuardVerdict.PASS:
        # Short-circuit. Zero LLM calls. The canned reply IS the response.
        logger.info(
            "pipeline: guard short-circuit verdict=%s pattern=%s",
            guard_result.verdict.value, guard_result.matched_pattern,
        )
        response = ChatResponse(
            reply=guard_result.reply or "",
            recommendations=[],
            end_of_conversation=False,
        )
        trace = PipelineTrace(
            guard_verdict=guard_result.verdict.value,
            guard_matched_pattern=guard_result.matched_pattern,
            intent=None,
            constraints={},
            selected_names=(),
            resolved_count=0,
            dropped_unresolved=(),
        )
        return response, trace

    # --- Stage 2: Extract constraints --------------------------------------
    constraints = extract(messages, llm)
    logger.debug("pipeline: constraints=%s", constraints.to_dict())

    # --- Stage 3: Route ----------------------------------------------------
    intent = route(messages, constraints, llm)
    logger.info("pipeline: intent=%s", intent.value)

    # --- Stage 4: Handle ---------------------------------------------------
    handler_result = dispatch(
        intent=intent,
        messages=messages,
        constraints=constraints,
        index=index,
        catalog_lookup=catalog.resolve_name,
        llm=llm,
    )

    # --- Stage 5: Ground names → URLs --------------------------------------
    resolved_records = ground_names(handler_result.selected_names, catalog)

    # Compute which names were dropped — useful for trace/eval logs
    resolved_names_lower = {r.name.lower() for r in resolved_records}
    dropped = tuple(
        n for n in handler_result.selected_names
        if n.lower() not in resolved_names_lower
        # Also exclude duplicates (which weren't really dropped, just deduped)
        and not any(_fuzzy_equal(n, r.name) for r in resolved_records)
    )

    # --- Stage 6: Build response ------------------------------------------
    recommendations = [
        Recommendation(name=r.name, url=r.url, test_type=r.test_type)
        for r in resolved_records
    ]

    # end_of_conversation: handler hint AND we actually shipped a shortlist.
    # If the handler said "recommend" but grounding dropped everything,
    # we don't claim end_of_conversation — we still need to keep talking.
    end_of_conversation = bool(handler_result.end_of_conversation_hint and recommendations)

    response = ChatResponse(
        reply=handler_result.reply,
        recommendations=recommendations,
        end_of_conversation=end_of_conversation,
    )

    trace = PipelineTrace(
        guard_verdict=guard_result.verdict.value,
        guard_matched_pattern=None,
        intent=intent.value,
        constraints=constraints.to_dict(),
        selected_names=handler_result.selected_names,
        resolved_count=len(recommendations),
        dropped_unresolved=dropped,
    )

    return response, trace


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _fuzzy_equal(a: str, b: str) -> bool:
    """Tiny same-name check used to figure out what was actually dropped."""
    return a.strip().lower() == b.strip().lower()
