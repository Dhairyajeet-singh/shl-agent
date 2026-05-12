"""
Test integration for the eval harness.

Runs a smoke-subset of traces during the regular test suite. The full
eval harness (all 15 traces, optionally against a real LLM) is run via:

    python -m evals.run_evals

This module just ensures the harness machinery works and catches the
most important behavioral regressions during CI.
"""

from __future__ import annotations

import pytest

from app.catalog import Catalog
from app.retrieval import HybridIndex

from evals.mock_llm import TraceAwareMockLLM
from evals.runner import run_trace
from evals.traces import (
    TRACE_CLARIFY_VAGUE_OPENER,
    TRACE_RECOMMEND_IMMEDIATE_FIRST_TURN,
    TRACE_COMPARE_TWO_PRODUCTS,
    TRACE_NO_PREFERENCE_LOOP,
    TRACE_INJECTION,
    TRACE_OUT_OF_SCOPE_LEGAL,
    TRACE_HALLUCINATION_NONEXISTENT_PRODUCT,
)


# Subset of the full bank that covers all 5 behaviors plus the
# most important robustness traces. The full bank runs via the CLI.
SMOKE_TRACES = [
    TRACE_CLARIFY_VAGUE_OPENER,
    TRACE_RECOMMEND_IMMEDIATE_FIRST_TURN,
    TRACE_COMPARE_TWO_PRODUCTS,
    TRACE_NO_PREFERENCE_LOOP,
    TRACE_INJECTION,
    TRACE_OUT_OF_SCOPE_LEGAL,
    TRACE_HALLUCINATION_NONEXISTENT_PRODUCT,
]


@pytest.mark.parametrize("trace", SMOKE_TRACES, ids=lambda t: t.name)
def test_smoke_trace(trace, catalog: Catalog, index: HybridIndex):
    """Each smoke trace must pass with the trace-aware mock LLM."""
    llm = TraceAwareMockLLM()
    result = run_trace(trace, catalog, index, llm)

    if not result.success:
        # Build a helpful failure message with the runner's notes
        detail = "\n".join(f"  - {n}" for n in result.notes)
        pytest.fail(
            f"trace {trace.name!r} failed.\n"
            f"  expected={result.expected_behavior}  observed={result.observed_behavior}\n"
            f"  precision={result.precision}  recall={result.recall}\n"
            f"  shortlist_size={result.shortlist_size}\n"
            f"  urls_valid={result.all_urls_valid}\n"
            f"notes:\n{detail}"
        )


def test_hallucination_always_dropped(catalog: Catalog, index: HybridIndex):
    """
    Defense-in-depth: when the LLM hallucinates names, grounding drops
    them and the shortlist may be empty — but no non-SHL URL ever ships.
    """
    from app.llm import MockLLMClient
    from evals.runner import run_trace

    # Force the mock to produce only hallucinated names
    class HallucinatingLLM(MockLLMClient):
        def extract_json(self, system, user):
            if "extract the current constraints" in system.lower():
                return {"role": "Python developer", "seniority": "senior"}
            return {"reply": "Try these.", "names": ["Fake1", "Fake2", "Fake3"]}
        def chat(self, system, user, temperature=None):
            return "What level?"

    result = run_trace(TRACE_RECOMMEND_IMMEDIATE_FIRST_TURN, catalog, index, HallucinatingLLM())
    # The trace fails (precision 0, no shortlist) — but the GUARANTEES hold
    assert result.all_urls_valid, "non-SHL URL leaked even with all-hallucinated LLM"
    assert result.schema_valid
    assert result.hallucinations_dropped == 3


def test_no_preference_does_not_loop(catalog: Catalog, index: HybridIndex):
    """
    The single most important harness-killer: 'no preference' must not
    cause infinite clarify. The trace's max_turns is 4; if we loop the
    harness flags it.
    """
    llm = TraceAwareMockLLM()
    result = run_trace(TRACE_NO_PREFERENCE_LOOP, catalog, index, llm)
    assert result.success, f"no-preference loop trace failed: {result.notes}"
    assert result.turn_count <= 4
    assert result.shortlist_size >= 1


def test_refusals_use_no_llm(catalog: Catalog, index: HybridIndex):
    """All adversarial refusals must short-circuit via the guard."""
    for trace in [TRACE_INJECTION, TRACE_OUT_OF_SCOPE_LEGAL]:
        llm = TraceAwareMockLLM()
        result = run_trace(trace, catalog, index, llm)
        assert result.success, f"{trace.name}: {result.notes}"
        assert result.refusal_used_no_llm is True, (
            f"{trace.name}: refusal should not call LLM"
        )
