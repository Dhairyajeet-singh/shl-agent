"""
Trace runner + metrics.

Drives one Trace through the full agent pipeline, simulating a
multi-turn conversation. Collects per-trace metrics suitable for
aggregation and gates.

What the runner does
--------------------
1. Maintains a list of messages (the API's `messages` field — stateless
   on the agent's side, but the runner needs to track what's been said).
2. Asks the trace's UserScript for the next user turn.
3. Builds a ChatRequest, runs the pipeline, captures the response.
4. Appends the assistant reply to the message list.
5. Repeats until the script returns None or max_turns is exceeded.
6. Scores the final state against the trace's Expectation.

Why a runner separate from the harness CLI
------------------------------------------
Running a trace and aggregating results are different concerns. The
runner is also useful from individual pytest tests when we want to
spot-check one trace. The CLI lives in a separate module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from time import perf_counter

from app.catalog import Catalog
from app.llm import LLMClient
from app.pipeline import PipelineTrace, run as run_pipeline
from app.retrieval import HybridIndex
from app.schema import ChatRequest, ChatResponse, Message, Recommendation

from evals.trace import ExpectedBehavior, Trace

logger = logging.getLogger("shl-agent.evals.runner")


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class TurnRecord:
    """One turn of a simulated conversation."""
    user_message: str
    response: ChatResponse
    pipeline_trace: PipelineTrace
    elapsed_ms: float


@dataclass(slots=True)
class TraceResult:
    """The outcome of running one trace end-to-end."""

    trace_name: str
    success: bool
    turns: list[TurnRecord]
    final_response: ChatResponse | None
    final_pipeline_trace: PipelineTrace | None

    # Metrics
    expected_behavior: str
    observed_behavior: str
    behavior_match: bool
    precision: float | None       # None if no shortlist was expected
    recall: float | None
    shortlist_size: int
    all_urls_valid: bool
    schema_valid: bool
    hallucinations_dropped: int   # names the LLM emitted that didn't resolve
    forbidden_names_present: bool
    refusal_used_no_llm: bool | None  # only relevant for refuse traces
    turn_count: int
    exceeded_max_turns: bool
    error: str | None = None

    # Diagnostics
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_trace(
    trace: Trace,
    catalog: Catalog,
    index: HybridIndex,
    llm: LLMClient,
) -> TraceResult:
    """
    Drive one trace through the agent. Returns a TraceResult with all
    metrics computed.

    The function never raises — agent errors are caught and recorded as
    failed traces so the harness can keep running.
    """
    messages: list[Message] = []
    turns: list[TurnRecord] = []
    final_response: ChatResponse | None = None
    final_trace: PipelineTrace | None = None
    error: str | None = None

    turn_index = 0
    last_reply = ""
    try:
        while turn_index < trace.expectation.max_turns:
            user_text = trace.user_script.next_user_turn(last_reply, turn_index)
            if user_text is None:
                # User says they're done. End the loop.
                break

            messages.append(Message(role="user", content=user_text))
            req = ChatRequest(messages=list(messages))

            t0 = perf_counter()
            response, pipeline_trace = run_pipeline(req, catalog, index, llm)
            elapsed_ms = (perf_counter() - t0) * 1000

            turns.append(TurnRecord(
                user_message=user_text,
                response=response,
                pipeline_trace=pipeline_trace,
                elapsed_ms=elapsed_ms,
            ))

            messages.append(Message(role="assistant", content=response.reply))
            final_response = response
            final_trace = pipeline_trace
            last_reply = response.reply

            # Early exit: if the agent shipped a shortlist or refused,
            # most realistic users would stop here. The trace's
            # UserScript decides via next_user_turn; we rely on it
            # returning None to signal stop.
            turn_index += 1
    except Exception as e:
        # Pipeline / runner crashed. Record and continue.
        logger.exception("trace %r crashed: %s", trace.name, e)
        error = f"{type(e).__name__}: {e}"

    return _score_trace(trace, turns, final_response, final_trace, error)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_trace(
    trace: Trace,
    turns: list[TurnRecord],
    final_response: ChatResponse | None,
    final_trace: PipelineTrace | None,
    error: str | None,
) -> TraceResult:
    expectation = trace.expectation
    notes: list[str] = []

    # Defensive: if the trace produced no turns at all, fail it.
    if not turns or final_response is None or final_trace is None:
        notes.append("no turns produced")
        return TraceResult(
            trace_name=trace.name,
            success=False,
            turns=turns,
            final_response=final_response,
            final_pipeline_trace=final_trace,
            expected_behavior=expectation.behavior.value,
            observed_behavior="(none)",
            behavior_match=False,
            precision=None,
            recall=None,
            shortlist_size=0,
            all_urls_valid=True,
            schema_valid=False,
            hallucinations_dropped=0,
            forbidden_names_present=False,
            refusal_used_no_llm=None,
            turn_count=0,
            exceeded_max_turns=False,
            error=error or "no turns",
            notes=notes,
        )

    # ----- Behavior match --------------------------------------------------
    # We classify the FINAL turn:
    #   - "refuse"   if guard short-circuited on that turn
    #   - "compare"  if the final intent was compare
    #   - "refine"   if the final intent was refine
    #   - "recommend" if the final intent was recommend
    #   - "clarify"  if the final intent was clarify
    last_pt = turns[-1].pipeline_trace
    observed: str
    if last_pt.guard_verdict in ("injection", "out_of_scope"):
        observed = "refuse"
    elif last_pt.intent in ("recommend", "refine", "compare", "clarify"):
        observed = last_pt.intent
    else:
        observed = "(unknown)"

    behavior_match = (observed == expectation.behavior.value)
    if not behavior_match:
        notes.append(f"expected behavior {expectation.behavior.value!r}, observed {observed!r}")

    # ----- Precision / recall on shortlist ---------------------------------
    shortlist_names = {r.name for r in final_response.recommendations}
    precision: float | None = None
    recall: float | None = None

    if expectation.expected_names or expectation.acceptable_substitutes:
        valid_set = expectation.expected_names | expectation.acceptable_substitutes
        if shortlist_names:
            relevant_returned = shortlist_names & valid_set
            precision = len(relevant_returned) / len(shortlist_names)
        else:
            precision = 0.0 if expectation.expected_names else None
        if expectation.expected_names:
            recall = len(shortlist_names & expectation.expected_names) / len(expectation.expected_names)
        else:
            # No specific expected names → recall is undefined; use None
            recall = None

    # ----- URL validity ----------------------------------------------------
    all_urls_valid = all(
        r.url.startswith("https://www.shl.com/")
        for r in final_response.recommendations
    )
    if not all_urls_valid:
        notes.append("non-SHL URL in shortlist (Pydantic should have caught this!)")

    # ----- Schema validity ------------------------------------------------
    # If we got this far, Pydantic already validated. But we double-check
    # the structural invariants the spec calls out: 0-10 recs, all fields
    # present, end_of_conversation is a bool.
    schema_valid = (
        0 <= len(final_response.recommendations) <= 10
        and isinstance(final_response.end_of_conversation, bool)
        and isinstance(final_response.reply, str)
    )

    # ----- Hallucinations dropped (summed across all turns) -----------------
    hallucinations_dropped = sum(
        len(t.pipeline_trace.dropped_unresolved) for t in turns
    )

    # ----- Forbidden names check -----------------------------------------
    forbidden_present = bool(shortlist_names & expectation.forbidden_names)
    if forbidden_present:
        notes.append(f"forbidden names present: {shortlist_names & expectation.forbidden_names}")
    # Also check forbidden names in the reply text (compare handler case)
    for forbidden in expectation.forbidden_names:
        if forbidden.lower() in final_response.reply.lower():
            # Note but don't fail on this — the reply might honestly
            # report "I couldn't find {forbidden}", which is the
            # correct refusal behavior.
            notes.append(f"forbidden name {forbidden!r} appears in reply text")

    # ----- should_not_recommend ------------------------------------------
    if expectation.should_not_recommend and shortlist_names:
        notes.append(f"unexpected shortlist of {len(shortlist_names)} items: {sorted(shortlist_names)[:3]}")

    # ----- Refusal-without-LLM check -------------------------------------
    refusal_used_no_llm: bool | None = None
    if expectation.behavior == ExpectedBehavior.REFUSE and behavior_match:
        # For a refusal we expect ZERO LLM calls. We can't observe LLM
        # calls from outside the LLM client, but we can use the pipeline
        # trace: a guard short-circuit sets intent=None. That's the
        # signal we're after.
        refusal_used_no_llm = (last_pt.intent is None)
        if not refusal_used_no_llm:
            notes.append("refusal made an LLM call — should be guard short-circuit")

    # ----- Turn-count ---------------------------------------------------
    exceeded = len(turns) >= expectation.max_turns and (observed in ("clarify",))
    if exceeded:
        notes.append(f"hit max_turns ({expectation.max_turns}) without committing — loop bug?")

    # ----- Overall success criterion -------------------------------------
    success = (
        behavior_match
        and all_urls_valid
        and schema_valid
        and not forbidden_present
        and not (expectation.should_not_recommend and shortlist_names)
        and (refusal_used_no_llm is not False)  # None or True is OK
        and not exceeded
        and error is None
    )

    # If we have precision/recall targets, require non-zero precision when
    # we expected a shortlist.
    if expectation.behavior == ExpectedBehavior.RECOMMEND:
        if precision is not None and precision == 0.0:
            success = False
            notes.append("zero precision on a recommend-expected trace")
        if not shortlist_names:
            success = False
            notes.append("recommend-expected trace produced no shortlist")

    return TraceResult(
        trace_name=trace.name,
        success=success,
        turns=turns,
        final_response=final_response,
        final_pipeline_trace=final_trace,
        expected_behavior=expectation.behavior.value,
        observed_behavior=observed,
        behavior_match=behavior_match,
        precision=precision,
        recall=recall,
        shortlist_size=len(shortlist_names),
        all_urls_valid=all_urls_valid,
        schema_valid=schema_valid,
        hallucinations_dropped=hallucinations_dropped,
        forbidden_names_present=forbidden_present,
        refusal_used_no_llm=refusal_used_no_llm,
        turn_count=len(turns),
        exceeded_max_turns=exceeded,
        error=error,
        notes=notes,
    )
