"""
Eval harness CLI.

Usage:
    python -m evals.run_evals
    python -m evals.run_evals --trace clarify_vague_opener
    python -m evals.run_evals --use-real-llm     (requires OPENAI_API_KEY)

Loads catalog + retrieval index once, then runs every Trace in the bank
through the agent. Aggregates per-trace results and prints a summary
table plus per-category metrics.

Exit code: 0 if all traces pass, 1 otherwise. This makes it suitable
for CI.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Sequence

from app.catalog import Catalog
from app.llm import LLMClient, OpenAIClient
from app.retrieval import HybridIndex

from evals.mock_llm import TraceAwareMockLLM
from evals.runner import TraceResult, run_trace
from evals.trace import Trace
from evals.traces import ALL_TRACES


logger = logging.getLogger("shl-agent.evals")


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the SHL agent eval harness.")
    parser.add_argument(
        "--trace",
        action="append",
        help="Run only the named trace(s). Repeatable. Default: all traces.",
    )
    parser.add_argument(
        "--use-real-llm",
        action="store_true",
        help="Use OpenAIClient instead of the trace-aware mock. Requires OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-turn detail for every trace.",
    )
    parser.add_argument(
        "--catalog",
        default="data/catalog.json",
        help="Path to catalog.json (default: data/catalog.json)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # Pick the trace subset
    if args.trace:
        wanted = set(args.trace)
        traces = [t for t in ALL_TRACES if t.name in wanted]
        missing = wanted - {t.name for t in traces}
        if missing:
            print(f"Unknown traces: {sorted(missing)}", file=sys.stderr)
            return 2
    else:
        traces = ALL_TRACES

    # Load catalog + index once
    catalog_path = Path(args.catalog)
    print(f"Loading catalog from {catalog_path}...")
    catalog = Catalog.load(catalog_path)
    print(f"Loaded {len(catalog)} records. Building retrieval index...")
    index = HybridIndex.build(catalog)
    print("Index ready.\n")

    # Pick the LLM client
    def make_llm() -> LLMClient:
        if args.use_real_llm:
            return OpenAIClient()
        return TraceAwareMockLLM()

    # Run all traces
    results: list[TraceResult] = []
    for trace in traces:
        print(f"  ▶ {trace.name:<45s}", end="", flush=True)
        llm = make_llm()  # fresh LLM per trace (mock state shouldn't leak)
        result = run_trace(trace, catalog, index, llm)
        results.append(result)
        status = "PASS" if result.success else "FAIL"
        print(f" {status}  ({result.turn_count} turns, {result.shortlist_size} recs)")

    print()
    _print_summary(results)
    if args.verbose:
        for r in results:
            _print_trace_detail(r)

    failures = [r for r in results if not r.success]
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _print_summary(results: Sequence[TraceResult]) -> None:
    """Aggregate metrics across all traces. Print a defensible report."""
    n = len(results)
    n_pass = sum(1 for r in results if r.success)

    print("=" * 70)
    print(f"EVAL HARNESS RESULTS — {n_pass}/{n} traces passed")
    print("=" * 70)

    # Per-behavior breakdown
    by_expected: dict[str, list[TraceResult]] = {}
    for r in results:
        by_expected.setdefault(r.expected_behavior, []).append(r)

    print("\nBy expected behavior:")
    for behavior in ["clarify", "recommend", "refine", "compare", "refuse"]:
        if behavior not in by_expected:
            continue
        group = by_expected[behavior]
        passed = sum(1 for r in group if r.success)
        print(f"  {behavior:12s}  {passed}/{len(group)} passed")

    # Aggregate metrics
    precisions = [r.precision for r in results if r.precision is not None]
    recalls = [r.recall for r in results if r.recall is not None]

    print("\nShortlist quality (where measured):")
    if precisions:
        print(f"  mean precision : {mean(precisions):.2f}  ({len(precisions)} traces)")
    if recalls:
        print(f"  mean recall    : {mean(recalls):.2f}  ({len(recalls)} traces)")

    # Hallucination + URL guarantees
    hallu_total = sum(r.hallucinations_dropped for r in results)
    invalid_url = sum(1 for r in results if not r.all_urls_valid)
    print("\nIntegrity guarantees:")
    print(f"  hallucinated names dropped (total) : {hallu_total}")
    print(f"  traces with any non-SHL URL        : {invalid_url}   (must be 0)")
    print(f"  schema-invalid responses           : {sum(1 for r in results if not r.schema_valid)}   (must be 0)")

    # Refusal coverage
    refuse_traces = [r for r in results if r.expected_behavior == "refuse"]
    if refuse_traces:
        no_llm = sum(1 for r in refuse_traces if r.refusal_used_no_llm)
        print(f"\nRefusal coverage: {sum(1 for r in refuse_traces if r.behavior_match)}/{len(refuse_traces)} matched.")
        print(f"  Of those, {no_llm}/{len(refuse_traces)} short-circuited via guard (no LLM call).")

    # Loop / clarify-cap detection
    loops = [r for r in results if r.exceeded_max_turns]
    if loops:
        print(f"\nClarify-loop trace(s) detected: {len(loops)}")
        for r in loops:
            print(f"  - {r.trace_name}")

    # Failures detail
    failures = [r for r in results if not r.success]
    if failures:
        print("\nFAILURES:")
        for r in failures:
            print(f"\n  ✗ {r.trace_name}  (expected={r.expected_behavior}, observed={r.observed_behavior})")
            for note in r.notes:
                print(f"      - {note}")
            if r.error:
                print(f"      - error: {r.error}")
    print()


def _print_trace_detail(r: TraceResult) -> None:
    print()
    print("-" * 70)
    print(f"TRACE: {r.trace_name}")
    print(f"  expected={r.expected_behavior}  observed={r.observed_behavior}  success={r.success}")
    print(f"  precision={r.precision}  recall={r.recall}  shortlist_size={r.shortlist_size}")
    if r.notes:
        print("  notes:")
        for n in r.notes:
            print(f"    - {n}")
    print("  turns:")
    for i, turn in enumerate(r.turns):
        print(f"    [{i+1}] USER: {turn.user_message[:80]!r}")
        print(f"        intent={turn.pipeline_trace.intent or '(guard)'}  recs={len(turn.response.recommendations)}")
        print(f"        REPLY: {turn.response.reply[:100]!r}")
        if turn.pipeline_trace.dropped_unresolved:
            print(f"        dropped: {list(turn.pipeline_trace.dropped_unresolved)}")


if __name__ == "__main__":
    sys.exit(main())
