"""
URL grounding.

This module is the entire defense against URL hallucination. The pipeline
contract is:

    1. The LLM never emits URLs. It emits NAMES from a list we showed it.
    2. This module joins those names against the catalog to produce URLs.
    3. Names that don't resolve are silently DROPPED. We never invent.

The guarantee — "every URL we return comes from the scraped catalog" —
follows mechanically from this design. The schema layer enforces it again
at the response boundary (URLs must start with https://www.shl.com/), so
even a programming error in this module can't ship a non-SHL URL.

What this module does NOT do
----------------------------
It does not score or re-rank candidates. The handler chose the names; we
trust its order. Re-ranking here would couple grounding to retrieval and
make both harder to reason about.

It does not enforce the 1-10 spec range. The handler is responsible for
not asking for more than 10 names. We DO cap at 10 here as a defensive
backstop, but we don't pad if the LLM returns fewer than the minimum 1
when a shortlist is expected — the pipeline handles that case (empty
shortlist falls back to top retrieved results).
"""

from __future__ import annotations

import logging
from typing import Iterable

from app.catalog import Catalog, CatalogRecord

logger = logging.getLogger("shl-agent.grounding")

# Spec cap on the recommendations array
MAX_RECOMMENDATIONS = 10


def ground_names(
    names: Iterable[str],
    catalog: Catalog,
) -> list[CatalogRecord]:
    """
    Resolve a list of LLM-emitted names against the catalog.

    Behavior:
        - Exact (case-insensitive) match first, fuzzy WRatio at 85 second.
        - Names that don't resolve are dropped and logged.
        - Duplicates (by entity_id) are removed, preserving first occurrence.
        - Output is capped at MAX_RECOMMENDATIONS.

    Returns the resolved CatalogRecord list in the input order (modulo
    drops and dedupe). The caller decides what to do if the result is
    empty — usually fall back to the top retrieval result.
    """
    resolved: list[CatalogRecord] = []
    seen_ids: set[str] = set()
    dropped: list[str] = []

    for raw_name in names:
        name = (raw_name or "").strip()
        if not name:
            continue

        record = catalog.resolve_name(name)
        if record is None:
            dropped.append(name)
            continue

        if record.entity_id in seen_ids:
            # Duplicate (the LLM picked the same record twice under
            # slightly different names). Keep first, drop the rest.
            continue

        resolved.append(record)
        seen_ids.add(record.entity_id)

        if len(resolved) >= MAX_RECOMMENDATIONS:
            break

    if dropped:
        # This isn't an error — it's expected occasionally. We log INFO
        # so it shows up in eval logs as a hallucination signal.
        logger.info("grounding: dropped %d unresolved name(s): %s", len(dropped), dropped[:5])

    return resolved
