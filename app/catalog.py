"""
Catalog access layer.

A single place that owns reading `data/catalog.json` and exposing the
records as typed objects. Everything else in the app (retrieval, grounding,
handlers) reads through this module — never directly from disk.

Design notes:
  - The catalog is loaded once at process start and held in memory. 377
    records is tiny; no caching layer needed.
  - We expose three lookup paths:
        all_records()           → the full list
        by_name(name)           → exact name match (case-insensitive)
        by_name_fuzzy(name, t)  → fuzzy match above threshold t
    These are the only two ways downstream code resolves a name to a URL.
    Centralizing the lookup is what makes URL hallucination impossible: the
    LLM emits names, we look them up here, anything that doesn't resolve is
    silently dropped.
  - The dataclass is frozen so downstream code can't accidentally mutate
    catalog state.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rapidfuzz import fuzz, process


@dataclass(frozen=True, slots=True)
class CatalogRecord:
    """One normalized SHL assessment. Mirrors the schema in scraper/normalize.py."""
    entity_id: str
    name: str
    url: str
    description: str
    test_type: str           # single letter A/B/C/D/E/K/P/S
    test_type_full: str      # human-readable
    categories: tuple[str, ...]
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    duration_minutes: int | None
    remote_testing: bool
    adaptive: bool

    @classmethod
    def from_dict(cls, d: dict) -> "CatalogRecord":
        return cls(
            entity_id=d["entity_id"],
            name=d["name"],
            url=d["url"],
            description=d["description"],
            test_type=d["test_type"],
            test_type_full=d["test_type_full"],
            categories=tuple(d.get("categories", [])),
            job_levels=tuple(d.get("job_levels", [])),
            languages=tuple(d.get("languages", [])),
            duration_minutes=d.get("duration_minutes"),
            remote_testing=bool(d.get("remote_testing", False)),
            adaptive=bool(d.get("adaptive", False)),
        )


class Catalog:
    """Loaded catalog with lookup indices. Construct once, reuse everywhere."""

    def __init__(self, records: list[CatalogRecord]) -> None:
        self._records: list[CatalogRecord] = records
        # Case-insensitive exact lookup. Names are unique in the SHL catalog,
        # but in the rare case of a collision we keep the first occurrence
        # (sorted alphabetically by the normalizer, so this is deterministic).
        self._by_name_lower: dict[str, CatalogRecord] = {}
        for r in records:
            key = r.name.lower()
            self._by_name_lower.setdefault(key, r)
        self._all_names: list[str] = [r.name for r in records]
        # Pre-lowered corpus for fuzzy matching. Calibration showed that
        # WRatio is sensitive to case differences ("verify g+" vs "Verify - G+"
        # scored 70 raw but 95 with both sides lowercased). Pre-computing
        # the lowered list keeps matching fast and consistent.
        self._all_names_lower: list[str] = [n.lower() for n in self._all_names]

    # --- factory ---------------------------------------------------------

    @classmethod
    def load(cls, path: Path | str) -> "Catalog":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        records = [CatalogRecord.from_dict(d) for d in data]
        if not records:
            raise RuntimeError(f"catalog at {path} is empty")
        return cls(records)

    # --- read access -----------------------------------------------------

    def all_records(self) -> list[CatalogRecord]:
        return self._records

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterable[CatalogRecord]:
        return iter(self._records)

    def by_name(self, name: str) -> CatalogRecord | None:
        """Exact (case-insensitive) name lookup. None if no match."""
        if not name:
            return None
        return self._by_name_lower.get(name.lower())

    def by_name_fuzzy(self, name: str, threshold: int = 90) -> CatalogRecord | None:
        """
        Fuzzy name lookup using rapidfuzz's WRatio against a case-folded
        corpus. Threshold is on 0-100.

        Why threshold 90:
            WRatio at 85 over-matches when the query contains a single
            very-common catalog word (e.g., "TotallyMadeUp Assessment XYZ"
            matched "Assessment and Development Center Exercises" at 85.5).
            90 cleanly separates legitimate drift from garbage:

                "Java 8"   → "Java 8 (New)"          90.0  ✓
                "verify g+" → "Verify - G+"          95.0  ✓
                "opq32r"   → "...OPQ32r"             90.0  ✓
                "TotallyMadeUp Assessment XYZ" → noise  85.5  ✗ (rejected)
                "Another Fake Test" → noise          85.5  ✗ (rejected)
                "GSA"      → noise                   72.0  ✗ (rejected)

        Why case-folded corpus:
            Without lowercasing, "verify g+" → "Verify - G+" scored only
            70.4 because WRatio treats case differences as edit-distance.
            Lowering both sides pushes that to 95.0 while leaving garbage
            unchanged.

        We would rather drop a recommendation than ship a wrong URL — the
        spec is explicit that every URL must come from the catalog, and
        that means we treat ambiguous fuzzy matches as misses. Upstream
        prompts should produce the full catalog name; fuzzy is the
        spelling-drift safety net only.
        """
        if not name:
            return None
        result = process.extractOne(
            name.lower(),
            self._all_names_lower,
            scorer=fuzz.WRatio,
            score_cutoff=threshold,
        )
        if result is None:
            return None
        _matched_lower, _score, idx = result
        # Map back to the original record via the matched corpus index
        original_name = self._all_names[idx]
        return self._by_name_lower[original_name.lower()]

    def resolve_name(self, name: str, fuzzy_threshold: int = 90) -> CatalogRecord | None:
        """
        The standard resolution path used by URL grounding:
        try exact first, fall back to fuzzy. Returns None if neither hits.
        """
        return self.by_name(name) or self.by_name_fuzzy(name, fuzzy_threshold)
