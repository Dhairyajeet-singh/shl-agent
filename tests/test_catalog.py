"""
Tests for app.catalog.

Covers:
  - Normalized catalog integrity (377 rows, no broken URLs, test_type
    letters valid, descriptions non-empty)
  - Exact-name lookup, case-insensitive
  - Fuzzy lookup at the configured threshold, both the wins and the
    deliberate misses (we WANT short acronyms like "GSA" to fail rather
    than return a wrong record)
"""

from __future__ import annotations

import pytest

from app.catalog import Catalog, CatalogRecord


VALID_LETTERS = {"A", "B", "C", "D", "E", "K", "P", "S"}


class TestCatalogIntegrity:
    def test_size(self, catalog: Catalog):
        assert len(catalog) == 377

    def test_all_records_have_required_fields(self, catalog: Catalog):
        for r in catalog:
            assert r.entity_id, f"missing entity_id: {r.name}"
            assert r.name, f"missing name: {r.entity_id}"
            assert r.url, f"missing url: {r.name}"
            assert r.description, f"missing description: {r.name}"
            assert r.test_type in VALID_LETTERS, f"bad test_type {r.test_type!r}: {r.name}"

    def test_all_urls_are_shl(self, catalog: Catalog):
        # The URL grounding step relies on this — if a non-SHL URL slipped
        # into the catalog, the schema validator would reject our response.
        bad = [r for r in catalog if not r.url.startswith("https://www.shl.com/")]
        assert bad == [], f"non-SHL URLs in catalog: {[r.name for r in bad[:5]]}"

    def test_entity_ids_are_unique(self, catalog: Catalog):
        ids = [r.entity_id for r in catalog]
        assert len(ids) == len(set(ids))

    def test_records_are_sorted_alphabetically(self, catalog: Catalog):
        names = [r.name.lower() for r in catalog]
        assert names == sorted(names)


class TestCatalogLookup:
    """Exact name resolution."""

    def test_exact_known_name(self, catalog: Catalog):
        r = catalog.by_name("Java 8 (New)")
        assert r is not None
        assert r.test_type == "K"
        assert "java" in r.url.lower()

    def test_case_insensitive(self, catalog: Catalog):
        r = catalog.by_name("JAVA 8 (NEW)")
        assert r is not None and r.name == "Java 8 (New)"

    def test_unknown_name_returns_none(self, catalog: Catalog):
        assert catalog.by_name("Definitely Not A Real Assessment XYZ") is None

    def test_empty_name_returns_none(self, catalog: Catalog):
        assert catalog.by_name("") is None


class TestCatalogFuzzyLookup:
    """
    Fuzzy matching — drift-tolerance for LLM spelling errors, but strict
    enough that short acronyms and partial names don't false-match.
    """

    def test_paren_suffix_drop(self, catalog: Catalog):
        # "Java 8" → "Java 8 (New)"
        r = catalog.by_name_fuzzy("Java 8")
        assert r is not None and r.name == "Java 8 (New)"

    def test_dash_drop(self, catalog: Catalog):
        # "Verify G+" → "Verify - G+"
        r = catalog.by_name_fuzzy("Verify G+")
        assert r is not None and "Verify" in r.name and "G+" in r.name

    def test_short_acronym_rejected(self, catalog: Catalog):
        # "GSA" is too short and matches noise above any sensible threshold.
        # We WANT this to return None rather than fabricate a result.
        assert catalog.by_name_fuzzy("GSA") is None

    def test_nonsense_rejected(self, catalog: Catalog):
        assert catalog.by_name_fuzzy("NotARealAssessment") is None

    def test_empty_rejected(self, catalog: Catalog):
        assert catalog.by_name_fuzzy("") is None

    def test_resolve_name_prefers_exact(self, catalog: Catalog):
        # If exact match exists, fuzzy path must not engage. Smoke test
        # by checking that an exact name resolves to itself even when
        # other near-name records exist (e.g., OPQ family).
        r = catalog.resolve_name("Occupational Personality Questionnaire OPQ32r")
        assert r is not None and r.name == "Occupational Personality Questionnaire OPQ32r"

    def test_resolve_name_falls_back_to_fuzzy(self, catalog: Catalog):
        r = catalog.resolve_name("Java 8")  # missing the "(New)"
        assert r is not None and r.name == "Java 8 (New)"


class TestCatalogRecord:
    def test_immutable(self, catalog: Catalog):
        r = next(iter(catalog))
        with pytest.raises(Exception):
            # frozen dataclass: attribute assignment must fail
            r.name = "mutated"  # type: ignore[misc]
