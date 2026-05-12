"""
Tests for app.grounding.

The grounding module is small but load-bearing — it's the layer that
makes URL hallucination impossible. Every failure mode here either
breaks the no-hallucinated-URLs guarantee (bad) or drops legitimate
matches (also bad).
"""

from __future__ import annotations

from app.catalog import Catalog
from app.grounding import MAX_RECOMMENDATIONS, ground_names


class TestGrounding:
    def test_exact_match_resolves(self, catalog: Catalog):
        out = ground_names(["Java 8 (New)"], catalog)
        assert len(out) == 1
        assert out[0].name == "Java 8 (New)"
        assert out[0].url.startswith("https://www.shl.com/")

    def test_fuzzy_match_resolves(self, catalog: Catalog):
        out = ground_names(["Java 8"], catalog)  # missing "(New)" suffix
        assert len(out) == 1
        assert out[0].name == "Java 8 (New)"

    def test_unresolvable_dropped(self, catalog: Catalog):
        out = ground_names(["TotallyMadeUp Assessment XYZ"], catalog)
        assert out == []

    def test_mixed_resolved_and_unresolved(self, catalog: Catalog):
        out = ground_names(
            ["Java 8 (New)", "TotallyMadeUp Assessment", "Python (New)"],
            catalog,
        )
        # First and third resolve; second is dropped silently
        assert len(out) == 2
        assert out[0].name == "Java 8 (New)"
        assert out[1].name == "Python (New)"

    def test_order_preserved(self, catalog: Catalog):
        out = ground_names(["Python (New)", "Java 8 (New)"], catalog)
        assert [r.name for r in out] == ["Python (New)", "Java 8 (New)"]

    def test_duplicates_deduplicated(self, catalog: Catalog):
        # Same record under two different name spellings — only one survives
        out = ground_names(["Java 8 (New)", "Java 8"], catalog)
        assert len(out) == 1

    def test_empty_input(self, catalog: Catalog):
        assert ground_names([], catalog) == []

    def test_whitespace_only_name_dropped(self, catalog: Catalog):
        out = ground_names(["", "   ", "Java 8 (New)"], catalog)
        assert len(out) == 1
        assert out[0].name == "Java 8 (New)"

    def test_cap_at_max_recommendations(self, catalog: Catalog):
        # Build a list of 15 valid names — output should cap at MAX_RECOMMENDATIONS
        names = [
            "Java 8 (New)", "Python (New)", ".NET MVC (New)",
            "Verify - G+", "Adobe Photoshop CC", "AngularJS (New)",
            "AI Skills", "Apache Hadoop (New)", "Apache Kafka (New)",
            "Apache Spark (New)", "ASP.NET 4.5", "Manual Testing (New)",
            "Android Development (New)", "Agile Testing (New)",
            "Aerospace Engineering (New)",
        ]
        # Verify our test data is real
        for n in names:
            assert catalog.by_name(n) is not None, f"test data invalid: {n}"

        out = ground_names(names, catalog)
        assert len(out) == MAX_RECOMMENDATIONS

    def test_all_returned_urls_are_shl(self, catalog: Catalog):
        # The downstream Pydantic validator would reject non-SHL URLs,
        # but we double-check here: nothing escapes that isn't shl.com.
        out = ground_names(["Java 8 (New)", "Python (New)"], catalog)
        for r in out:
            assert r.url.startswith("https://www.shl.com/"), r.url

    def test_returns_catalogrecord_with_test_type(self, catalog: Catalog):
        out = ground_names(["Java 8 (New)"], catalog)
        # The pipeline relies on test_type being a single letter from
        # the valid set — schema would reject otherwise.
        assert out[0].test_type in {"A", "B", "C", "D", "E", "K", "P", "S"}

    def test_non_existent_only_returns_empty(self, catalog: Catalog):
        # The "what if the LLM hallucinates everything" scenario.
        out = ground_names(["Fake1", "Fake2", "Fake3"], catalog)
        assert out == []
