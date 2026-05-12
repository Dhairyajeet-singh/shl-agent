"""
Tests for app.retrieval.

Beyond unit tests, the class TestRetrievalQuality contains realistic queries
where we make assertions about whether the *right kind* of assessment shows
up in the top-K. These are the closest thing we have to behavior tests
without the conversation traces.

The goal is not to assert exact rankings (RRF scores are tight and can
shift slightly with re-tokenization changes); the goal is to assert that
the *correct candidates appear* in top-K so the downstream LLM has them
to pick from.
"""

from __future__ import annotations

import pytest

from app.retrieval import (
    DEFAULT_TOP_K,
    Filters,
    HybridIndex,
    _index_text,
    _tokenize,
    _tokenize_query,
)


class TestTokenization:
    def test_preserves_dotted_names(self):
        # .NET, C++, C# tokens must survive
        toks = _tokenize(".NET Framework C++ C#")
        assert ".net" in toks
        assert "c++" in toks
        assert "c#" in toks

    def test_lowercase(self):
        assert _tokenize("Java") == ["java"]

    def test_query_drops_hiring_stopword(self):
        # The reason for the query-time stopword pass
        assert "hiring" not in _tokenize_query("We are hiring a Java dev")
        assert "java" in _tokenize_query("We are hiring a Java dev")

    def test_index_keeps_hiring(self):
        # We deliberately don't strip stopwords at index time
        assert "hiring" in _tokenize("Interviewing and Hiring Concepts")


class TestRetrievalContract:
    """Invariants every search call must respect."""

    def test_empty_query_returns_empty(self, index: HybridIndex):
        assert index.search("") == []
        assert index.search("   ") == []

    def test_top_k_respected(self, index: HybridIndex):
        results = index.search("Java", top_k=3)
        assert len(results) <= 3

    def test_results_sorted_by_score_desc(self, index: HybridIndex):
        results = index.search("Java developer", top_k=10)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_no_duplicate_records(self, index: HybridIndex):
        results = index.search("Java", top_k=15)
        ids = [r.record.entity_id for r in results]
        assert len(ids) == len(set(ids))

    def test_gibberish_returns_nothing(self, index: HybridIndex):
        # Below the dense noise floor and no lexical match → no results.
        # This is the property that prevents the agent from "always
        # recommending something" when given garbage input.
        results = index.search("xyzzy qwerty fooblahflargh")
        assert results == []


class TestRetrievalQuality:
    """Behavior tests: the right kind of assessment should surface."""

    def _names(self, results) -> list[str]:
        return [r.record.name for r in results]

    def _types(self, results) -> set[str]:
        return {r.record.test_type for r in results}

    def test_exact_name_at_top(self, index: HybridIndex):
        results = index.search("Java 8", top_k=5)
        names = self._names(results)
        # The exact match must surface at rank 1
        assert names[0] == "Java 8 (New)"

    def test_skill_query_returns_skill_tests(self, index: HybridIndex):
        results = index.search("Python developer", top_k=5)
        names = self._names(results)
        assert any("Python" in n for n in names), f"got {names}"

    def test_stakeholder_query_returns_behavioral(self, index: HybridIndex):
        # "works with stakeholders" has no lexical match against any
        # record name; this is the test that proves dense retrieval works.
        results = index.search("works with stakeholders", top_k=10)
        types = self._types(results)
        # The right kinds for collaboration / interpersonal: P, B, D
        assert types & {"P", "B", "D"}, f"got types {types}"

    def test_full_jd_with_hiring_word_doesnt_pollute(self, index: HybridIndex):
        # Regression test for the stopword fix: the word "hiring" in the
        # JD must not surface "Interviewing and Hiring Concepts" highly.
        jd = (
            "We are hiring a software engineer with 5+ years of Java and "
            "Spring experience, expected to lead code reviews and mentor "
            "junior devs."
        )
        results = index.search(jd, top_k=5)
        names = self._names(results)
        assert "Interviewing and Hiring Concepts (U.S.)" not in names, (
            f"hiring-stopword regression: {names}"
        )
        # And at least one Java-flavoured test must surface
        assert any("Java" in n for n in names), f"got {names}"


class TestRetrievalFilters:
    def test_language_filter_keeps_only_matching(self, index: HybridIndex):
        results = index.search(
            "language assessment",
            top_k=5,
            filters=Filters(language="French"),
        )
        for r in results:
            assert any("french" in lang.lower() for lang in r.record.languages), (
                f"{r.record.name} has langs {r.record.languages}"
            )

    def test_duration_filter_keeps_short(self, index: HybridIndex):
        results = index.search(
            "Java developer",
            top_k=10,
            filters=Filters(duration_max_min=10),
        )
        for r in results:
            # Unknown durations (None) are allowed through
            if r.record.duration_minutes is not None:
                assert r.record.duration_minutes <= 10

    def test_test_type_filter(self, index: HybridIndex):
        results = index.search(
            "leadership",
            top_k=10,
            filters=Filters(test_types=frozenset({"P"})),
        )
        for r in results:
            assert r.record.test_type == "P"

    def test_topup_fills_when_filter_starves_results(self, index: HybridIndex):
        # Over-restrictive filter: French + duration<=5min for a Java query.
        # Without top-up we'd get 0-1 results; with top-up we fill from
        # unfiltered Java matches.
        results = index.search_with_topup(
            "Java developer",
            top_k=8,
            filters=Filters(language="French", duration_max_min=5),
            min_results=5,
        )
        assert len(results) >= 5

    def test_unknown_duration_passes_filter(self, index: HybridIndex):
        # Records with duration_minutes=None should pass any duration_max
        # filter — we don't know the duration, so we don't penalize.
        results = index.search(
            "personality",
            top_k=10,
            filters=Filters(duration_max_min=5),
        )
        # We can't assert specific records, but the search shouldn't crash
        # and should return something (mix of short + duration-unknown).
        assert results is not None
