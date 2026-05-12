"""
Tests for app.constraints.

The constraint extractor is the agent's memory. These tests verify two
classes of property:

    1. Behavioral — the prompt-shape produces the right state object for
       canonical conversations (refinement, no-preference, comparison
       triggers). Done via MockLLMClient + canned JSON payloads.

    2. Defensive — bad LLM output (wrong types, unknown enum values,
       missing keys) degrades to None/empty rather than raising. The
       agent must NEVER crash on a stray LLM hiccup.
"""

from __future__ import annotations

from app.constraints import (
    KNOWN_AXES,
    VALID_SENIORITIES,
    Constraints,
    extract,
)
from app.llm import MockLLMClient
from app.schema import Message


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _msgs(*pairs: tuple[str, str]) -> list[Message]:
    """Build messages from (role, content) tuples."""
    return [Message(role=r, content=c) for r, c in pairs]


# ===========================================================================
# Behavioral tests (extractor + canned LLM JSON)
# ===========================================================================

class TestBehavioralExtraction:
    def test_simple_role(self):
        llm = MockLLMClient()
        llm.set_json({"role": "Java developer"})
        c = extract(_msgs(("user", "Hiring a Java developer")), llm)
        assert c.role == "Java developer"
        assert c.seniority is None
        assert c.skill_focus == ()

    def test_role_plus_seniority(self):
        llm = MockLLMClient()
        llm.set_json({"role": "Java developer", "seniority": "mid"})
        c = extract(
            _msgs(
                ("user", "Hiring a Java dev"),
                ("assistant", "What level?"),
                ("user", "Mid-level, around 4 years"),
            ),
            llm,
        )
        assert c.role == "Java developer"
        assert c.seniority == "mid"
        assert c.is_committable()

    def test_refinement_latest_value_wins(self):
        # The simulated agent has updated state — we feed the merged
        # state via the mock's JSON. This test asserts that our state
        # object preserves the "latest wins" semantics end-to-end.
        llm = MockLLMClient()
        llm.set_json({"role": "Python developer", "seniority": "senior"})
        c = extract(
            _msgs(
                ("user", "Hiring a Java dev mid level"),
                ("assistant", "Got it."),
                ("user", "Actually senior Python dev instead"),
            ),
            llm,
        )
        assert c.role == "Python developer"
        assert c.seniority == "senior"

    def test_no_preference_signal(self):
        llm = MockLLMClient()
        llm.set_json({
            "role": "Java developer",
            "seniority": None,
            "user_no_preference_on": ["seniority"],
        })
        c = extract(_msgs(("user", "Java dev, no preference on level")), llm)
        assert c.seniority is None
        assert "seniority" in c.user_no_preference_on
        # And critically: has_seniority_signal is True so the router won't loop
        assert c.has_seniority_signal()

    def test_committable_with_jd_only(self):
        # Long JD substitutes for explicit seniority
        jd = "We are hiring " + ("a senior Java engineer with deep Spring expertise. " * 5)
        llm = MockLLMClient()
        llm.set_json({"role": "Java engineer", "job_description": jd})
        c = extract(_msgs(("user", jd)), llm)
        assert c.has_jd()
        assert c.is_committable()

    def test_named_products_drive_compare(self):
        llm = MockLLMClient()
        llm.set_json({"named_products": ["OPQ32r", "Verify G+"]})
        c = extract(_msgs(("user", "What's the difference between OPQ32r and Verify G+?")), llm)
        assert c.is_compare_query()

    def test_single_named_product_is_not_compare(self):
        llm = MockLLMClient()
        llm.set_json({"named_products": ["OPQ32r"]})
        c = extract(_msgs(("user", "Tell me about OPQ32r")), llm)
        assert not c.is_compare_query()

    def test_empty_history_returns_empty_constraints(self):
        llm = MockLLMClient()
        c = extract([], llm)
        assert c == Constraints()
        # No LLM call should happen on empty history
        assert llm.calls == []


# ===========================================================================
# Defensive tests — bad LLM output must degrade gracefully
# ===========================================================================

class TestDefensiveParsing:
    def test_missing_keys_default_to_none(self):
        llm = MockLLMClient()
        llm.set_json({})
        c = extract(_msgs(("user", "Hiring")), llm)
        assert c == Constraints()

    def test_null_string_treated_as_none(self):
        # The LLM sometimes emits the literal string "null" instead of JSON null
        llm = MockLLMClient()
        llm.set_json({"role": "null", "seniority": "n/a"})
        c = extract(_msgs(("user", "x")), llm)
        assert c.role is None
        assert c.seniority is None

    def test_unknown_seniority_dropped(self):
        llm = MockLLMClient()
        llm.set_json({"role": "Java dev", "seniority": "principal"})  # not in our enum
        c = extract(_msgs(("user", "x")), llm)
        assert c.role == "Java dev"
        assert c.seniority is None  # invalid value silently dropped

    def test_seniority_case_normalized(self):
        llm = MockLLMClient()
        llm.set_json({"seniority": "Senior"})
        c = extract(_msgs(("user", "x")), llm)
        assert c.seniority == "senior"

    def test_non_list_skill_focus_becomes_empty(self):
        llm = MockLLMClient()
        llm.set_json({"skill_focus": "coding"})  # wrong: string, not list
        c = extract(_msgs(("user", "x")), llm)
        assert c.skill_focus == ()

    def test_skill_focus_deduplicated(self):
        llm = MockLLMClient()
        llm.set_json({"skill_focus": ["coding", "Coding", "CODING", "personality"]})
        c = extract(_msgs(("user", "x")), llm)
        assert c.skill_focus == ("coding", "personality")

    def test_duration_string_parsed(self):
        llm = MockLLMClient()
        llm.set_json({"duration_max_min": "30"})
        c = extract(_msgs(("user", "x")), llm)
        assert c.duration_max_min == 30

    def test_duration_garbage_dropped(self):
        llm = MockLLMClient()
        llm.set_json({"duration_max_min": "thirty minutes"})
        c = extract(_msgs(("user", "x")), llm)
        assert c.duration_max_min is None

    def test_duration_out_of_range_dropped(self):
        llm = MockLLMClient()
        llm.set_json({"duration_max_min": 99999})
        c = extract(_msgs(("user", "x")), llm)
        assert c.duration_max_min is None

    def test_negative_duration_dropped(self):
        llm = MockLLMClient()
        llm.set_json({"duration_max_min": -5})
        c = extract(_msgs(("user", "x")), llm)
        assert c.duration_max_min is None

    def test_unknown_axis_in_no_preference_filtered(self):
        llm = MockLLMClient()
        llm.set_json({"user_no_preference_on": ["seniority", "color", "favorite_food"]})
        c = extract(_msgs(("user", "x")), llm)
        # Only known axes survive
        assert set(c.user_no_preference_on).issubset(KNOWN_AXES)
        assert "seniority" in c.user_no_preference_on

    def test_non_dict_payload_returns_empty(self):
        llm = MockLLMClient()
        llm.set_json(["array", "not", "object"])  # type: ignore[arg-type]
        c = extract(_msgs(("user", "x")), llm)
        assert c == Constraints()

    def test_llm_exception_degrades_gracefully(self):
        # Subclass the mock to throw — verifies the try/except in extract()
        class ThrowingLLM(MockLLMClient):
            def extract_json(self, system: str, user: str) -> dict:
                raise RuntimeError("oops")
        c = extract(_msgs(("user", "Java dev")), ThrowingLLM())
        assert c == Constraints()  # empty, not crashed


# ===========================================================================
# Predicate semantics
# ===========================================================================

class TestPredicates:
    def test_committable_requires_role(self):
        assert not Constraints(seniority="mid").is_committable()

    def test_committable_with_role_plus_seniority(self):
        assert Constraints(role="x", seniority="mid").is_committable()

    def test_committable_with_role_plus_no_preference(self):
        c = Constraints(role="x", user_no_preference_on=("seniority",))
        assert c.is_committable()

    def test_committable_with_role_plus_jd(self):
        long_jd = "x" * 150
        assert Constraints(role="x", job_description=long_jd).is_committable()

    def test_not_committable_with_short_jd(self):
        short_jd = "x" * 50
        assert not Constraints(role="x", job_description=short_jd).is_committable()

    def test_is_compare_query_needs_two_products(self):
        assert not Constraints(named_products=("A",)).is_compare_query()
        assert Constraints(named_products=("A", "B")).is_compare_query()

    def test_to_dict_includes_all_fields(self):
        c = Constraints(role="Java dev", seniority="mid", skill_focus=("coding",))
        d = c.to_dict()
        assert "role" in d
        assert "seniority" in d
        assert d["skill_focus"] == ["coding"]
        assert d["user_no_preference_on"] == []
