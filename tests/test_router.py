"""
Tests for app.router.

Each routing rule gets its own test, plus negative cases (the rule
should NOT fire when conditions aren't met). The LLM-fallback branch is
also covered by stubbing the mock.

The hardest behavior to verify is the clarify cap (MAX_CLARIFY_TURNS).
The harness will deliberately send "no preference" answers; without the
cap, we'd loop. We test this explicitly.
"""

from __future__ import annotations

import pytest

from app.constraints import Constraints
from app.llm import MockLLMClient
from app.router import (
    MAX_CLARIFY_TURNS,
    Intent,
    _count_clarify_turns,
    _has_compare_language,
    _has_refine_language,
    _previous_assistant_delivered_shortlist,
    _user_demands_recommendation,
    route,
)
from app.schema import Message


def _msgs(*pairs: tuple[str, str]) -> list[Message]:
    return [Message(role=r, content=c) for r, c in pairs]


# ===========================================================================
# Deterministic helpers
# ===========================================================================

class TestCompareLanguageDetection:
    @pytest.mark.parametrize("text", [
        "What's the difference between OPQ and GSA?",
        "Compare OPQ32r and Verify G+",
        "OPQ vs GSA",
        "OPQ versus Verify",
        "Which is better, OPQ or GSA?",
        "How do they differ?",
    ])
    def test_fires(self, text: str):
        assert _has_compare_language(text)

    @pytest.mark.parametrize("text", [
        "Tell me about OPQ32r",
        "I want OPQ32r and Verify G+",  # no compare verb
        "Hiring a Java dev",
    ])
    def test_doesnt_fire(self, text: str):
        assert not _has_compare_language(text)


class TestRefineLanguageDetection:
    @pytest.mark.parametrize("text", [
        "Actually, I need it in French",
        "Add personality tests",
        "Instead let's use Python",
        "Wait, also include cognitive",
        "Remove the long ones",
        "Make it shorter",
    ])
    def test_fires(self, text: str):
        assert _has_refine_language(text)

    @pytest.mark.parametrize("text", [
        "Hiring a Java developer",
        "What's available?",
        "I need an assessment",
    ])
    def test_doesnt_fire(self, text: str):
        assert not _has_refine_language(text)


class TestDemandLanguage:
    @pytest.mark.parametrize("text", [
        "Just give me options",
        "What do you suggest?",
        "Give me recommendations",
        "Go ahead and recommend something",
        "Recommend some assessments",
    ])
    def test_fires(self, text: str):
        assert _user_demands_recommendation(text)


class TestPreviousShortlistDetection:
    def test_text_cues(self):
        msgs = _msgs(
            ("user", "Hiring a Java dev"),
            ("assistant", "Here are 3 assessments that fit:"),
            ("user", "Add personality"),
        )
        assert _previous_assistant_delivered_shortlist(msgs)

    def test_bulleted_cue(self):
        msgs = _msgs(
            ("user", "Hiring a Java dev"),
            ("assistant", "Options:\n1. Java 8\n2. Core Java\n3. Verify G+"),
            ("user", "Add personality"),
        )
        assert _previous_assistant_delivered_shortlist(msgs)

    def test_clarifying_question_is_not_a_shortlist(self):
        msgs = _msgs(
            ("user", "Hiring a Java dev"),
            ("assistant", "What seniority level are you hiring for?"),
            ("user", "mid"),
        )
        assert not _previous_assistant_delivered_shortlist(msgs)


class TestClarifyCounter:
    def test_counts_question_turns(self):
        msgs = _msgs(
            ("user", "Hiring"),
            ("assistant", "What role?"),
            ("user", "Java"),
            ("assistant", "Seniority?"),
            ("user", "no preference"),
        )
        assert _count_clarify_turns(msgs) == 2

    def test_doesnt_count_shortlist_turns(self):
        msgs = _msgs(
            ("user", "Hiring a Java dev"),
            ("assistant", "Here are 3 assessments. Want to refine?"),  # has ? but is shortlist
            ("user", "yes"),
        )
        assert _count_clarify_turns(msgs) == 0


# ===========================================================================
# Routing — each rule, in order of precedence
# ===========================================================================

class TestRouting:
    def test_compare_when_two_products_and_compare_verb(self):
        llm = MockLLMClient()
        c = Constraints(named_products=("OPQ32r", "Verify G+"))
        msgs = _msgs(("user", "What's the difference between OPQ32r and Verify G+?"))
        assert route(msgs, c, llm) == Intent.COMPARE

    def test_no_compare_when_only_one_product(self):
        # Even with compare language, one product alone isn't a comparison
        llm = MockLLMClient()
        llm.set_classification("clarify")
        c = Constraints(named_products=("OPQ32r",))
        msgs = _msgs(("user", "What's special about OPQ32r?"))
        result = route(msgs, c, llm)
        assert result != Intent.COMPARE

    def test_refine_when_post_shortlist_and_modifier(self):
        llm = MockLLMClient()
        c = Constraints(role="Java developer", seniority="mid")
        msgs = _msgs(
            ("user", "Hiring a Java dev mid level"),
            ("assistant", "Here are 3 assessments that fit."),
            ("user", "Actually, add personality tests"),
        )
        assert route(msgs, c, llm) == Intent.REFINE

    def test_no_refine_without_prior_shortlist(self):
        # "Actually" alone isn't enough — without a prior shortlist
        # to refine, the right intent is recommend (we have role+seniority).
        llm = MockLLMClient()
        c = Constraints(role="Java developer", seniority="mid")
        msgs = _msgs(("user", "Actually we want a Java dev, mid level"))
        result = route(msgs, c, llm)
        # Should commit (constraints are sufficient) — not refine
        assert result == Intent.RECOMMEND

    def test_recommend_when_committable(self):
        llm = MockLLMClient()
        c = Constraints(role="Java developer", seniority="mid")
        msgs = _msgs(("user", "Hiring a Java dev mid level"))
        assert route(msgs, c, llm) == Intent.RECOMMEND

    def test_recommend_when_no_preference_satisfied(self):
        llm = MockLLMClient()
        c = Constraints(role="Java developer", user_no_preference_on=("seniority",))
        msgs = _msgs(
            ("user", "Java dev"),
            ("assistant", "What seniority?"),
            ("user", "no preference"),
        )
        assert route(msgs, c, llm) == Intent.RECOMMEND

    def test_clarify_when_nothing_known(self):
        llm = MockLLMClient()
        c = Constraints()
        msgs = _msgs(("user", "I need an assessment"))
        assert route(msgs, c, llm) == Intent.CLARIFY

    def test_force_commit_after_max_clarify(self):
        # 2 clarify rounds done; even without seniority signal we commit
        # if we have a role.
        llm = MockLLMClient()
        c = Constraints(role="Java developer")  # no seniority, no JD, no no-pref
        msgs: list[Message] = []
        for i in range(MAX_CLARIFY_TURNS):
            msgs.append(Message(role="user", content=f"answer {i}"))
            msgs.append(Message(role="assistant", content=f"clarifying question {i}?"))
        msgs.append(Message(role="user", content="still vague"))
        assert route(msgs, c, llm) == Intent.RECOMMEND

    def test_no_force_commit_without_role(self):
        # The clarify cap kicks in only if we have a role. Otherwise
        # we'd have nothing to recommend and would loop on garbage.
        llm = MockLLMClient()
        c = Constraints()
        msgs: list[Message] = []
        for i in range(MAX_CLARIFY_TURNS):
            msgs.append(Message(role="user", content=f"answer {i}"))
            msgs.append(Message(role="assistant", content=f"q {i}?"))
        msgs.append(Message(role="user", content="x"))
        # No role → still clarify (or LLM fallback). Definitely not recommend.
        result = route(msgs, c, llm)
        assert result == Intent.CLARIFY

    def test_user_demands_recommendation_short_circuits(self):
        llm = MockLLMClient()
        # We have role but no seniority — normally we'd clarify or fall
        # back to LLM. If the user demands recommendations, commit.
        c = Constraints(role="Java developer")
        msgs = _msgs(("user", "Java dev, just give me options"))
        assert route(msgs, c, llm) == Intent.RECOMMEND

    def test_user_demands_without_role_does_not_commit(self):
        # Demand language without a role still requires clarification.
        # We can't recommend nothing.
        llm = MockLLMClient()
        c = Constraints()
        msgs = _msgs(("user", "Just give me options"))
        result = route(msgs, c, llm)
        assert result == Intent.CLARIFY  # falls through to clarify rule


# ===========================================================================
# LLM fallback
# ===========================================================================

class TestLlmFallback:
    def test_llm_fallback_returns_recommend(self):
        llm = MockLLMClient()
        llm.set_classification("recommend")
        # We have a role but no seniority signal yet. Constraints don't
        # commit (no JD, no no-pref), no other rule fires. LLM decides.
        c = Constraints(role="Java developer")
        msgs = _msgs(
            ("user", "Hiring a Java dev"),
            ("assistant", "I have something in mind. Should I share?"),
        )
        # Latest message is user-empty in our msg list — make it a real user
        msgs.append(Message(role="user", content="Sure"))
        result = route(msgs, c, llm)
        # The LLM said "recommend" → router returns RECOMMEND
        assert result == Intent.RECOMMEND
        # And the LLM was actually consulted
        assert any(call.kind == "classify" for call in llm.calls)

    def test_llm_fallback_returns_clarify_when_uncertain(self):
        llm = MockLLMClient()
        llm.set_classification("clarify")
        c = Constraints(role="Java developer")
        msgs = _msgs(
            ("user", "Hiring a Java dev"),
            ("assistant", "Got it. Anything specific to focus on?"),
            ("user", "I'm not sure yet"),
        )
        assert route(msgs, c, llm) == Intent.CLARIFY

    def test_llm_default_on_unknown_output(self):
        # If the LLM emits a token outside the allowed set, the mock's
        # default kicks in. The router default is "clarify".
        llm = MockLLMClient()
        # Don't queue anything — mock will return default "clarify"
        c = Constraints(role="Java developer")
        msgs = _msgs(
            ("user", "Hiring a Java dev"),
            ("assistant", "OK"),
            ("user", "hmm"),
        )
        assert route(msgs, c, llm) == Intent.CLARIFY


# ===========================================================================
# Cross-feature: rules beat LLM
# ===========================================================================

class TestPrecedence:
    def test_compare_beats_llm(self):
        # If compare rule fires, we never call the LLM. Verify that the
        # mock's classification queue (which would otherwise be consumed)
        # remains untouched.
        llm = MockLLMClient()
        llm.set_classification("clarify")  # would override if consulted
        c = Constraints(named_products=("OPQ", "GSA"))
        msgs = _msgs(("user", "Compare OPQ and GSA"))
        assert route(msgs, c, llm) == Intent.COMPARE
        # Classification was NOT consumed
        assert all(call.kind != "classify" for call in llm.calls)

    def test_committable_beats_llm(self):
        llm = MockLLMClient()
        llm.set_classification("clarify")  # would override
        c = Constraints(role="Java developer", seniority="mid")
        msgs = _msgs(("user", "Hiring a Java dev mid level"))
        assert route(msgs, c, llm) == Intent.RECOMMEND
        assert all(call.kind != "classify" for call in llm.calls)
