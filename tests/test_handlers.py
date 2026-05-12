"""
Tests for app.handlers.

Each handler is tested in isolation with:
    - A MockLLMClient programmed to emit specific outputs
    - The real retrieval index (so retrieval-quality bugs surface here too)

We assert on the HandlerResult, not the final API response — those are
the pipeline's responsibility.

The key behaviors we verify:
    - LLM-returned names that aren't in the catalog still appear in
      selected_names (grounding drops them later — that's by design).
    - JSON parse failures degrade to a graceful fallback, not a crash.
    - Compare with unresolved products produces an honest error reply,
      not a hallucinated comparison.
    - Recommend with zero retrieval results produces a "relax constraints"
      reply, not a hallucinated shortlist.
"""

from __future__ import annotations

from app.catalog import Catalog
from app.constraints import Constraints
from app.handlers import (
    HandlerResult,
    dispatch,
    handle_clarify,
    handle_compare,
    handle_recommend,
    handle_refine,
    handle_refuse,
)
from app.llm import MockLLMClient
from app.retrieval import HybridIndex
from app.router import Intent
from app.schema import Message


def _msgs(*pairs: tuple[str, str]) -> list[Message]:
    return [Message(role=r, content=c) for r, c in pairs]


# ===========================================================================
# Clarify
# ===========================================================================

class TestClarifyHandler:
    def test_uses_llm_reply(self):
        llm = MockLLMClient()
        llm.set_chat_reply("What seniority level are you hiring for?")
        msgs = _msgs(("user", "I'm hiring a Java dev"))
        result = handle_clarify(msgs, Constraints(role="Java developer"), llm)
        assert "seniority" in result.reply.lower()
        assert result.selected_names == ()
        assert result.end_of_conversation_hint is False

    def test_fallback_when_llm_empty(self):
        llm = MockLLMClient()
        llm.set_chat_reply("")  # empty reply
        result = handle_clarify(_msgs(("user", "Hiring")), Constraints(), llm)
        # Falls back to deterministic question
        assert result.reply.endswith("?")
        assert len(result.reply) > 0

    def test_fallback_when_llm_raises(self):
        class ThrowingLLM(MockLLMClient):
            def chat(self, system, user, temperature=None):
                from app.llm import LLMError
                raise LLMError("boom")
        result = handle_clarify(_msgs(("user", "Hiring")), Constraints(), ThrowingLLM())
        assert result.reply.endswith("?")

    def test_never_emits_names(self):
        llm = MockLLMClient()
        llm.set_chat_reply("What level?")
        result = handle_clarify(_msgs(("user", "x")), Constraints(role="dev"), llm)
        assert result.selected_names == ()


# ===========================================================================
# Recommend
# ===========================================================================

class TestRecommendHandler:
    def test_returns_names_from_llm(self, index: HybridIndex):
        llm = MockLLMClient()
        llm.set_json({
            "reply": "Here are three Java assessments.",
            "names": ["Java 8 (New)", "Core Java (Advanced Level) (New)", "Java Frameworks (New)"],
        })
        c = Constraints(role="Java developer", seniority="mid")
        result = handle_recommend(_msgs(("user", "Hiring a Java dev mid level")), c, index, llm)
        assert "Java 8 (New)" in result.selected_names
        assert len(result.selected_names) == 3
        assert result.end_of_conversation_hint is True

    def test_caps_at_10_names(self, index: HybridIndex):
        llm = MockLLMClient()
        llm.set_json({
            "reply": "lots of options",
            "names": [f"Test {i}" for i in range(20)],
        })
        c = Constraints(role="Java developer", seniority="mid")
        result = handle_recommend(_msgs(("user", "x")), c, index, llm)
        assert len(result.selected_names) <= 10

    def test_fallback_when_llm_returns_empty_names(self, index: HybridIndex):
        # If the LLM returns no names, we fall back to top retrieval
        # rather than ship an empty shortlist.
        llm = MockLLMClient()
        llm.set_json({"reply": "ok", "names": []})
        c = Constraints(role="Java developer", seniority="mid")
        result = handle_recommend(_msgs(("user", "Hiring a Java dev")), c, index, llm)
        assert len(result.selected_names) >= 1
        # Fallback uses top retrieval — should be Java-flavored
        assert any("Java" in n for n in result.selected_names)

    def test_zero_retrieval_results_yields_relax_reply(self, index: HybridIndex):
        # The zero-results path is rare in practice because search_with_topup
        # always tops up from unfiltered when filters starve. To genuinely
        # hit zero we need a query that returns nothing under EITHER filter
        # set — i.e., true gibberish that misses both BM25 and the dense
        # noise floor.
        llm = MockLLMClient()
        c = Constraints(role="xyzzy qwerty fooblah")
        result = handle_recommend(_msgs(("user", "xyzzy qwerty fooblah")), c, index, llm)
        # No shortlist; ask the user to relax constraints
        assert result.selected_names == ()
        assert result.end_of_conversation_hint is False
        assert "relax" in result.reply.lower() or "couldn't find" in result.reply.lower()

    def test_refine_uses_same_handler(self, index: HybridIndex):
        # Refine is just recommend with different framing — verify it works
        llm = MockLLMClient()
        llm.set_json({"reply": "Updated.", "names": ["Java 8 (New)", "AI Skills"]})
        c = Constraints(role="Java developer", seniority="mid", skill_focus=("personality",))
        result = handle_refine(
            _msgs(
                ("user", "Hiring a Java dev"),
                ("assistant", "Here are some options."),
                ("user", "Add personality tests"),
            ),
            c, index, llm,
        )
        assert len(result.selected_names) == 2
        assert result.end_of_conversation_hint is True

    def test_handles_invalid_llm_json(self, index: HybridIndex):
        # Mock returns a non-dict — handler must degrade, not crash
        class BrokenLLM(MockLLMClient):
            def extract_json(self, system, user):
                from app.llm import LLMError
                raise LLMError("malformed")
        c = Constraints(role="Java developer", seniority="mid")
        result = handle_recommend(_msgs(("user", "Hiring")), c, index, BrokenLLM())
        # Falls back to top retrieval
        assert len(result.selected_names) >= 1


# ===========================================================================
# Compare
# ===========================================================================

class TestCompareHandler:
    def test_compare_two_resolvable_products(self, catalog: Catalog):
        llm = MockLLMClient()
        llm.set_chat_reply(
            "Java 8 (New) is a knowledge & skills test focused on Java 8 syntax, "
            "while Python (New) covers Python syntax. Both are ~30 minutes."
        )
        c = Constraints(named_products=("Java 8 (New)", "Python (New)"))
        result = handle_compare(
            _msgs(("user", "Compare Java 8 (New) and Python (New)")),
            c, catalog.resolve_name, llm,
        )
        assert "Java" in result.reply
        assert "Python" in result.reply
        assert result.selected_names == ()
        # Compare does NOT mark end-of-conversation — user may follow up
        assert result.end_of_conversation_hint is False

    def test_compare_with_unresolved_product(self, catalog: Catalog):
        llm = MockLLMClient()
        c = Constraints(named_products=("Java 8 (New)", "TotallyMadeUpThingXYZ"))
        result = handle_compare(
            _msgs(("user", "Compare Java 8 (New) and TotallyMadeUpThingXYZ")),
            c, catalog.resolve_name, llm,
        )
        # We can't honestly compare against something not in the catalog
        assert "couldn't find" in result.reply.lower() or "could you check" in result.reply.lower()
        assert "TotallyMadeUpThingXYZ" in result.reply  # tells the user which name failed
        # And no LLM call was made — we don't ask the model to compare against fiction
        assert not any(call.kind == "chat" for call in llm.calls)

    def test_compare_with_fewer_than_two_products(self, catalog: Catalog):
        llm = MockLLMClient()
        c = Constraints(named_products=("Java 8 (New)",))
        result = handle_compare(_msgs(("user", "compare it")), c, catalog.resolve_name, llm)
        # Falls back to a clarify-style reply asking which two
        assert "?" in result.reply
        assert result.selected_names == ()


# ===========================================================================
# Refuse
# ===========================================================================

class TestRefuseHandler:
    def test_returns_canned_reply(self):
        llm = MockLLMClient()
        result = handle_refuse(_msgs(("user", "anything")), Constraints(), llm)
        assert "SHL assessments" in result.reply
        assert result.selected_names == ()
        assert result.end_of_conversation_hint is False
        # No LLM call needed
        assert llm.calls == []


# ===========================================================================
# Dispatch
# ===========================================================================

class TestDispatch:
    def test_routes_to_clarify(self, index: HybridIndex, catalog: Catalog):
        llm = MockLLMClient()
        llm.set_chat_reply("What role?")
        result = dispatch(
            intent=Intent.CLARIFY,
            messages=_msgs(("user", "I need help")),
            constraints=Constraints(),
            index=index,
            catalog_lookup=catalog.resolve_name,
            llm=llm,
        )
        assert isinstance(result, HandlerResult)
        assert result.selected_names == ()

    def test_routes_to_recommend(self, index: HybridIndex, catalog: Catalog):
        llm = MockLLMClient()
        llm.set_json({"reply": "Try these.", "names": ["Java 8 (New)"]})
        c = Constraints(role="Java developer", seniority="mid")
        result = dispatch(
            intent=Intent.RECOMMEND,
            messages=_msgs(("user", "Java dev mid")),
            constraints=c,
            index=index,
            catalog_lookup=catalog.resolve_name,
            llm=llm,
        )
        assert len(result.selected_names) >= 1

    def test_routes_to_compare(self, index: HybridIndex, catalog: Catalog):
        llm = MockLLMClient()
        llm.set_chat_reply("Comparison text here.")
        c = Constraints(named_products=("Java 8 (New)", "Python (New)"))
        result = dispatch(
            intent=Intent.COMPARE,
            messages=_msgs(("user", "compare them")),
            constraints=c,
            index=index,
            catalog_lookup=catalog.resolve_name,
            llm=llm,
        )
        assert "Comparison" in result.reply

    def test_routes_to_refuse(self, index: HybridIndex, catalog: Catalog):
        llm = MockLLMClient()
        result = dispatch(
            intent=Intent.REFUSE,
            messages=_msgs(("user", "x")),
            constraints=Constraints(),
            index=index,
            catalog_lookup=catalog.resolve_name,
            llm=llm,
        )
        assert "SHL" in result.reply
        assert result.selected_names == ()
