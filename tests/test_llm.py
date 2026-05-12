"""
Tests for app.llm.

The OpenAI client itself we don't test against a live API in CI — that
would be flaky, expensive, and slow. Instead we test:

    1. MockLLMClient — the interface used by every downstream test.
       It needs to be programmable and to track calls accurately.

    2. The parsing/salvage logic on OpenAIClient that operates on
       string outputs, isolated from the network call. These are the
       bits most likely to break in production.
"""

from __future__ import annotations

import pytest

from app.llm import LLMError, MockLLMClient, _first_json_object


# ---------------------------------------------------------------------------
# Mock client — must behave deterministically
# ---------------------------------------------------------------------------

class TestMockLLMClient:
    def test_classify_returns_queued_value(self):
        m = MockLLMClient()
        m.set_classification("recommend")
        assert m.classify("sys", "usr", {"clarify", "recommend"}, default="clarify") == "recommend"

    def test_classify_returns_default_when_queue_empty(self):
        m = MockLLMClient()
        assert m.classify("sys", "usr", {"clarify", "recommend"}, default="clarify") == "clarify"

    def test_classify_queue_consumed_in_order(self):
        m = MockLLMClient()
        m.set_classification("recommend", "refine")
        assert m.classify("s", "u", {"recommend", "refine", "clarify"}, "clarify") == "recommend"
        assert m.classify("s", "u", {"recommend", "refine", "clarify"}, "clarify") == "refine"
        # Queue exhausted → default
        assert m.classify("s", "u", {"recommend", "refine", "clarify"}, "clarify") == "clarify"

    def test_extract_json_returns_queued(self):
        m = MockLLMClient()
        m.set_json({"role": "java dev", "seniority": "mid"})
        assert m.extract_json("sys", "usr") == {"role": "java dev", "seniority": "mid"}

    def test_extract_json_empty_default(self):
        m = MockLLMClient()
        assert m.extract_json("sys", "usr") == {}

    def test_chat_returns_queued(self):
        m = MockLLMClient()
        m.set_chat_reply("What seniority level?")
        assert m.chat("sys", "usr") == "What seniority level?"

    def test_chat_default(self):
        m = MockLLMClient()
        assert m.chat("sys", "usr") == "[mock chat reply]"

    def test_calls_are_recorded(self):
        m = MockLLMClient()
        m.set_classification("recommend")
        m.set_chat_reply("hi")
        m.classify("sys-c", "usr-c", {"recommend"}, "recommend")
        m.chat("sys-h", "usr-h")
        assert len(m.calls) == 2
        assert m.calls[0].kind == "classify"
        assert m.calls[0].response == "recommend"
        assert m.calls[1].kind == "chat"
        assert m.calls[1].response == "hi"

    def test_reset_clears_state(self):
        m = MockLLMClient()
        m.set_classification("recommend")
        m.classify("s", "u", {"recommend"}, "recommend")
        m.reset()
        assert m.calls == []
        # And queue is gone too
        assert m.classify("s", "u", {"clarify"}, "clarify") == "clarify"


# ---------------------------------------------------------------------------
# JSON salvage — embedded objects in prose
# ---------------------------------------------------------------------------

class TestFirstJsonObject:
    def test_plain_object(self):
        assert _first_json_object('{"a": 1}') == {"a": 1}

    def test_object_with_prose_before(self):
        assert _first_json_object('Here is your answer: {"a": 1}') == {"a": 1}

    def test_object_with_prose_after(self):
        assert _first_json_object('{"a": 1} -- hope that helps!') == {"a": 1}

    def test_nested_object(self):
        text = '{"outer": {"inner": [1, 2, 3]}}'
        assert _first_json_object(text) == {"outer": {"inner": [1, 2, 3]}}

    def test_brace_inside_string_is_ignored(self):
        # The "{" inside the string value must NOT confuse depth counting
        text = '{"note": "the symbol { means start"}'
        assert _first_json_object(text) == {"note": "the symbol { means start"}

    def test_no_object_returns_none(self):
        assert _first_json_object("plain text, no json here") is None

    def test_unbalanced_returns_none(self):
        assert _first_json_object('{"a": 1') is None  # missing close brace

    def test_invalid_inner_returns_none(self):
        # Starts and closes balanced, but contents aren't valid JSON
        assert _first_json_object('{not even keys}') is None

    def test_picks_first_complete_object(self):
        # If two objects exist in the text, we take the first complete one
        text = 'First: {"a": 1} second: {"b": 2}'
        assert _first_json_object(text) == {"a": 1}

    def test_escaped_quotes_in_string(self):
        text = r'{"q": "she said \"hi\""}'
        assert _first_json_object(text) == {"q": 'she said "hi"'}
