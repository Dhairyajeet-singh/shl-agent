"""
Tests for app.schema.

These are the most important tests in the suite because the schema is the
contract with SHL's automated evaluator. Any drift here breaks scoring.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schema import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    Message,
    Recommendation,
)


# ---------------------------------------------------------------------------
# Request side
# ---------------------------------------------------------------------------

class TestChatRequest:
    def test_minimal_valid_request(self):
        req = ChatRequest(messages=[{"role": "user", "content": "hi"}])
        assert len(req.messages) == 1
        assert req.messages[0].role == "user"

    def test_multi_turn_history(self):
        req = ChatRequest(messages=[
            {"role": "user", "content": "I need a Java test"},
            {"role": "assistant", "content": "What level?"},
            {"role": "user", "content": "Senior"},
        ])
        assert len(req.messages) == 3

    def test_empty_messages_rejected(self):
        with pytest.raises(ValidationError):
            ChatRequest(messages=[])

    def test_first_message_must_be_user(self):
        with pytest.raises(ValidationError, match="role='user'"):
            ChatRequest(messages=[{"role": "assistant", "content": "hi"}])

    def test_invalid_role_rejected(self):
        with pytest.raises(ValidationError):
            ChatRequest(messages=[{"role": "system", "content": "you are..."}])

    def test_oversized_content_rejected(self):
        with pytest.raises(ValidationError, match="20000"):
            ChatRequest(messages=[{"role": "user", "content": "x" * 20_001}])

    def test_too_many_messages_rejected(self):
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x"} for i in range(51)]
        with pytest.raises(ValidationError):
            ChatRequest(messages=msgs)

    def test_missing_messages_field_rejected(self):
        with pytest.raises(ValidationError):
            ChatRequest()  # type: ignore[call-arg]

    def test_content_can_be_empty_string(self):
        # Empty strings should validate OK — emptiness is handled by the
        # downstream guard/pipeline, not the schema.
        req = ChatRequest(messages=[{"role": "user", "content": ""}])
        assert req.messages[0].content == ""


# ---------------------------------------------------------------------------
# Response side — the URL guard is the most important check here
# ---------------------------------------------------------------------------

class TestRecommendation:
    VALID_URL = "https://www.shl.com/products/product-catalog/view/java-8-new/"

    def test_valid_recommendation(self):
        r = Recommendation(name="Java 8 (New)", url=self.VALID_URL, test_type="K")
        assert r.test_type == "K"

    def test_non_shl_url_rejected(self):
        with pytest.raises(ValidationError, match="shl.com"):
            Recommendation(name="x", url="https://evil.com/x", test_type="K")

    def test_http_not_https_rejected(self):
        with pytest.raises(ValidationError):
            Recommendation(
                name="x",
                url="http://www.shl.com/x",
                test_type="K",
            )

    def test_shl_subdomain_rejected(self):
        # Only www.shl.com is allowed; an attacker-controlled subdomain
        # like xyz.shl.com.evil.com would otherwise sneak through prefix matching.
        with pytest.raises(ValidationError):
            Recommendation(
                name="x",
                url="https://shl.com.evil.com/x",
                test_type="K",
            )

    @pytest.mark.parametrize("letter", ["A", "B", "C", "D", "E", "K", "P", "S"])
    def test_valid_test_types(self, letter: str):
        Recommendation(name="x", url=self.VALID_URL, test_type=letter)

    def test_invalid_test_type_rejected(self):
        with pytest.raises(ValidationError):
            Recommendation(name="x", url=self.VALID_URL, test_type="Z")

    def test_lowercase_test_type_rejected(self):
        # Literal types are case-sensitive in Pydantic
        with pytest.raises(ValidationError):
            Recommendation(name="x", url=self.VALID_URL, test_type="k")


class TestChatResponse:
    VALID_URL = "https://www.shl.com/products/product-catalog/view/java-8-new/"

    def _rec(self, name: str = "Java 8 (New)") -> dict:
        return {"name": name, "url": self.VALID_URL, "test_type": "K"}

    def test_clarify_response(self):
        # The shape used when the agent is still gathering info
        resp = ChatResponse(
            reply="What level of seniority?",
            recommendations=[],
            end_of_conversation=False,
        )
        assert resp.recommendations == []

    def test_recommend_response(self):
        resp = ChatResponse(
            reply="Here are 3 options.",
            recommendations=[self._rec(f"x{i}") for i in range(3)],
            end_of_conversation=True,
        )
        assert len(resp.recommendations) == 3

    def test_max_10_recommendations(self):
        resp = ChatResponse(
            reply="ok",
            recommendations=[self._rec(f"x{i}") for i in range(10)],
            end_of_conversation=True,
        )
        assert len(resp.recommendations) == 10

    def test_11_recommendations_rejected(self):
        with pytest.raises(ValidationError):
            ChatResponse(
                reply="ok",
                recommendations=[self._rec(f"x{i}") for i in range(11)],
                end_of_conversation=True,
            )

    def test_serialization_matches_spec_keys(self):
        """The output JSON must use exactly the keys the evaluator expects."""
        resp = ChatResponse(
            reply="hi",
            recommendations=[Recommendation(name="x", url=self.VALID_URL, test_type="K")],
            end_of_conversation=True,
        )
        data = resp.model_dump()
        assert set(data.keys()) == {"reply", "recommendations", "end_of_conversation"}
        rec = data["recommendations"][0]
        assert set(rec.keys()) == {"name", "url", "test_type"}


class TestHealthResponse:
    def test_ok_status(self):
        r = HealthResponse(status="ok", catalog_size=377, indices_ready=True)
        assert r.status == "ok"

    def test_degraded_status(self):
        r = HealthResponse(status="degraded", catalog_size=0, indices_ready=False)
        assert r.status == "degraded"

    def test_invalid_status_rejected(self):
        with pytest.raises(ValidationError):
            HealthResponse(status="up", catalog_size=0, indices_ready=False)  # type: ignore[arg-type]
