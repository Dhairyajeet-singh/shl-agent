"""
Pydantic models for the /chat endpoint.

These models implement the schema specified by SHL. The field names and
types are NON-NEGOTIABLE — the automated replay harness parses on these
exact names. Adding, renaming, or removing a field WILL break scoring.

Schema (from the assignment):

    Request:
        {
          "messages": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            ...
          ]
        }

    Response:
        {
          "reply": "...",
          "recommendations": [
            {"name": "...", "url": "https://...", "test_type": "K"},
            ...
          ],
          "end_of_conversation": false
        }

    Notes:
      - `recommendations` is an empty list when clarifying / refusing.
      - `recommendations` has 1-10 items when a shortlist is committed.
      - `end_of_conversation` is true only when the agent is done.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Request side
# ---------------------------------------------------------------------------

# Role is constrained: only user/assistant turns are part of the conversation
# history. System messages are an internal concern of the agent, not part of
# the API contract.
Role = Literal["user", "assistant"]


class Message(BaseModel):
    """A single turn of conversation history."""
    role: Role
    content: str

    @field_validator("content")
    @classmethod
    def content_not_too_long(cls, v: str) -> str:
        # Hard cap on per-message length. Defensive — a single 1MB message
        # from a misbehaving client would otherwise blow up the LLM call.
        # Realistic JD pastes are well under this.
        if len(v) > 20_000:
            raise ValueError("message content exceeds 20000 characters")
        return v


class ChatRequest(BaseModel):
    """Body of POST /chat."""
    messages: list[Message] = Field(min_length=1, max_length=50)

    @field_validator("messages")
    @classmethod
    def first_must_be_user(cls, v: list[Message]) -> list[Message]:
        # Defensive: a well-formed conversation always opens with a user turn.
        # If the evaluator sends anything else we'd rather fail-fast with 422
        # than feed garbage into the LLM.
        if v[0].role != "user":
            raise ValueError("first message must have role='user'")
        return v


# ---------------------------------------------------------------------------
# Response side
# ---------------------------------------------------------------------------

# Single-letter taxonomy from SHL's product catalog. Anything outside this
# set is a bug in our normalizer or grounding step.
TestType = Literal["A", "B", "C", "D", "E", "K", "P", "S"]


class Recommendation(BaseModel):
    """One item in the shortlist."""
    name: str
    url: str
    test_type: TestType

    @field_validator("url")
    @classmethod
    def url_is_shl(cls, v: str) -> str:
        # Final guard. The URL grounding step should already enforce this,
        # but a redundant check at the schema boundary makes the guarantee
        # explicit: nothing ships to the user unless it's an SHL URL.
        if not v.startswith("https://www.shl.com/"):
            raise ValueError(f"URL must be on shl.com, got: {v!r}")
        return v


class ChatResponse(BaseModel):
    """Body returned by POST /chat."""
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list, max_length=10)
    end_of_conversation: bool = False


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    catalog_size: int
    indices_ready: bool
