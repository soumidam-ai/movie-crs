"""Pydantic schemas for the FastAPI app."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single message in the user-visible conversation history."""

    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    """Request body for conversational recommendation."""

    question: str = Field(min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    mode: Literal["rag", "agentic"] = "rag"


class CandidateDocument(BaseModel):
    """Retrieved candidate record."""

    id: str
    score: float | None = None
    text: str
    metadata: dict = Field(default_factory=dict)


class PreferenceProfile(BaseModel):
    """Structured preference extraction output."""

    likes: list[str] = Field(default_factory=list)
    dislikes: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    mentioned_titles: list[str] = Field(default_factory=list)
    query_summary: str = ""

