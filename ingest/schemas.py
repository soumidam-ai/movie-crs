"""Typed schemas used by the preprocessing pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Turn:
    """A single conversation turn."""

    role: str
    content: str


@dataclass(slots=True)
class ConversationRecord:
    """Raw conversation text linked by conversation_id."""

    conversation_id: int
    turns: list[Turn] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "turns": [asdict(turn) for turn in self.turns],
        }


@dataclass(slots=True)
class StructuredConversation:
    """Structured conversation metadata from final_data.jsonl."""

    conversation_key: str
    conversation_id: int
    user_likes: list[str] = field(default_factory=list)
    user_dislikes: list[str] = field(default_factory=list)
    rec_item: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class UserRecord:
    """Structured user record from final_data.jsonl."""

    user_id: str
    user_index: int | None
    history_interaction: list[str] = field(default_factory=list)
    user_might_like: list[str] = field(default_factory=list)
    conversations: list[StructuredConversation] = field(default_factory=list)


@dataclass(slots=True)
class MovieDocument:
    """Text record intended for embedding and storage in Pinecone."""

    id: str
    namespace: str
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ConversationExampleDocument:
    """Conversation-derived example for retrieval."""

    id: str
    namespace: str
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProcessingManifest:
    """High-level stats for generated artifacts."""

    dataset_dir: str
    output_dir: str
    users: int
    movies: int
    raw_conversations: int
    structured_conversations: int
    movie_documents: int
    conversation_documents: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

