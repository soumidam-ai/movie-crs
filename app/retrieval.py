"""Pinecone retrieval layer for movie and conversation documents."""

from __future__ import annotations

import asyncio
from typing import Any

from sentence_transformers import SentenceTransformer

from app.config import settings
from app.pinecone_client import get_pinecone_index
from app.schemas import CandidateDocument, PreferenceProfile


def _stringify_value(value: Any) -> str:
    """Convert metadata values into readable text."""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if item is not None)
    if value is None:
        return ""
    return str(value)


def _metadata_to_text(metadata: dict[str, Any]) -> str:
    """Build readable grounding text from existing Pinecone metadata."""
    parts: list[str] = []

    title = _stringify_value(metadata.get("title"))
    if title:
        parts.append(f"Title: {title}")

    item_id = _stringify_value(metadata.get("item_id"))
    if item_id:
        parts.append(f"Item ID: {item_id}")

    conversation_id = _stringify_value(metadata.get("conversation_id"))
    if conversation_id:
        parts.append(f"Conversation ID: {conversation_id}")

    liked_titles = _stringify_value(metadata.get("liked_titles"))
    if liked_titles:
        parts.append(f"Liked titles: {liked_titles}")

    disliked_titles = _stringify_value(metadata.get("disliked_titles"))
    if disliked_titles:
        parts.append(f"Disliked titles: {disliked_titles}")

    recommended_titles = _stringify_value(metadata.get("recommended_titles"))
    if recommended_titles:
        parts.append(f"Recommended titles: {recommended_titles}")

    source = _stringify_value(metadata.get("source"))
    if source:
        parts.append(f"Source: {source}")

    if not parts:
        fallback_parts = []
        for key, value in metadata.items():
            rendered = _stringify_value(value)
            if rendered:
                fallback_parts.append(f"{key}: {rendered}")
        parts.extend(fallback_parts[:8])

    return "\n".join(parts)


def _extract_matches(response: Any) -> list[dict[str, Any]]:
    """Handle SDK query response shapes conservatively."""
    if isinstance(response, dict):
        matches = response.get("matches")
        if matches is not None:
            return matches
        result = response.get("result", response)
        matches = result.get("matches") or result.get("hits") or []
        return matches

    matches = getattr(response, "matches", None)
    if matches is not None:
        return list(matches)

    result = getattr(response, "result", None)
    if result is not None:
        matches = getattr(result, "matches", None) or getattr(result, "hits", None)
        if matches is not None:
            return list(matches)

    return []


def _match_to_candidate(match: Any) -> CandidateDocument:
    """Normalize a Pinecone match to the local schema."""
    if isinstance(match, dict):
        metadata = dict(match.get("metadata") or match.get("fields") or {})
        text = str(metadata.get("text") or metadata.get("chunk_text") or "").strip()
        if not text:
            text = _metadata_to_text(metadata)
        return CandidateDocument(
            id=str(match.get("id") or match.get("_id")),
            score=match.get("score") or match.get("_score"),
            text=text,
            metadata=metadata,
        )

    metadata = getattr(match, "metadata", None) or getattr(match, "fields", None) or {}
    text = str(metadata.get("text") or metadata.get("chunk_text") or "").strip()
    if not text:
        text = _metadata_to_text(metadata)
    return CandidateDocument(
        id=str(getattr(match, "id", None) or getattr(match, "_id", "")),
        score=getattr(match, "score", None) or getattr(match, "_score", None),
        text=text,
        metadata=dict(metadata),
    )


class PineconeRetriever:
    """Retrieves movie and conversation candidates with local embeddings."""

    def __init__(self) -> None:
        self.index, self.client = get_pinecone_index()
        self.embedding_model = SentenceTransformer(settings.embedding_model_name)

    def _query_namespace(
        self,
        namespace: str,
        query_vector: list[float],
        top_k: int,
    ) -> list[CandidateDocument]:
        response = self.index.query(
            namespace=namespace,
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
        )
        return [_match_to_candidate(match) for match in _extract_matches(response)]

    async def retrieve(
        self,
        profile: PreferenceProfile,
        question: str,
    ) -> tuple[list[CandidateDocument], list[CandidateDocument]]:
        """Retrieve from both namespaces concurrently."""
        query_text = "\n".join(
            [
                f"Question: {question}",
                f"Query summary: {profile.query_summary}",
                f"Likes: {', '.join(profile.likes)}",
                f"Dislikes: {', '.join(profile.dislikes)}",
                f"Constraints: {', '.join(profile.constraints)}",
                f"Mentioned titles: {', '.join(profile.mentioned_titles)}",
            ]
        )

        query_vector = await asyncio.to_thread(
            self.embedding_model.encode,
            query_text,
            normalize_embeddings=True,
        )
        vector_values = query_vector.tolist()

        movies_task = asyncio.to_thread(
            self._query_namespace,
            settings.movies_namespace,
            vector_values,
            settings.retrieval_top_k,
        )
        examples_task = asyncio.to_thread(
            self._query_namespace,
            settings.examples_namespace,
            vector_values,
            settings.example_top_k,
        )
        return await asyncio.gather(movies_task, examples_task)
