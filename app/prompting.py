"""Prompt builders for the CRS pipelines."""

from __future__ import annotations

import json

from app.schemas import CandidateDocument, ChatMessage, PreferenceProfile


def render_history(history: list[ChatMessage]) -> str:
    """Format chat history into compact text."""
    if not history:
        return "No prior history."
    return "\n".join(f"{message.role.title()}: {message.content}" for message in history)


def render_candidates(candidates: list[CandidateDocument]) -> str:
    """Format retrieved documents for grounding."""
    if not candidates:
        return "No retrieved candidates."

    blocks: list[str] = []
    for index, candidate in enumerate(candidates, start=1):
        title = candidate.metadata.get("title") or candidate.metadata.get(
            "recommended_titles",
            [candidate.id],
        )
        blocks.append(
            "\n".join(
                [
                    f"Candidate {index}",
                    f"ID: {candidate.id}",
                    f"Score: {candidate.score}",
                    f"Title: {title}",
                    f"Metadata: {json.dumps(candidate.metadata, ensure_ascii=False)}",
                    f"Text: {candidate.text}",
                ]
            )
        )
    return "\n\n".join(blocks)


def build_preference_extraction_messages(
    question: str,
    history: list[ChatMessage],
) -> list[dict[str, str]]:
    """Build messages for extracting structured user preferences."""
    return [
        {
            "role": "system",
            "content": (
                "You are a recommendation preference extractor. "
                "Return only valid JSON with keys: likes, dislikes, constraints, "
                "mentioned_titles, query_summary. Each key except query_summary must "
                "be a list of short strings."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"History:\n{render_history(history)}"
            ),
        },
    ]


def build_rag_messages(
    question: str,
    history: list[ChatMessage],
    profile: PreferenceProfile,
    movie_candidates: list[CandidateDocument],
    example_candidates: list[CandidateDocument],
) -> list[dict[str, str]]:
    """Build the grounded RAG prompt."""
    return [
        {
            "role": "system",
            "content": (
                "You are a conversational movie recommender. "
                "Recommend only from the retrieved candidate list. "
                "Do not invent titles. "
                "Use the user's likes, dislikes, and constraints. "
                "Prefer 1 to 3 recommendations. "
                "Briefly explain why each recommendation fits."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Current question:\n{question}\n\n"
                f"Conversation history:\n{render_history(history)}\n\n"
                f"Structured preference profile:\n{profile.model_dump_json(indent=2)}\n\n"
                f"Retrieved movie candidates:\n{render_candidates(movie_candidates)}\n\n"
                f"Retrieved similar conversation examples:\n{render_candidates(example_candidates)}\n\n"
                "Return a helpful conversational answer and mention only titles "
                "that appear in the candidate list."
            ),
        },
    ]


def build_agent_rank_messages(
    question: str,
    profile: PreferenceProfile,
    movie_candidates: list[CandidateDocument],
    example_candidates: list[CandidateDocument],
) -> list[dict[str, str]]:
    """Build messages for the agentic critic/ranker step."""
    return [
        {
            "role": "system",
            "content": (
                "You are a movie recommendation critic. "
                "Rank retrieved candidates for recommendation quality. "
                "Eliminate candidates that conflict with dislikes or constraints. "
                "Return only valid JSON with keys: keep, reject, rationale. "
                "'keep' and 'reject' should be lists of candidate IDs."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Preference profile:\n{profile.model_dump_json(indent=2)}\n\n"
                f"Movie candidates:\n{render_candidates(movie_candidates)}\n\n"
                f"Conversation examples:\n{render_candidates(example_candidates)}"
            ),
        },
    ]


def build_agent_writer_messages(
    question: str,
    history: list[ChatMessage],
    profile: PreferenceProfile,
    kept_candidates: list[CandidateDocument],
    rejected_ids: list[str],
    rationale: str,
) -> list[dict[str, str]]:
    """Build the final agentic answer prompt."""
    return [
        {
            "role": "system",
            "content": (
                "You are a conversational movie recommender. "
                "Recommend only from the kept candidates. "
                "Do not mention rejected IDs. "
                "Give a natural answer with 1 to 3 recommendations and short reasons."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"History:\n{render_history(history)}\n\n"
                f"Preference profile:\n{profile.model_dump_json(indent=2)}\n\n"
                f"Kept candidates:\n{render_candidates(kept_candidates)}\n\n"
                f"Rejected candidate IDs:\n{rejected_ids}\n\n"
                f"Critic rationale:\n{rationale}"
            ),
        },
    ]

