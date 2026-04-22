"""RAG and agentic orchestration services."""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.llm import LLMClient
from app.prompting import (
    build_agent_rank_messages,
    build_agent_writer_messages,
    build_preference_extraction_messages,
    build_rag_messages,
)
from app.retrieval import PineconeRetriever
from app.schemas import CandidateDocument, ChatRequest, PreferenceProfile


class CRSService:
    """Main service orchestrator for both modes."""

    def __init__(self) -> None:
        self.llm = LLMClient()
        self.retriever = PineconeRetriever()

    async def extract_profile(self, request: ChatRequest) -> PreferenceProfile:
        """Extract a structured preference profile."""
        payload = await self.llm.complete_json(
            build_preference_extraction_messages(
                question=request.question,
                history=request.history,
            )
        )
        return PreferenceProfile.model_validate(payload)

    async def stream_rag(self, request: ChatRequest) -> AsyncIterator[str]:
        """Stream a grounded RAG response."""
        profile = await self.extract_profile(request)
        movie_candidates, example_candidates = await self.retriever.retrieve(
            profile=profile,
            question=request.question,
        )
        messages = build_rag_messages(
            question=request.question,
            history=request.history,
            profile=profile,
            movie_candidates=movie_candidates,
            example_candidates=example_candidates,
        )
        collected_chunks: list[str] = []
        async for chunk in self.llm.stream_text(messages):
            collected_chunks.append(chunk)
            yield chunk
        print(f"Final RAG response: {''.join(collected_chunks)}", flush=True)

    async def stream_agentic(self, request: ChatRequest) -> AsyncIterator[str]:
        """Stream an agentic response with extraction, retrieval, critique, and writing."""
        profile = await self.extract_profile(request)
        movie_candidates, example_candidates = await self.retriever.retrieve(
            profile=profile,
            question=request.question,
        )

        rank_payload = await self.llm.complete_json(
            build_agent_rank_messages(
                question=request.question,
                profile=profile,
                movie_candidates=movie_candidates,
                example_candidates=example_candidates,
            )
        )
        keep_ids = {candidate_id for candidate_id in rank_payload.get("keep", [])}
        reject_ids = [candidate_id for candidate_id in rank_payload.get("reject", [])]
        rationale = str(rank_payload.get("rationale", ""))

        kept_candidates = [
            candidate
            for candidate in movie_candidates
            if candidate.id in keep_ids
        ]
        if not kept_candidates:
            kept_candidates = movie_candidates[:3]

        messages = build_agent_writer_messages(
            question=request.question,
            history=request.history,
            profile=profile,
            kept_candidates=kept_candidates,
            rejected_ids=reject_ids,
            rationale=rationale,
        )
        collected_chunks: list[str] = []
        async for chunk in self.llm.stream_text(messages):
            collected_chunks.append(chunk)
            yield chunk
        print(
            f"Final agentic response: {''.join(collected_chunks)}",
            flush=True,
        )
