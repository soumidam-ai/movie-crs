"""FastAPI entrypoint for the Movie CRS service."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas import ChatRequest
from app.services import CRSService


app = FastAPI(title="Movie CRS API", version="0.1.0")


@lru_cache(maxsize=1)
def get_service() -> CRSService:
    """Lazily construct the CRS service once."""
    return CRSService()


async def sse_event_generator(content: AsyncIterator[str]) -> AsyncIterator[str]:
    """Wrap streamed text into SSE events."""
    try:
        async for chunk in content:
            yield f"data: {json.dumps({'type': 'token', 'content': chunk})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    except Exception as exc:  # pragma: no cover - defensive streaming guard
        yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"


@app.get("/health")
async def health() -> dict[str, str]:
    """Simple health endpoint."""
    return {"status": "ok"}


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Stream a recommendation response for RAG or agentic mode."""
    service = get_service()

    if request.mode == "rag":
        stream = service.stream_rag(request)
    elif request.mode == "agentic":
        stream = service.stream_agentic(request)
    else:  # pragma: no cover - protected by schema, kept for clarity
        raise HTTPException(status_code=400, detail="Unsupported mode.")

    return StreamingResponse(
        sse_event_generator(stream),
        media_type="text/event-stream",
    )
