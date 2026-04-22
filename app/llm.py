"""LLM wrapper using the OpenAI async client."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from app.config import settings


class LLMClient:
    """Small wrapper around the OpenAI chat completions API."""

    def __init__(self) -> None:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    async def complete_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Get a JSON object response from the model."""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content)

    async def stream_text(
        self,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[str]:
        """Stream text chunks from the model."""
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.4,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                yield delta

