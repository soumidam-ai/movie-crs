"""Helpers for constructing Pinecone clients."""

from __future__ import annotations

from pinecone import Pinecone

from app.config import settings


def get_pinecone_client() -> Pinecone:
    """Build the Pinecone control plane client."""
    if not settings.pinecone_api_key:
        raise ValueError("PINECONE_API_KEY is not configured.")
    return Pinecone(api_key=settings.pinecone_api_key)


def get_pinecone_index():
    """Resolve the Pinecone data-plane index handle."""
    client = get_pinecone_client()
    description = client.describe_index(settings.pinecone_index_name)
    host = getattr(description, "host", None)
    if host is None and isinstance(description, dict):
        host = description.get("host")
    if not host:
        raise ValueError(
            f"Unable to resolve Pinecone host for index '{settings.pinecone_index_name}'."
        )
    return client.Index(host=host), client

