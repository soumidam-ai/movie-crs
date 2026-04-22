"""Application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(slots=True)
class Settings:
    """Environment-backed settings."""

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_index_name: str = os.getenv(
        "PINECONE_INDEX_NAME",
        "movie-crs",
    )
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "all-MiniLM-L6-v2",
    )
    pinecone_rerank_model: str = os.getenv(
        "PINECONE_RERANK_MODEL",
        "bge-reranker-v2-m3",
    )
    movies_namespace: str = os.getenv("PINECONE_MOVIES_NAMESPACE", "movies")
    examples_namespace: str = os.getenv(
        "PINECONE_EXAMPLES_NAMESPACE",
        "conversation_examples",
    )
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "8"))
    example_top_k: int = int(os.getenv("EXAMPLE_TOP_K", "4"))
    rerank_top_n: int = int(os.getenv("RERANK_TOP_N", "5"))


settings = Settings()
