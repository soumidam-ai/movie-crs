"""Create a Pinecone index and upsert CRS documents using LOCAL embeddings with progress tracking."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

# =============================
# DEFAULTS
# =============================
DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_DIMENSION = 384
DEFAULT_METRIC = "cosine"
DEFAULT_CLOUD = "aws"
DEFAULT_REGION = "us-east-1"
DEFAULT_BATCH_SIZE = 64
EMBED_BATCH_SIZE = 32  # 🔥 for faster embedding


# =============================
# UTILS
# =============================
def chunked(items: list[Any], batch_size: int) -> Iterator[list[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start: start + batch_size]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


# =============================
# INDEX SETUP
# =============================
def ensure_index(client: Pinecone, index_name: str):
    if index_name not in client.list_indexes().names():
        print(f"Creating index: {index_name}")
        client.create_index(
            name=index_name,
            dimension=DEFAULT_DIMENSION,
            metric=DEFAULT_METRIC,
            spec=ServerlessSpec(
                cloud=DEFAULT_CLOUD,
                region=DEFAULT_REGION
            )
        )
    else:
        print(f"Index already exists: {index_name}")


def get_index(client: Pinecone, index_name: str):
    return client.Index(index_name)


# =============================
# VECTOR BUILDING (BATCHED EMBEDDINGS)
# =============================
def build_vectors(
    records: list[dict[str, Any]],
    model: SentenceTransformer
) -> list[dict[str, Any]]:

    vectors = []
    texts = [r["text"] for r in records]

    print(f"Generating embeddings for {len(records)} records...")

    for i, text_batch in enumerate(chunked(texts, EMBED_BATCH_SIZE), start=1):
        embeddings = model.encode(text_batch, batch_size=EMBED_BATCH_SIZE)

        for j, emb in enumerate(embeddings):
            record = records[(i - 1) * EMBED_BATCH_SIZE + j]
            metadata = dict(record.get("metadata", {}))
            metadata["text"] = record.get("text", "")

            vectors.append({
                "id": str(record["id"]),
                "values": emb.tolist(),
                "metadata": metadata
            })

        processed = min(i * EMBED_BATCH_SIZE, len(records))
        print(f"Embedding progress: {processed}/{len(records)}")

    print("✅ Embedding generation complete\n")
    return vectors


# =============================
# UPSERT WITH PROGRESS
# =============================
def upsert_namespace(
    index,
    namespace: str,
    records: list[dict[str, Any]],
    model: SentenceTransformer,
    batch_size: int
) -> int:

    total = 0

    vectors = build_vectors(records, model)
    total_records = len(vectors)

    print(f"[{namespace}] Total records to upsert: {total_records}\n")

    for i, batch in enumerate(chunked(vectors, batch_size), start=1):
        index.upsert(
            vectors=batch,
            namespace=namespace
        )

        total += len(batch)

        print(
            f"[{namespace}] Batch {i} | "
            f"Upserted {len(batch)} | "
            f"Progress: {total}/{total_records}"
        )

    print(f"[{namespace}] ✅ Completed upsert: {total} records\n")

    return total


# =============================
# MAIN INGEST
# =============================
def ingest_artifacts(
    api_key: str,
    index_name: str,
    artifacts_dir: Path,
    batch_size: int,
) -> dict[str, Any]:

    client = Pinecone(api_key=api_key)

    ensure_index(client, index_name)
    index = get_index(client, index_name)

    print("\nLoading embedding model...")
    model = SentenceTransformer(DEFAULT_MODEL)

    movie_records = load_jsonl(artifacts_dir / "movie_documents.jsonl")
    conversation_records = load_jsonl(artifacts_dir / "conversation_examples.jsonl")

    print("\n========== MOVIE UPSERT ==========")
    movies_upserted = upsert_namespace(
        index=index,
        namespace="movies",
        records=movie_records,
        model=model,
        batch_size=batch_size,
    )

    print("\n====== CONVERSATION UPSERT ======")
    conversations_upserted = upsert_namespace(
        index=index,
        namespace="conversation_examples",
        records=conversation_records,
        model=model,
        batch_size=batch_size,
    )

    print("\n🎯 FINAL SUMMARY")
    print(f"Movies upserted: {movies_upserted}")
    print(f"Conversations upserted: {conversations_upserted}")

    return {
        "index_name": index_name,
        "dimension": DEFAULT_DIMENSION,
        "model": DEFAULT_MODEL,
        "movies_upserted": movies_upserted,
        "conversation_examples_upserted": conversations_upserted,
        "namespaces": ["movies", "conversation_examples"],
    }


# =============================
# CLI
# =============================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts") / "preprocessed",
    )

    parser.add_argument(
        "--index-name",
        default=os.getenv("PINECONE_INDEX_NAME", "movie-crs"),
    )

    parser.add_argument(
        "--api-key",
        default=os.getenv("PINECONE_API_KEY"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    return parser.parse_args()


def main():
    load_dotenv()
    args = parse_args()

    if not args.api_key:
        raise ValueError("PINECONE_API_KEY not set")

    summary = ingest_artifacts(
        api_key=args.api_key,
        index_name=args.index_name,
        artifacts_dir=args.artifacts_dir,
        batch_size=args.batch_size,
    )

    print("\nFull JSON Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
