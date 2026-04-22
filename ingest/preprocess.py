"""CLI to preprocess the Movie CRS data into Pinecone-ready JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ingest.builders import (
    build_conversation_example_documents,
    build_movie_documents,
)
from ingest.parser import (
    load_final_data,
    load_item_map,
    load_raw_conversations,
    load_user_ids,
)
from ingest.schemas import ProcessingManifest


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file_obj:
        for record in records:
            file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_artifacts(dataset_dir: Path, output_dir: Path) -> ProcessingManifest:
    """Run the full preprocessing pipeline and persist generated artifacts."""
    item_map = load_item_map(dataset_dir / "item_map.json")
    user_ids = load_user_ids(dataset_dir / "user_ids.json")
    user_records = load_final_data(dataset_dir / "final_data.jsonl", user_ids)
    raw_conversations = load_raw_conversations(dataset_dir / "Conversation.txt")

    movie_documents = build_movie_documents(item_map=item_map, user_records=user_records)
    conversation_documents = build_conversation_example_documents(
        user_records=user_records,
        item_map=item_map,
        raw_conversations=raw_conversations,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    _write_jsonl(
        output_dir / "movie_documents.jsonl",
        [document.to_dict() for document in movie_documents],
    )
    _write_jsonl(
        output_dir / "conversation_examples.jsonl",
        [document.to_dict() for document in conversation_documents],
    )

    manifest = ProcessingManifest(
        dataset_dir=str(dataset_dir.resolve()),
        output_dir=str(output_dir.resolve()),
        users=len(user_records),
        movies=len(item_map),
        raw_conversations=len(raw_conversations),
        structured_conversations=sum(
            len(user_record.conversations) for user_record in user_records
        ),
        movie_documents=len(movie_documents),
        conversation_documents=len(conversation_documents),
    )
    _write_json(output_dir / "manifest.json", manifest.to_dict())

    return manifest


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess the Movie CRS dataset into retrieval documents."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("Movie"),
        help="Directory containing final_data.jsonl, item_map.json, user_ids.json, and Conversation.txt.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts") / "preprocessed",
        help="Directory where generated JSONL artifacts will be written.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the preprocessing CLI."""
    args = parse_args()
    manifest = build_artifacts(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest.to_dict(), indent=2))


if __name__ == "__main__":
    main()

