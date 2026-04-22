"""Parsers for the Movie CRS raw dataset."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ingest.schemas import (
    ConversationRecord,
    StructuredConversation,
    Turn,
    UserRecord,
)


TURN_PATTERN = re.compile(r"^(User|Agent):\s*(.*)$")


def load_item_map(path: Path) -> dict[str, str]:
    """Load movie/item id to title mapping."""
    with path.open("r", encoding="utf-8") as file_obj:
        data = json.load(file_obj)
    return {str(key): str(value) for key, value in data.items()}


def load_user_ids(path: Path) -> dict[str, int]:
    """Load external user id to internal numeric id mapping."""
    with path.open("r", encoding="utf-8") as file_obj:
        data = json.load(file_obj)
    return {str(key): int(value) for key, value in data.items()}


def load_final_data(path: Path, user_id_map: dict[str, int]) -> list[UserRecord]:
    """Parse the JSONL user records from final_data.jsonl."""
    records: list[UserRecord] = []

    with path.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if not line.strip():
                continue

            row = json.loads(line)
            user_id, payload = next(iter(row.items()))

            conversations: list[StructuredConversation] = []
            for conversation_entry in payload.get("Conversation", []):
                conversation_key, conversation_payload = next(
                    iter(conversation_entry.items())
                )
                conversations.append(
                    StructuredConversation(
                        conversation_key=conversation_key,
                        conversation_id=int(conversation_payload["conversation_id"]),
                        user_likes=[
                            str(item_id)
                            for item_id in conversation_payload.get("user_likes", [])
                        ],
                        user_dislikes=[
                            str(item_id)
                            for item_id in conversation_payload.get("user_dislikes", [])
                        ],
                        rec_item=[
                            str(item_id)
                            for item_id in conversation_payload.get("rec_item", [])
                        ],
                    )
                )

            records.append(
                UserRecord(
                    user_id=str(user_id),
                    user_index=user_id_map.get(str(user_id)),
                    history_interaction=[
                        str(item_id)
                        for item_id in payload.get("history_interaction", [])
                    ],
                    user_might_like=[
                        str(item_id) for item_id in payload.get("user_might_like", [])
                    ],
                    conversations=conversations,
                )
            )

    return records


def load_raw_conversations(path: Path) -> dict[int, ConversationRecord]:
    """Parse Conversation.txt into conversation_id -> turns."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    conversations: dict[int, ConversationRecord] = {}
    current_id: int | None = None
    current_turns: list[Turn] = []

    def flush() -> None:
        nonlocal current_id, current_turns
        if current_id is not None:
            conversations[current_id] = ConversationRecord(
                conversation_id=current_id,
                turns=current_turns,
            )
        current_id = None
        current_turns = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if line.isdigit():
            flush()
            current_id = int(line)
            continue

        match = TURN_PATTERN.match(line)
        if match and current_id is not None:
            role, content = match.groups()
            current_turns.append(Turn(role=role.lower(), content=content.strip()))

    flush()
    return conversations

