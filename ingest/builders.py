"""Document builders for Pinecone-ready JSONL outputs."""

from __future__ import annotations

from collections import defaultdict

from ingest.schemas import (
    ConversationExampleDocument,
    ConversationRecord,
    MovieDocument,
    StructuredConversation,
    UserRecord,
)


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _title_for(item_id: str, item_map: dict[str, str]) -> str:
    return item_map.get(item_id, f"UNKNOWN_TITLE::{item_id}")


def _join_titles(item_ids: list[str], item_map: dict[str, str]) -> list[str]:
    return [_title_for(item_id, item_map) for item_id in item_ids]


def _safe_text_list(values: list[str], fallback: str) -> str:
    return ", ".join(values) if values else fallback


def collect_movie_signals(
    user_records: list[UserRecord],
) -> dict[str, dict[str, list[str] | int]]:
    """Aggregate dataset-derived signals for each movie id."""
    stats: dict[str, dict[str, list[str] | int]] = defaultdict(
        lambda: {
            "history_count": 0,
            "recommended_count": 0,
            "liked_count": 0,
            "disliked_count": 0,
            "co_liked": [],
            "co_disliked": [],
        }
    )

    for user_record in user_records:
        history_unique = _dedupe_preserve_order(user_record.history_interaction)
        for item_id in history_unique:
            stats[item_id]["history_count"] = int(stats[item_id]["history_count"]) + 1

        for conversation in user_record.conversations:
            likes = _dedupe_preserve_order(conversation.user_likes)
            dislikes = _dedupe_preserve_order(conversation.user_dislikes)
            rec_items = _dedupe_preserve_order(conversation.rec_item)

            for item_id in likes:
                stats[item_id]["liked_count"] = int(stats[item_id]["liked_count"]) + 1
                others = [value for value in likes if value != item_id]
                cast_list = list(stats[item_id]["co_liked"])
                cast_list.extend(others)
                stats[item_id]["co_liked"] = cast_list

            for item_id in dislikes:
                stats[item_id]["disliked_count"] = (
                    int(stats[item_id]["disliked_count"]) + 1
                )
                others = [value for value in dislikes if value != item_id]
                cast_list = list(stats[item_id]["co_disliked"])
                cast_list.extend(others)
                stats[item_id]["co_disliked"] = cast_list

            for item_id in rec_items:
                stats[item_id]["recommended_count"] = (
                    int(stats[item_id]["recommended_count"]) + 1
                )

    for item_id, item_stats in stats.items():
        item_stats["co_liked"] = _dedupe_preserve_order(list(item_stats["co_liked"]))
        item_stats["co_disliked"] = _dedupe_preserve_order(
            list(item_stats["co_disliked"])
        )

    return stats


def build_movie_documents(
    item_map: dict[str, str],
    user_records: list[UserRecord],
) -> list[MovieDocument]:
    """Create movie-level retrieval documents."""
    signals = collect_movie_signals(user_records)
    documents: list[MovieDocument] = []

    for item_id, title in sorted(item_map.items(), key=lambda pair: pair[0]):
        item_stats = signals.get(
            item_id,
            {
                "history_count": 0,
                "recommended_count": 0,
                "liked_count": 0,
                "disliked_count": 0,
                "co_liked": [],
                "co_disliked": [],
            },
        )
        co_liked_ids = list(item_stats["co_liked"])
        co_disliked_ids = list(item_stats["co_disliked"])
        co_liked_titles = _join_titles(co_liked_ids[:10], item_map)
        co_disliked_titles = _join_titles(co_disliked_ids[:10], item_map)

        text = "\n".join(
            [
                f"Title: {title}",
                f"Item ID: {item_id}",
                "Category: movie",
                f"Historical interactions: {item_stats['history_count']}",
                f"Conversation likes: {item_stats['liked_count']}",
                f"Conversation dislikes: {item_stats['disliked_count']}",
                f"Times recommended: {item_stats['recommended_count']}",
                "Commonly liked with: "
                + _safe_text_list(co_liked_titles, "No co-like signal available"),
                "Commonly disliked with: "
                + _safe_text_list(
                    co_disliked_titles,
                    "No co-dislike signal available",
                ),
                "Use this title only if it matches the user's stated likes,"
                " dislikes, and constraints.",
            ]
        )

        documents.append(
            MovieDocument(
                id=item_id,
                namespace="movies",
                text=text,
                metadata={
                    "item_id": item_id,
                    "title": title,
                    "category": "movie",
                    "source": "item_map+final_data",
                    "history_count": int(item_stats["history_count"]),
                    "liked_count": int(item_stats["liked_count"]),
                    "disliked_count": int(item_stats["disliked_count"]),
                    "recommended_count": int(item_stats["recommended_count"]),
                    "co_liked_titles": co_liked_titles,
                    "co_disliked_titles": co_disliked_titles,
                },
            )
        )

    return documents


def build_conversation_example_documents(
    user_records: list[UserRecord],
    item_map: dict[str, str],
    raw_conversations: dict[int, ConversationRecord],
) -> list[ConversationExampleDocument]:
    """Create conversation-derived retrieval examples."""
    documents: list[ConversationExampleDocument] = []

    for user_record in user_records:
        for conversation in user_record.conversations:
            raw = raw_conversations.get(conversation.conversation_id)
            documents.append(
                _build_single_conversation_document(
                    user_record=user_record,
                    conversation=conversation,
                    item_map=item_map,
                    raw_conversation=raw,
                )
            )

    return documents


def _build_single_conversation_document(
    user_record: UserRecord,
    conversation: StructuredConversation,
    item_map: dict[str, str],
    raw_conversation: ConversationRecord | None,
) -> ConversationExampleDocument:
    liked_titles = _join_titles(conversation.user_likes, item_map)
    disliked_titles = _join_titles(conversation.user_dislikes, item_map)
    recommended_titles = _join_titles(conversation.rec_item, item_map)
    history_titles = _join_titles(user_record.history_interaction[:15], item_map)

    turn_lines: list[str] = []
    if raw_conversation is not None:
        for turn in raw_conversation.turns[:12]:
            turn_lines.append(f"{turn.role.title()}: {turn.content}")

    raw_dialogue = "\n".join(turn_lines) if turn_lines else "No raw dialogue available"

    text = "\n".join(
        [
            f"Conversation ID: {conversation.conversation_id}",
            f"User ID: {user_record.user_id}",
            "User previously interacted with: "
            + _safe_text_list(history_titles, "No history available"),
            "User likes in this conversation: "
            + _safe_text_list(liked_titles, "No explicit likes"),
            "User dislikes in this conversation: "
            + _safe_text_list(disliked_titles, "No explicit dislikes"),
            "Recommended titles in this conversation: "
            + _safe_text_list(recommended_titles, "No recorded recommendation"),
            "Dialogue excerpt:",
            raw_dialogue,
        ]
    )

    return ConversationExampleDocument(
        id=f"conversation-{conversation.conversation_id}",
        namespace="conversation_examples",
        text=text,
        metadata={
            "conversation_id": conversation.conversation_id,
            "conversation_key": conversation.conversation_key,
            "user_id": user_record.user_id,
            "user_index": user_record.user_index,
            "liked_item_ids": conversation.user_likes,
            "liked_titles": liked_titles,
            "disliked_item_ids": conversation.user_dislikes,
            "disliked_titles": disliked_titles,
            "recommended_item_ids": conversation.rec_item,
            "recommended_titles": recommended_titles,
            "source": "final_data+Conversation.txt",
            "history_size": len(user_record.history_interaction),
        },
    )

