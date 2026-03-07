"""Thread and conversation context utilities."""

import requests
from typing import List

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL, THREAD_COMPRESSION_TOKEN_THRESHOLD
from src.utils.message_utils import strip_mentions


def _estimate_thread_tokens(messages: List[dict]) -> int:
    """Rough token count estimate for a list of messages (approx 3 chars/token for mixed Japanese/English)."""
    total_chars = sum(len((m.get("text") or "").strip()) for m in messages)
    return max(0, total_chars // 3)


def needs_thread_compression(messages: List[dict]) -> bool:
    """Return True if the thread is long enough to warrant compression."""
    return _estimate_thread_tokens(messages) > THREAD_COMPRESSION_TOKEN_THRESHOLD


def _compress_thread_messages(messages: List[dict], bot_user_id: str = None) -> str:
    """Compress long thread messages into a summary for LLM context."""
    if not messages:
        return ""

    # Convert each message to concise text
    lines: List[str] = []
    for m in messages:
        raw = (m.get("text") or "").strip()
        if not raw:
            continue

        user_id = m.get("user")
        cleaned = strip_mentions(raw)
        if not cleaned:
            continue

        speaker = f"user:{user_id}" if user_id else "bot"
        lines.append(f"[{speaker}] {cleaned}")

    if not lines:
        return ""

    thread_text = "\n".join(lines)

    compress_prompt = f"""The following is a conversation thread. Summarize the key points (main topics, questions, answers, conclusions, etc.) concisely.
Extract only the essential information in bullet points and omit redundant details.

Conversation:
{thread_text}

Compressed summary:"""

    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": compress_prompt,
                "stream": False,
                "temperature": 0.1,
            },
            timeout=60,
        )
        r.raise_for_status()
        compressed = (r.json().get("response") or "").strip()
        return compressed if compressed else thread_text
    except Exception:
        # If compression fails, return original text
        return thread_text


def build_thread_context(messages: List[dict], bot_user_id: str = None) -> str:
    """Build thread context for LLM, compressing long threads if necessary.

    If the estimated token count is within THREAD_COMPRESSION_TOKEN_THRESHOLD,
    all messages are included as-is.  Otherwise, earlier messages are compressed
    into a summary to fit the context window.
    """
    if not messages:
        return ""

    # Short threads: include all messages
    if not needs_thread_compression(messages):
        lines: List[str] = []
        for m in messages:
            raw = (m.get("text") or "").strip()
            if not raw:
                continue

            user_id = m.get("user")
            cleaned = strip_mentions(raw)
            if not cleaned:
                continue

            speaker = f"user:{user_id}" if user_id else "bot"
            lines.append(f"[{speaker}] {cleaned}")

        return "\n".join(lines).strip()

    # Long threads: compress earlier messages
    past_messages = messages[:-1]
    last_message = messages[-1]

    compressed_past = _compress_thread_messages(past_messages, bot_user_id)

    # Keep last message as-is
    raw = (last_message.get("text") or "").strip()
    if raw:
        user_id = last_message.get("user")
        cleaned = strip_mentions(raw)
        if cleaned:
            speaker = f"user:{user_id}" if user_id else "bot"
            last_msg_text = f"[{speaker}] {cleaned}"

            if compressed_past:
                return f"[過去の会話要約]\n{compressed_past}\n\n[最新のメッセージ]\n{last_msg_text}"
            else:
                return last_msg_text

    return compressed_past or ""
