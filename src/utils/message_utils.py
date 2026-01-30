"""Utilities for message processing."""

import requests
from typing import List

from src.config import MENTION_RE, OLLAMA_BASE_URL, OLLAMA_MODEL, ARXIV_SUMMARY_DEFAULT_INSTRUCTION
from src.handlers.arxiv_handler import is_only_arxiv_links


def strip_mentions(text: str) -> str:
    """Remove Slack mentions from text."""
    return MENTION_RE.sub("", text).strip()


def translate_with_ollama(text: str, target_language: str) -> str:
    """Translate text to target language using Ollama."""
    prompt = f"""Translate the following Slack message into {target_language}.
- Keep formatting, URLs, code blocks, and mentions as-is.
- Output only the translated text.
- Slack mentions (<@UXXXX>) have been removed and should NOT appear in the output.
- Use *asterisks* for emphasis instead of Markdown headers (do NOT use # or ##).
- Use `inline code` and ```code blocks``` when appropriate.
- Use bullet points with "•" or "-" where helpful.
- Do NOT use tables.
- Do NOT use HTML.
- Output only the message body suitable for a Slack mrkdwn section.

YOU MUST OUTPUT in {target_language}!

TEXT:
{text}
"""
    r = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False, "temperature": 0.1},
        timeout=180,
    )
    r.raise_for_status()
    return (r.json().get("response") or "").strip()


def fetch_message_text(client, channel: str, ts: str) -> str:
    """Fetch exact message text by ts (handles threads correctly)."""
    # 1) Try thread replies first (for thread messages)
    try:
        res = client.conversations_replies(channel=channel, ts=ts, limit=200)
        msgs = res.get("messages", []) or []
        for m in msgs:
            if (m.get("ts") or "") == ts:
                return (m.get("text") or "")
    except Exception:
        pass

    # 2) Fallback to channel history
    try:
        res = client.conversations_history(channel=channel, latest=ts, inclusive=True, limit=10)
        msgs = res.get("messages", []) or []
        for m in msgs:
            if (m.get("ts") or "") == ts:
                return (m.get("text") or "")
    except Exception:
        pass

    return ""


def fetch_thread_messages(client, channel: str, thread_ts: str, limit: int = 60) -> List[dict]:
    """Fetch all thread messages (parent + replies) in chronological order."""
    res = client.conversations_replies(channel=channel, ts=thread_ts, limit=limit)
    msgs = res.get("messages", [])
    # Sort by timestamp to ensure chronological order
    msgs.sort(key=lambda m: float(m.get("ts", "0") or "0"))
    return msgs


def apply_default_user_message(text: str) -> str:
    """Apply default message when input is empty or only links."""
    if text == "":
        return "こんにちは"
    if is_only_arxiv_links(text):
        return ARXIV_SUMMARY_DEFAULT_INSTRUCTION
    return text


def is_bot_event(event: dict) -> bool:
    """Check if event is from bot itself (to prevent loops)."""
    return bool(event.get("bot_id") or event.get("subtype") == "bot_message")
