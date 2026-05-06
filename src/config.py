"""Configuration constants for the Slack bot."""

import os
import re
from typing import Dict

# Environment variables
SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN", "")
SLACK_APP_TOKEN = os.getenv("SLACK_APP_TOKEN", "")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest")
OLLAMA_TRANSLATION_MODEL = os.getenv("OLLAMA_TRANSLATION_MODEL", OLLAMA_MODEL)
OLLAMA_TRANSLATION_THINK = os.getenv("OLLAMA_TRANSLATION_THINK", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# Image handling limits (vision models only)
MAX_INLINE_IMAGES = 3
MAX_IMAGE_BYTES = 3 * 1024 * 1024  # 3 MB per image to avoid huge payloads
VISION_CACHE_TTL = 3600  # seconds

# Language mapping from flag emojis
FLAG_TO_LANG: Dict[str, str] = {
    "jp": "Japanese",
    "us": "English",
    "gb": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "kr": "Korean",
    "cn": "Chinese (Simplified)",
    "tw": "Chinese (Traditional)",
    "ru": "Russian",
}

# Regular expressions
FLAG_RE = re.compile(r"^(?:flag-)?([a-z]{2})$")  # "flag-jp" / "jp" both supported
MENTION_RE = re.compile(r"<@U[A-Z0-9]+>")

ARXIV_ID_RE = re.compile(
    r"(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf)/"
    r"(?P<id>(?:[a-z\-]+/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?)"
    r"(?:\.pdf)?",
    re.IGNORECASE,
)

# arXiv cache configuration
ARXIV_TTL_SEC = 6 * 3600
ARXIV_MIN_INTERVAL_SEC = float(os.getenv("ARXIV_MIN_INTERVAL_SEC", "3.0"))
ARXIV_RETRY_ATTEMPTS = int(os.getenv("ARXIV_RETRY_ATTEMPTS", "3"))

# DuckDuckGo search rate limiting
DDGS_MIN_INTERVAL_SEC = float(os.getenv("DDGS_MIN_INTERVAL_SEC", "5.0"))

# Thread compression threshold (token-based; approx 3 chars/token for mixed Japanese/English)
THREAD_COMPRESSION_TOKEN_THRESHOLD = int(os.getenv("THREAD_COMPRESSION_TOKEN_THRESHOLD", "40000"))
THREAD_COMPRESSION_THRESHOLD = THREAD_COMPRESSION_TOKEN_THRESHOLD

# Prompt rules for Slack mrkdwn formatting
PROMPT_RULES = """Rules:
- Do NOT use Markdown.
- Use *asterisks* for emphasis instead of Markdown headers (do NOT use #, ## or double **asterisks**).
- Do NOT use **double asterisks** for emphasis.
- Use *single asterisks* for emphasis.
- Use _italics_ for italic text.
- Use `inline code` and ```code blocks``` when appropriate.
- Use bullet points with "•" where helpful.
- Do NOT use tables.
- Do NOT use HTML.
- Do NOT mention that you are using Markdown or mrkdwn.
- Output only the message body suitable for a Slack mrkdwn section.
- Do NOT use LaTeX (e.g., $E=mc^2$, \\(M_*\\sim10^{14}M_\\odot\\)).
- Use ASCII math or Unicode symbols instead.
- Bold MUST be written as *bold*.
- Using **bold** is an ERROR.
- Do not translate Japanese names as meanings.
- Treat them as proper nouns.
- If uncertain, preserve the original form.
Strictly forbidden:
- ** double asterisks **
"""

APP_MENTION_SYSTEM = (
    "You are a helpful assistant for astronomers integrated into Slack, \"kototoi\" (言問). Respond concisely and helpfully to the user's query.\n"
    "Provide your answer in the same language as the user's message. If there are no cues for the language, respond in Japanese.\n"
    "All responses MUST be written using Slack mrkdwn formatting.\n"
    "Use the `web_search` tool when you need up-to-date, niche, or verifiable facts (e.g., recent events, statistics, official docs, product specs, or claims that should be backed by evidence). If the user explicitly asks for sources, always use `web_search`.\n"
    "When you use `web_search`, cite sources by including the URLs you relied on in your final answer (e.g., a short 'Sources:' section with bullet-point URLs). Do not fabricate citations.\n\n"
    "If you have to know a content of a non-arXiv URL, use the `open_url_context` tool to open the linked page and use its contents as context before answering. If the message is mostly just a URL, first summarize the linked page in the user's language.\n"
    "Always use the arxiv_rag_answer tool to answer questions about a specific arXiv papers."
    "The query to this tool should be English keywords or specific questions about the paper you want to know more about. "
    "Cite the arXiv ID in your answer when you use this tool.\n"
    "Again, Provide your answer in the same language as the user's message.\n"
)

ARXIV_INSTRUCTION = """If ARXIV_CONTEXT is provided, treat it as the paper summary (title/abstract) and answer using it. Do not invent details that are not supported by ARXIV_CONTEXT. If information is missing, you try use the arxiv_rag_answer tool to obtain more information. Even if you cannot obtain from the paper, say so. Almost always, you should use the arxiv_rag_answer tool.

ARXIV_CONTEXT:
{arxiv_ctx}
"""

THREAD_CONTEXT_HEADER = "Conversation context (the whole DM thread):\n{thread_ctx}\n\n"

# Channel-only arXiv link auto summary
ARXIV_SUMMARY_CHANNELS = {
    c.strip() for c in (os.getenv("ARXIV_SUMMARY_CHANNELS", "") or "").split(",") if c.strip()
}

ARXIV_SUMMARY_DEFAULT_INSTRUCTION = """この論文の原題とその邦訳を示した後、論文の要点を【背景】、【目的】、【手法】、【結果】、【考察】ごとに分けて説明してください。
例:
Title: (original title)
タイトル: (translated title)
*【背景】*
• ~~~~
• ~~~~
*【目的】*
• ~~~~
• ~~~~
*【手法】*
• ~~~~
• ~~~~
*【結果】*
• ~~~~
• ~~~~
*【考察】*
• ~~~~
• ~~~~
以上の形式で答えてください。
"""
