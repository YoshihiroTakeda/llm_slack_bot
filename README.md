# kototoi Slack bot

**Kototoi** is a local LLM Slack bot designed to support astronomy researchers. It provides features such as interactions with academic papers centered on arXiv, multilingual translation via flag reactions, conversational AI support in channels and DMs, and automatic paper summarization. Running in Socket Mode, it can be safely used within your Slack workspace without exposing the local LLM environment externally.

## Main Features

### 1) Translation via Reactions (`reaction_added`)

When you add a flag reaction to a message, it translates the message to the corresponding language. In principle, it can translate to all languages supported by the LLM, but currently only the following languages are subscribed for reactions. These were arbitrarily determined by the LLM and may be updated in the future.

**Supported languages:**
```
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
"ru": "Russian"
```

**Technical details:**
- Detects flag reactions like `:flag-jp:` (supports both `flag-xx` and `xx`).
- Fetches and translates the *exact message* that received the reaction (not the thread root).
- Posts the translation as a reply in the reacted message's thread.
- Defined in `FLAG_TO_LANG` in the code (extend as needed).

### 2) Conversations via Mentions in Channels (`app_mention`)

When invited to a channel, the bot responds to messages with `@kototoi` mentions.

**Technical details:**
- Handles messages where the bot is mentioned in channels, etc.
- If the message includes arXiv URLs, it fetches metadata from the arXiv API and includes it in the LLM input.
- If there are no additional instructions (empty / link-only), it appends a default prompt (paper summary format).

### 3) Conversations in DMs (IM `message`)

kototoi can have conversations in DMs. When you create a thread, it references the conversation content within that thread to respond.

**Technical details:**
- Only processes DMs (`channel_type == im`).
- Ignores the bot's own messages to prevent loops.
- For DM thread replies, it fetches the entire thread and passes it to the LLM as "conversation context", then replies in the same thread.

### 4) Auto-responses to Specific Channels

For specific channels, it can return specific responses when conditions are met, even without mentions.
- Conditions and response content must be configured by an administrator.
- Example: When only an arXiv link is posted, it sends a summary of the content.

## arXiv Integration

- Extracts arXiv IDs from arXiv URLs (`abs` / `pdf`).
- Calls `https://export.arxiv.org/api/query?id_list=...` to fetch title/authors/abstract.
- Caches results in memory (TTL: 6 hours).
- Instructs the LLM to answer *only within what is supported by the provided abstract* and to explicitly state when information is insufficient.

## Ollama Integration

- Uses `langchain_ollama.ChatOllama` through `create_agent(...)`.
- Uses `OLLAMA_MODEL`, preserving tool calling (`web_search` / `arxiv_rag_answer`) while generating responses incrementally via `astream(...)`.
- Streams Slack replies via `chat_stream` / `chat.startStream` when available, with same-message update fallback when streaming APIs are unavailable.

Translation is handled by `translate_with_ollama()`, and general responses by `ask_ollama()`.

## Environment Variables

Required:

- `SLACK_BOT_TOKEN`: Bot User OAuth Token (`xoxb-...`)
- `SLACK_APP_TOKEN`: App-Level Token for Socket Mode (`xapp-...`)

Optional:

- `OLLAMA_BASE_URL` (default: `http://ollama:11434`)
- `OLLAMA_MODEL` (default: `gpt-oss:20b`)
- `OLLAMA_TRANSLATION_MODEL` (defaults to `OLLAMA_MODEL`; a smaller non-thinking model is recommended for translations)

## Recommended Slack Permissions (Guide)

While the exact scopes depend on workspace configuration, the following are generally required based on `app.py`.

- Events
  - `reaction_added`
  - `app_mention`
  - `message.im` (DM)
- Web API (read/post)
  - `chat:write`
  - `channels:history` / `groups:history` / `im:history` / `mpim:history` (depending on usage location)
  - `reactions:read`

### Slack app manifest (Example)

### Slack app manifest (Example)

You can use the following manifest as a starting point when setting up your Slack App.

```json
{
  "display_information": {
    "name": "kototoi"
  },
  "settings": {
    "org_deploy_enabled": false,
    "socket_mode_enabled": true,
    "is_hosted": false,
    "token_rotation_enabled": false,
    "event_subscriptions": {
      "bot_events": [
        "app_mention",
        "message.channels",
        "message.im"
      ]
    }
  },
  "oauth_config": {
    "scopes": {
      "bot": [
        "app_mentions:read",
        "chat:write",
        "im:history",
        "files:read",
        "channels:history",
        "groups:history",
        "reactions:read"
      ]
    }
  },
  "features": {
    "bot_user": {
      "display_name": "kototoi",
      "always_online": true
    }
  }
}
```

Also, you may need to issue an App-Level Token in the app settings under "App-Level Tokens".
For Socket Mode, a token with `connections:write` scope is required.

## Project Structure

```
slack_bot/
├── app.py                    # Main entry point
├── src/
│   ├── config.py            # Configuration and constants
│   ├── handlers/            # Event handlers
│   │   ├── arxiv_handler.py    # arXiv API integration
│   │   ├── image_handler.py    # Image processing for vision models
│   │   └── llm_handler.py      # LLM/Ollama interaction
│   ├── utils/               # Utility modules
│   │   ├── message_utils.py    # Message processing utilities
│   │   ├── thread_utils.py     # Thread context management
│   │   └── prompt_builder.py   # LLM prompt construction
│   └── core/                # Core tools
│       └── tools.py            # Web search and arXiv RAG tools
├── test/                    # Test suite
└── requirements.txt         # Dependencies
```

## Running the Bot

This bot runs in Socket Mode.

- Entry point: `python app.py`
- Calls `SocketModeHandler(app, SLACK_APP_TOKEN).start()` in `__main__`

For Docker operation, refer to `Dockerfile` and `requirements.txt`.

When using rootless Docker containers, ensure systemd services don't terminate on logout.
User lingering can be enabled with:

```
loginctl enable-linger <USER>

loginctl show-user <USER> -p Linger
# If Linger=yes, lingering is enabled.
```

## Running Tests

Run tests using Docker Compose:

```bash
docker-compose -f docker-compose.test.yml run --rm slack-bot-test
```

## Internal Function Overview

- `strip_mentions(text)`: Remove Slack mentions (`<@U...>`)
- `translate_with_ollama(text, target_language)`: Translate text to target language
- `fetch_message_text(client, channel, ts)`: Retrieve exact message text by `ts` match
- `fetch_thread_messages(client, channel, thread_ts, limit=60)`: Fetch entire thread in chronological order
- `build_thread_context(messages, bot_user_id=None)`: Format thread messages for LLM. Compresses long threads (4+ messages) to fit context window
- `extract_arxiv_ids(text)` / `fetch_arxiv_meta(arxiv_id)` / `build_arxiv_context(user_text, add_abstract=False, max_papers=2)`: arXiv ID extraction, metadata fetching (in-memory cache with 6-hour TTL), and context formatting
- `apply_default_user_message(text)`: Apply default message ("こんにちは" or arXiv summary instruction) if empty / link-only
- `build_llm_prompt_parts(system_preamble, user_message, arxiv_ctx="", thread_ctx="", has_images=False)`: Build system and user prompt parts
- `ask_ollama(system_prompt, user_prompt=None, images=None)`: Compatibility wrapper that aggregates the streamed response into final text
- `ask_ollama_stream(system_prompt, user_prompt=None, images=None)`: Run the tool-calling LangChain agent incrementally with `astream(...)`
