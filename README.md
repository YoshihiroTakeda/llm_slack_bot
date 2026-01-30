# kototoi Slack bot

Kototoi is a Socket Mode Slack bot.

- ✅ Translate a message via a flag reaction and reply in the message thread
- ✅ Answer questions via `@kototoi` mentions using an LLM (Ollama)
- ✅ In DMs, use the entire DM thread as conversation context when replying in a thread
- ✅ Detect arXiv links, fetch title/abstract via the API, and use them in responses

## Key features

### 1) Flag-reaction translation (`reaction_added`)

- Detects flag reactions like `:flag-jp:` (supports both `flag-xx` and `xx`).
- Fetches and translates the *exact message* that received the reaction (not the thread root).
- Posts the translation as a reply in the reacted message’s thread.

Supported languages are defined in `FLAG_TO_LANG` (extend as needed).

### 2) Mention responses (`app_mention`)

- Handles messages where the bot is mentioned in channels, etc.
- If the message includes arXiv URLs, it fetches metadata from the arXiv API and includes it in the LLM prompt.
- If there are no additional instructions (empty / link-only), it appends a default prompt (paper summary format).

### 3) DM responses (`message` in IM)

- Only processes DMs (`channel_type == im`).
- Ignores bot’s own messages to avoid loops.
- For DM thread replies, it fetches the entire thread and passes it to the LLM as “conversation context”, then replies in the same thread.

## arXiv integration

- Extracts arXiv IDs from arXiv URLs (`abs` / `pdf`).
- Calls `https://export.arxiv.org/api/query?id_list=...` to fetch title/authors/abstract.
- Caches results in memory (TTL: 6 hours).
- Instructs the LLM to answer *only within what is supported by the provided abstract* (and to say when information is missing).


## Ollama integration

- Uses `/api/generate` on `OLLAMA_BASE_URL` (`stream: false`).
- Uses `OLLAMA_MODEL`.

Translation is handled by `translate_with_ollama()`, and general responses by `ask_ollama()`.

## Environment variables

Required:

- `SLACK_BOT_TOKEN`: Bot User OAuth Token (`xoxb-...`)
- `SLACK_APP_TOKEN`: App-Level Token for Socket Mode (`xapp-...`)

Optional:

- `OLLAMA_BASE_URL` (default: `http://ollama:11434`)
- `OLLAMA_MODEL` (default: `gpt-oss:20b`)

## Recommended Slack permissions (rough guide)

Exact scopes depend on your workspace setup, but based on `app.py` the bot typically needs:

- Events
  - `reaction_added`
  - `app_mention`
  - `message.im` (DM)
- Web API (read/post)
  - `chat:write`
  - `channels:history` / `groups:history` / `im:history` / `mpim:history` (depending on where it runs)
  - `reactions:read`


### Slack app manifest (example)

Use the following manifest as a starting point for setting up the Slack app.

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
        "message.im",
        "reaction_added"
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

Moreover, you may need to make App-Level Token available in the "App-Level Tokens" section of your app settings.
A token with `connections:write` scope is required for Socket Mode.
Also, you check "Allow users to send Slash commands and messages from the messages tab" in the Messages Tab settings in App Home to enable interaction in the DM.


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


## How to run

This bot runs in Socket Mode.

- Entry point: `python app.py`
- In `__main__`, it calls `SocketModeHandler(app, SLACK_APP_TOKEN).start()`

For Docker-based operation, see `Dockerfile` and `requirements.txt`.

If you use root-less Docker containers, ensure that the systemd service is not terminated when you log out.
You can enable lingering for your user with:
```
loginctl enable-linger <USER>

loginctl show-user <USER> -p Linger
# If Linger=yes, lingering is enabled.
```

## Testing

Run tests using Docker Compose:

```bash
docker-compose -f docker-compose.test.yml run --rm slack-bot-test
```

## Internal function overview

- `strip_mentions(text)`: remove Slack mentions (`<@U...>`)
- `translate_with_ollama(text, target_language)`: translate text to target language
- `fetch_message_text(client, channel, ts)`: retrieve the exact message text by `ts` match
- `fetch_thread_messages(client, channel, thread_ts, limit=60)`: fetch entire thread in chronological order
- `build_thread_context(messages, bot_user_id=None)`: format thread messages for LLM, compressing long threads (>4 messages) to fit context window
- `extract_arxiv_ids(text)` / `fetch_arxiv_meta(arxiv_id)` / `build_arxiv_context(user_text, add_abstract=False, max_papers=2)`: arXiv ID extraction, metadata fetching (cached with 6-hour TTL), and context formatting
- `apply_default_user_message(text)`: apply default message ("こんにちは" or arXiv summary instruction) if empty / link-only
- `build_llm_prompt_parts(system_preamble, user_message, arxiv_ctx="", thread_ctx="", has_images=False)`: build system and user prompt parts
- `ask_ollama(system_prompt, user_prompt=None, images=None)`: query Ollama/LangChain agent with system/user prompts and optional vision images
- `prepare_image_payload(messages)` / `message_has_image_files(event)`: extract and prepare image data URLs for vision models

