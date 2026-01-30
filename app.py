"""Slack bot for astronomy assistance with arXiv integration."""

from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from src.config import (
    SLACK_BOT_TOKEN,
    SLACK_APP_TOKEN,
    FLAG_TO_LANG,
    FLAG_RE,
    ARXIV_SUMMARY_CHANNELS,
    APP_MENTION_SYSTEM,
)
from src.utils.message_utils import (
    strip_mentions,
    translate_with_ollama,
    fetch_message_text,
    fetch_thread_messages,
    apply_default_user_message,
    is_bot_event,
)
from src.utils.thread_utils import build_thread_context
from src.handlers.arxiv_handler import (
    build_arxiv_context,
    is_only_arxiv_links,
)
from src.handlers.image_handler import prepare_image_payload, message_has_image_files
from src.utils.prompt_builder import build_llm_prompt_parts
from src.handlers.llm_handler import ask_ollama

# Initialize Slack app only if token is available
# This allows importing the module for testing without valid credentials
app = App(token=SLACK_BOT_TOKEN) if SLACK_BOT_TOKEN else None



def _is_target_arxiv_summary_channel(channel_id: str) -> bool:
    """Check if channel should auto-summarize arXiv links."""
    return bool(channel_id) and channel_id in ARXIV_SUMMARY_CHANNELS


def _should_auto_summarize_arxiv_message(event: dict) -> bool:
    """Check if message should trigger auto-summary (channel + arXiv links only)."""
    # Only in designated channels
    if not _is_target_arxiv_summary_channel(event.get("channel")):
        return False

    # Ignore bot messages (prevent loops)
    if is_bot_event(event):
        return False

    text = (event.get("text") or "").strip()
    if not text:
        return False

    # Only auto-summarize if text is arXiv links
    if not is_only_arxiv_links(text):
        return False

    return True


@app.event("reaction_added")
def on_reaction_added(body, client, logger):
    """Handle emoji reactions for translation."""
    event = body.get("event", {})
    reaction = event.get("reaction", "")  # e.g., "flag-jp"
    m = FLAG_RE.match(reaction)
    if not m:
        return

    cc = m.group(1)  # country code
    target_language = FLAG_TO_LANG.get(cc)
    if not target_language:
        return

    item = event.get("item", {})
    if item.get("type") != "message":
        return

    channel = item.get("channel")
    ts = item.get("ts")
    if not (channel and ts):
        return

    # Fetch the message that received the reaction
    text = fetch_message_text(client, channel, ts).strip()

    # Fallback to original_message if needed
    if not text:
        original_message = event.get("message", {}) or {}
        text = (original_message.get("text") or "").strip()

    text = strip_mentions(text)
    if not text:
        return

    # Translate and post as thread reply
    translated = translate_with_ollama(text, target_language)

    client.chat_postMessage(
        channel=channel,
        thread_ts=ts,
        text=f":flag-{cc}: ({target_language})\n{translated}\n\n_(auto-translation by Ollama)_",
    )


@app.event("app_mention")
def on_mention(body, say, client, logger):
    """Handle app mentions in channels and threads."""
    event = body.get("event", {}) or {}
    text = event.get("text", "")
    cleaned = " ".join([t for t in text.split() if not t.startswith("<@")]).strip()
    is_only_arxiv = is_only_arxiv_links(cleaned)

    channel = event.get("channel")
    event_ts = event.get("ts")
    thread_ts = event.get("thread_ts") or event_ts
    is_in_thread = bool(channel and thread_ts)

    # Fetch thread context if in thread
    thread_ctx = ""
    thread_msgs = []
    if is_in_thread:
        try:
            thread_msgs = fetch_thread_messages(client, channel, thread_ts)
            thread_ctx = build_thread_context(thread_msgs)
        except Exception as e:
            logger.exception("failed to fetch thread messages: %s", e)

    # Extract and build arXiv context
    try:
        arxiv_ctx = build_arxiv_context(thread_ctx or cleaned, add_abstract=is_only_arxiv)
    except Exception:
        arxiv_ctx = ""

    # Apply default message if no useful content
    cleaned = apply_default_user_message(cleaned)

    # Prepare images if in thread
    images = []
    if thread_msgs:
        images = prepare_image_payload(thread_msgs)

    # Build LLM prompts
    system_prompt, user_prompt = build_llm_prompt_parts(
        system_preamble=APP_MENTION_SYSTEM,
        user_message=cleaned,
        arxiv_ctx=arxiv_ctx,
        thread_ctx=thread_ctx,
        has_images=bool(images),
    )

    # Get response from LLM
    reply = ask_ollama(system_prompt, user_prompt, images=images)
    
    # Post reply in thread
    say(reply, thread_ts=thread_ts)


def _handle_dm_message(event: dict, *, say, client, logger) -> None:
    """Handle DM messages."""
    # Ignore bot messages
    if is_bot_event(event):
        return

    channel = event.get("channel")
    text = (event.get("text") or "").strip()
    has_images = message_has_image_files(event)
    is_only_arxiv = is_only_arxiv_links(text)
    
    if not channel or (not text and not has_images):
        return

    # Check if this is a thread reply
    thread_ts = event.get("thread_ts")
    event_ts = event.get("ts")
    is_thread_reply = bool(thread_ts and event_ts and thread_ts != event_ts)

    # Get bot user ID
    bot_user_id = None
    try:
        auth = client.auth_test()
        bot_user_id = auth.get("user_id")
    except Exception:
        pass

    # Handle thread reply
    if is_thread_reply:
        try:
            msgs = fetch_thread_messages(client, channel, thread_ts)
        except Exception as e:
            logger.exception("failed to fetch thread messages: %s", e)
            msgs = []

        thread_ctx = build_thread_context(msgs, bot_user_id=bot_user_id)

        # Collect images
        if msgs:
            images = prepare_image_payload(msgs)
        elif has_images:
            images = prepare_image_payload([event])
        else:
            images = []

        # Build arXiv context
        arxiv_ctx = build_arxiv_context(thread_ctx, add_abstract=is_only_arxiv)

        # Process user message
        user_text = strip_mentions(text)
        user_text = apply_default_user_message(user_text)

        # Build prompts
        prompt_system, prompt_user = build_llm_prompt_parts(
            system_preamble=APP_MENTION_SYSTEM,
            user_message=user_text,
            arxiv_ctx=arxiv_ctx,
            thread_ctx=thread_ctx,
            has_images=bool(images),
        )

        reply = ask_ollama(prompt_system, prompt_user, images=images)
        say(reply, thread_ts=thread_ts, reply_broadcast=is_only_arxiv)
        return

    # Handle regular DM (not in thread)
    arxiv_ctx = build_arxiv_context(text, add_abstract=is_only_arxiv) if text else ""
    text = apply_default_user_message(text)

    images = prepare_image_payload([event]) if has_images else []

    prompt_system, prompt_user = build_llm_prompt_parts(
        system_preamble=APP_MENTION_SYSTEM,
        user_message=text,
        arxiv_ctx=arxiv_ctx,
        has_images=bool(images),
    )

    reply = ask_ollama(prompt_system, prompt_user, images=images)
    say(reply, thread_ts=event.get("ts"), reply_broadcast=is_only_arxiv)


def _handle_channel_message(event: dict, *, client, logger) -> None:
    """Handle channel messages (auto-summarize arXiv links)."""
    # Ignore bot messages
    if is_bot_event(event):
        return

    # Check if should auto-summarize
    if not _should_auto_summarize_arxiv_message(event):
        return

    channel = event.get("channel")
    ts = event.get("ts")
    if not (channel and ts):
        return

    text = (event.get("text") or "").strip()
    arxiv_ctx = build_arxiv_context(text, add_abstract=True)
    if not arxiv_ctx:
        return

    # Build prompts for arXiv summary
    prompt_system, prompt_user = build_llm_prompt_parts(
        system_preamble=APP_MENTION_SYSTEM,
        user_message=apply_default_user_message(text),
        arxiv_ctx=arxiv_ctx,
    )

    try:
        reply = ask_ollama(prompt_system, prompt_user)
    except Exception as e:
        logger.exception("failed to summarize arXiv link: %s", e)
        return

    try:
        client.chat_postMessage(
            channel=channel,
            thread_ts=ts,
            text=reply,
            reply_broadcast=is_only_arxiv_links(text),
        )
    except Exception as e:
        logger.exception("failed to post arXiv summary: %s", e)


@app.event("message")
def on_message(body, say, client, logger):
    """Main message handler - routes to DM or channel handler."""
    event = body.get("event", {}) or {}

    channel_type = event.get("channel_type")
    if channel_type == "im":
        _handle_dm_message(event, say=say, client=client, logger=logger)
    else:
        _handle_channel_message(event, client=client, logger=logger)


if __name__ == "__main__":
    SocketModeHandler(app, SLACK_APP_TOKEN).start()
