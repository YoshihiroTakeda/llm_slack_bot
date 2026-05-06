"""Slack bot for astronomy assistance with arXiv integration."""

import asyncio
from dataclasses import dataclass, field
import json

import requests

from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from src.config import (
    SLACK_BOT_TOKEN,
    SLACK_APP_TOKEN,
    FLAG_TO_LANG,
    FLAG_RE,
    ARXIV_SUMMARY_CHANNELS,
    APP_MENTION_SYSTEM,
    OLLAMA_TRANSLATION_MODEL,
)
from src.utils.message_utils import (
    strip_mentions,
    translate_with_ollama,
    translate_with_ollama_stream,
    fetch_message_text,
    fetch_thread_messages,
    apply_default_user_message,
    is_bot_event,
)
from src.utils.thread_utils import build_thread_context, needs_thread_compression
from src.handlers.arxiv_handler import (
    ArxivRateLimitError,
    build_arxiv_context,
    is_only_arxiv_links,
)
from src.handlers.image_handler import prepare_image_payload, message_has_image_files
from src.utils.prompt_builder import build_llm_prompt_parts
from src.handlers.llm_handler import ask_ollama_stream, LLMTimeoutError, send_timeout_message

# Initialize Slack app only if token is available
# This allows importing the module for testing without valid credentials
app = App(token=SLACK_BOT_TOKEN) if SLACK_BOT_TOKEN else None


@dataclass
class LLMRequestContext:
    """Resolved request data for one LLM invocation."""

    kind: str
    channel: str
    user: str | None
    source_ts: str
    reply_thread_ts: str | None
    system_prompt: str
    user_prompt: str
    images: list[str] = field(default_factory=list)
    reply_broadcast: bool = False
    mirror_to_channel: bool = False


class _SlackReplyStream:
    """Small adapter for Slack streaming replies with a chat.update fallback."""

    def __init__(
        self,
        client,
        *,
        channel: str,
        thread_ts: str | None,
        initial_text: str,
        recipient_user_id: str | None,
        recipient_team_id: str | None,
        reply_broadcast: bool,
    ) -> None:
        self.client = client
        self.channel = channel
        self.thread_ts = thread_ts
        self.reply_broadcast = reply_broadcast
        self._stream = None
        self._stream_ts: str | None = None
        self._full_text = initial_text
        self._pending_text = ""
        self._update_threshold = 240
        self._mode = "message_update"

        is_dm = channel.startswith("D")
        can_use_native_stream = (
            thread_ts is not None
            and
            not reply_broadcast
            and (
                is_dm or (recipient_user_id is not None and recipient_team_id is not None)
            )
        )

        if can_use_native_stream and hasattr(client, "chat_stream"):
            try:
                stream_kwargs = {
                    "channel": channel,
                    "thread_ts": thread_ts,
                    "buffer_size": 256,
                }
                if not is_dm:
                    stream_kwargs["recipient_user_id"] = recipient_user_id
                    stream_kwargs["recipient_team_id"] = recipient_team_id
                self._stream = client.chat_stream(**stream_kwargs)
                self._mode = "chat_stream"
                self._stream.append(markdown_text=initial_text)
                return
            except Exception:
                self._stream = None
                self._mode = "message_update"

        if can_use_native_stream and hasattr(client, "chat_startStream"):
            try:
                start_kwargs = {
                    "channel": channel,
                    "thread_ts": thread_ts,
                }
                if not is_dm:
                    start_kwargs["recipient_user_id"] = recipient_user_id
                    start_kwargs["recipient_team_id"] = recipient_team_id
                response = client.chat_startStream(**start_kwargs)
                self._stream_ts = response.get("ts")
                if self._stream_ts:
                    self._mode = "api_stream"
                    client.chat_appendStream(
                        channel=channel,
                        ts=self._stream_ts,
                        markdown_text=initial_text,
                    )
                    return
            except Exception:
                self._stream_ts = None
                self._mode = "message_update"

        post_kwargs = {
            "channel": channel,
            "text": initial_text,
        }
        if thread_ts:
            post_kwargs["thread_ts"] = thread_ts
        response = client.chat_postMessage(**post_kwargs)
        self._stream_ts = response.get("ts")

    def append(self, text: str) -> None:
        """Append streamed text."""
        if not text:
            return

        if self._mode == "chat_stream" and self._stream is not None:
            self._stream.append(markdown_text=text)
            self._full_text += text
            return

        if self._mode == "api_stream" and self._stream_ts:
            self.client.chat_appendStream(
                channel=self.channel,
                ts=self._stream_ts,
                markdown_text=text,
            )
            self._full_text += text
            return

        self._full_text += text
        self._pending_text += text
        if len(self._pending_text) >= self._update_threshold or "\n" in self._pending_text:
            self._flush_update()

    def stop(self) -> None:
        """Finalize the stream."""
        if self._mode == "chat_stream" and self._stream is not None:
            response = self._stream.stop()
            if not self._stream_ts and response is not None:
                self._stream_ts = response.get("ts")
            self._broadcast_reply()
            return

        if self._mode == "api_stream" and self._stream_ts:
            response = self.client.chat_stopStream(channel=self.channel, ts=self._stream_ts)
            if response is not None and response.get("ts"):
                self._stream_ts = response.get("ts")
            self._broadcast_reply()
            return

        self._flush_update(force=True)
        self._broadcast_reply()

    def _flush_update(self, *, force: bool = False) -> None:
        """Flush buffered text when using chat.update fallback."""
        if not self._stream_ts:
            return
        if not force and not self._pending_text:
            return

        self.client.chat_update(
            channel=self.channel,
            ts=self._stream_ts,
            text=self._full_text,
        )
        self._pending_text = ""

    def _broadcast_reply(self) -> None:
        """Broadcast an existing thread reply after content is finalized."""
        if not self.reply_broadcast or not self._stream_ts:
            return

        self.client.chat_update(
            channel=self.channel,
            ts=self._stream_ts,
            reply_broadcast=True,
        )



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


def _build_retry_payload(
    kind: str,
    *,
    channel: str,
    user: str,
    source_ts: str,
    thread_ts: str = None,
) -> dict:
    """Build lightweight retry payload (no LLM context is stored)."""
    payload = {
        "kind": kind,
        "channel": channel,
        "user": user,
        "source_ts": source_ts,
    }
    if thread_ts:
        payload["thread_ts"] = thread_ts
    return payload


def _build_retry_payload_from_event(kind: str, event: dict) -> dict:
    """Build retry payload before a full LLM request context exists."""
    source_ts = event.get("ts")
    thread_ts = event.get("thread_ts")
    if kind in {"app_mention", "dm_thread"}:
        thread_ts = thread_ts or source_ts
    elif kind == "arxiv_auto":
        thread_ts = source_ts
    else:
        thread_ts = None

    return _build_retry_payload(
        kind,
        channel=event.get("channel"),
        user=event.get("user"),
        source_ts=source_ts,
        thread_ts=thread_ts,
    )


def _send_arxiv_temporary_error_message(
    client,
    *,
    channel: str,
    user: str | None,
    logger,
    retry_payload: dict | None = None,
) -> None:
    """Send a Slack-visible arXiv temporary failure message with retry button."""
    if not channel:
        return

    text = (
        ":warning: arXiv API が一時的に混み合っているため、論文要旨を取得できませんでした。\n"
        "少し時間をおいてから、下の *再試行* ボタンを押してください。"
    )

    blocks = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": text,
            },
        }
    ]

    if retry_payload:
        try:
            retry_value = json.dumps(retry_payload, ensure_ascii=False, separators=(",", ":"))
            blocks.append(
                {
                    "type": "actions",
                    "elements": [
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "再試行"},
                            "action_id": "retry_llm_response",
                            "value": retry_value,
                            "style": "primary",
                        }
                    ],
                }
            )
        except Exception as e:
            logger.exception("failed to build arXiv retry payload block: %s", e)

    try:
        if user:
            client.chat_postEphemeral(
                channel=channel,
                user=user,
                text=text,
                blocks=blocks,
            )
            return

        post_kwargs = {
            "channel": channel,
            "text": text,
            "blocks": blocks,
        }
        thread_ts = retry_payload.get("thread_ts") if retry_payload else None
        if thread_ts:
            post_kwargs["thread_ts"] = thread_ts
        client.chat_postMessage(**post_kwargs)
    except Exception as post_err:
        logger.exception("failed to post arXiv temporary error message: %s", post_err)


def _delete_ephemeral_retry_message(client, body: dict, logger) -> None:
    """Try to delete clicked ephemeral retry message."""
    response_url = body.get("response_url")
    if not response_url:
        return

    try:
        response = requests.post(
            response_url,
            json={"delete_original": True},
            timeout=10,
        )
        response.raise_for_status()
    except Exception as e:
        if "message_not_found" in str(e):
            logger.debug(
                "retry ephemeral message could not be deleted via response_url; ignoring"
            )
            return

        logger.warning("failed to delete retry ephemeral message: %s", e)


def _get_bot_user_id(client) -> str | None:
    """Get bot user ID if available."""
    try:
        auth = client.auth_test()
        return auth.get("user_id")
    except Exception:
        return None


def _get_bot_team_id(client) -> str | None:
    """Get bot team ID if available."""
    try:
        auth = client.auth_test()
        return auth.get("team_id")
    except Exception:
        return None


def _fetch_message_event(client, channel: str, ts: str) -> dict:
    """Fetch a Slack message object by ts."""
    if not channel or not ts:
        return {}

    try:
        res = client.conversations_replies(channel=channel, ts=ts, limit=200)
        msgs = res.get("messages", []) or []
        for m in msgs:
            if (m.get("ts") or "") == ts:
                event = dict(m)
                event.setdefault("channel", channel)
                return event
    except Exception:
        pass

    try:
        res = client.conversations_history(channel=channel, latest=ts, inclusive=True, limit=10)
        msgs = res.get("messages", []) or []
        for m in msgs:
            if (m.get("ts") or "") == ts:
                event = dict(m)
                event.setdefault("channel", channel)
                return event
    except Exception:
        pass

    text = fetch_message_text(client, channel, ts)
    if text:
        return {"channel": channel, "ts": ts, "text": text}

    return {}


def _build_say(channel: str, client):
    """Create a say-compatible function backed by chat_postMessage."""

    def _say(text: str, **kwargs):
        return client.chat_postMessage(channel=channel, text=text, **kwargs)

    return _say


def _resolve_reaction_thread_ts(client, channel: str, message_ts: str) -> str:
    """Resolve parent thread ts for a reacted message."""
    event = _fetch_message_event(client, channel, message_ts)
    if not event:
        return message_ts

    return event.get("thread_ts") or event.get("ts") or message_ts


def _build_app_mention_request(event: dict, *, client, logger) -> LLMRequestContext | None:
    """Build common request context for app mention handling."""
    channel = event.get("channel")
    event_ts = event.get("ts")
    if not channel or not event_ts:
        return None

    text = event.get("text", "")
    cleaned = " ".join([token for token in text.split() if not token.startswith("<@")]).strip()
    is_only_arxiv = is_only_arxiv_links(cleaned)
    thread_ts = event.get("thread_ts") or event_ts

    thread_ctx = ""
    thread_msgs = []
    try:
        thread_msgs = fetch_thread_messages(client, channel, thread_ts)
        if needs_thread_compression(thread_msgs):
            _set_loading_status(client, channel=channel, thread_ts=thread_ts, status="Summarizing thread...")
        thread_ctx = build_thread_context(thread_msgs)
    except Exception as e:
        logger.exception("failed to fetch thread messages: %s", e)

    try:
        arxiv_ctx = build_arxiv_context(thread_ctx or cleaned, add_abstract=is_only_arxiv)
    except ArxivRateLimitError:
        raise
    except Exception:
        arxiv_ctx = ""

    cleaned = apply_default_user_message(cleaned)
    images = prepare_image_payload(thread_msgs) if thread_msgs else []
    system_prompt, user_prompt = build_llm_prompt_parts(
        system_preamble=APP_MENTION_SYSTEM,
        user_message=cleaned,
        arxiv_ctx=arxiv_ctx,
        thread_ctx=thread_ctx,
        has_images=bool(images),
    )

    return LLMRequestContext(
        kind="app_mention",
        channel=channel,
        user=event.get("user"),
        source_ts=event_ts,
        reply_thread_ts=thread_ts,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images=images,
        reply_broadcast=is_only_arxiv,
    )


def _build_dm_request(event: dict, *, client, logger) -> LLMRequestContext | None:
    """Build common request context for DM handling."""
    if is_bot_event(event):
        return None

    channel = event.get("channel")
    text = (event.get("text") or "").strip()
    has_images = message_has_image_files(event)
    if not channel or (not text and not has_images):
        return None

    is_only_arxiv = is_only_arxiv_links(text)
    thread_ts = event.get("thread_ts")
    event_ts = event.get("ts")
    is_thread_reply = bool(thread_ts and event_ts and thread_ts != event_ts)
    bot_user_id = _get_bot_user_id(client)

    if is_thread_reply:
        try:
            msgs = fetch_thread_messages(client, channel, thread_ts)
        except Exception as e:
            logger.exception("failed to fetch thread messages: %s", e)
            msgs = []

        if needs_thread_compression(msgs):
            _set_loading_status(client, channel=channel, thread_ts=thread_ts, status="Summarizing thread...")
        thread_ctx = build_thread_context(msgs, bot_user_id=bot_user_id)
        if msgs:
            images = prepare_image_payload(msgs)
        elif has_images:
            images = prepare_image_payload([event])
        else:
            images = []

        arxiv_ctx = build_arxiv_context(thread_ctx, add_abstract=is_only_arxiv)
        user_text = apply_default_user_message(strip_mentions(text))
        system_prompt, user_prompt = build_llm_prompt_parts(
            system_preamble=APP_MENTION_SYSTEM,
            user_message=user_text,
            arxiv_ctx=arxiv_ctx,
            thread_ctx=thread_ctx,
            has_images=bool(images),
        )

        return LLMRequestContext(
            kind="dm_thread",
            channel=channel,
            user=event.get("user"),
            source_ts=event_ts,
            reply_thread_ts=thread_ts,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=images,
            reply_broadcast=False,
            mirror_to_channel=False,
        )

    arxiv_ctx = build_arxiv_context(text, add_abstract=is_only_arxiv) if text else ""
    user_text = apply_default_user_message(text)
    images = prepare_image_payload([event]) if has_images else []
    system_prompt, user_prompt = build_llm_prompt_parts(
        system_preamble=APP_MENTION_SYSTEM,
        user_message=user_text,
        arxiv_ctx=arxiv_ctx,
        has_images=bool(images),
    )

    return LLMRequestContext(
        kind="dm",
        channel=channel,
        user=event.get("user"),
        source_ts=event_ts,
        reply_thread_ts=event_ts,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images=images,
        reply_broadcast=False,
        mirror_to_channel=False,
    )


def _build_channel_request(event: dict) -> LLMRequestContext | None:
    """Build common request context for arXiv auto-summary handling."""
    if is_bot_event(event):
        return None
    if not _should_auto_summarize_arxiv_message(event):
        return None

    channel = event.get("channel")
    source_ts = event.get("ts")
    text = (event.get("text") or "").strip()
    if not channel or not source_ts or not text:
        return None

    arxiv_ctx = build_arxiv_context(text, add_abstract=True)
    if not arxiv_ctx:
        return None

    system_prompt, user_prompt = build_llm_prompt_parts(
        system_preamble=APP_MENTION_SYSTEM,
        user_message=apply_default_user_message(text),
        arxiv_ctx=arxiv_ctx,
    )

    return LLMRequestContext(
        kind="arxiv_auto",
        channel=channel,
        user=event.get("user"),
        source_ts=source_ts,
        reply_thread_ts=source_ts,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        reply_broadcast=is_only_arxiv_links(text),
    )


def _build_request_context(kind: str, event: dict, *, client, logger) -> LLMRequestContext | None:
    """Resolve one event into a common request context."""
    if kind == "app_mention":
        return _build_app_mention_request(event, client=client, logger=logger)
    if kind in {"dm", "dm_thread"}:
        return _build_dm_request(event, client=client, logger=logger)
    if kind == "arxiv_auto":
        return _build_channel_request(event)
    logger.warning("unknown request kind: %s", kind)
    return None


def _build_retry_payload_from_context(ctx: LLMRequestContext) -> dict:
    """Build retry payload from a resolved request context."""
    return _build_retry_payload(
        ctx.kind,
        channel=ctx.channel,
        user=ctx.user,
        source_ts=ctx.source_ts,
        thread_ts=ctx.reply_thread_ts,
    )

def _set_loading_status(client, channel: str, thread_ts: str | None, status: str) -> None:
    """Set or clear Slack AI loading status."""
    if not channel or not thread_ts:
        return

    try:
        client.assistant_threads_setStatus(
            channel_id=channel,
            thread_ts=thread_ts,
            status=status,
            loading_messages=[
                "Checking context...",
                "Retrieving information...",
                "Processing content...",
                "Analyzing data...",
                "Gathering insights...",
                "Organizing thoughts...",
                "Evaluating information...",
                "Connecting concepts...",
                "Synthesizing information...",
                "Creating response...",
            ] if status else None,
        )
    except Exception:
        # status表示に失敗しても本体処理は続行
        pass


def _execute_request(ctx: LLMRequestContext, *, say, client, logger) -> None:
    """Run LLM request and handle reply / timeout posting."""
    status_thread_ts = ctx.reply_thread_ts or ctx.source_ts
    reply_stream: _SlackReplyStream | None = None

    # 開始時に loading state を出す
    _set_loading_status(
        client,
        channel=ctx.channel,
        thread_ts=status_thread_ts,
        status="Thinking...",
    )

    try:
        async def _stream_reply() -> str:
            nonlocal reply_stream
            collected_chunks: list[str] = []
            recipient_team_id = _get_bot_team_id(client)

            async for chunk in ask_ollama_stream(
                ctx.system_prompt,
                ctx.user_prompt,
                images=ctx.images,
            ):
                collected_chunks.append(chunk)

                if reply_stream is None:
                    reply_stream = _SlackReplyStream(
                        client,
                        channel=ctx.channel,
                        thread_ts=ctx.reply_thread_ts,
                        initial_text=chunk,
                        recipient_user_id=ctx.user,
                        recipient_team_id=recipient_team_id,
                        reply_broadcast=ctx.reply_broadcast,
                    )
                else:
                    reply_stream.append(chunk)

            return "".join(collected_chunks) or "no result"

        reply = asyncio.run(
            asyncio.wait_for(
                _stream_reply(),
                timeout=900,
            )
        )
    except LLMTimeoutError as e:
        logger.warning("LLM timeout in %s: %s", ctx.kind, e)

        # タイムアウト時は明示的に消す
        _set_loading_status(
            client,
            channel=ctx.channel,
            thread_ts=status_thread_ts,
            status="",
        )

        send_timeout_message(
            client,
            ctx.channel,
            ctx.user,
            logger,
            retry_payload=_build_retry_payload_from_context(ctx),
        )
        return
    except asyncio.TimeoutError as e:
        logger.warning("LLM timeout in %s: %s", ctx.kind, e)

        if reply_stream is not None:
            try:
                reply_stream.stop()
            except Exception:
                pass

        _set_loading_status(
            client,
            channel=ctx.channel,
            thread_ts=status_thread_ts,
            status="",
        )

        send_timeout_message(
            client,
            ctx.channel,
            ctx.user,
            logger,
            retry_payload=_build_retry_payload_from_context(ctx),
        )
        return
    except Exception as e:
        logger.exception("failed to process %s: %s", ctx.kind, e)

        if reply_stream is not None:
            try:
                reply_stream.stop()
            except Exception:
                pass

        # 例外時も明示的に消す
        _set_loading_status(
            client,
            channel=ctx.channel,
            thread_ts=status_thread_ts,
            status="",
        )
        return

    post_kwargs = {}
    if ctx.reply_thread_ts:
        post_kwargs["thread_ts"] = ctx.reply_thread_ts
    if ctx.reply_broadcast:
        post_kwargs["reply_broadcast"] = True

    def _mirror_reply_if_needed(text: str) -> None:
        if not ctx.mirror_to_channel:
            return
        client.chat_postMessage(channel=ctx.channel, text=text)

    try:
        if reply_stream is None:
            say(reply, **post_kwargs)
        else:
            reply_stream.stop()
        _mirror_reply_if_needed(reply)
        # 通常は返信投稿で自動クリアされる
    except Exception as e:
        logger.exception("failed to post %s reply: %s", ctx.kind, e)

        # 投稿失敗時だけ明示的に消す
        _set_loading_status(
            client,
            channel=ctx.channel,
            thread_ts=status_thread_ts,
            status="",
        )


def _process_request(kind: str, event: dict, *, say, client, logger) -> None:
    """Resolve and execute one request."""
    try:
        ctx = _build_request_context(kind, event, client=client, logger=logger)
    except ArxivRateLimitError as e:
        logger.warning("arXiv API rate limited while building %s context: %s", kind, e)
        retry_payload = _build_retry_payload_from_event(kind, event)
        _set_loading_status(
            client,
            channel=event.get("channel"),
            thread_ts=retry_payload.get("thread_ts") or event.get("ts"),
            status="",
        )
        _send_arxiv_temporary_error_message(
            client,
            channel=event.get("channel"),
            user=event.get("user"),
            logger=logger,
            retry_payload=retry_payload,
        )
        return
    if ctx is None:
        return
    _execute_request(ctx, say=say, client=client, logger=logger)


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

    thread_ts = _resolve_reaction_thread_ts(client, channel, ts)
    reactor_user = event.get("user")
    recipient_team_id = _get_bot_team_id(client)

    # Show loading status
    _set_loading_status(client, channel=channel, thread_ts=thread_ts, status="Thinking...")

    try:
        # Fetch the message that received the reaction
        message_event = _fetch_message_event(client, channel, ts)
        text = (message_event.get("text") or "").strip()

        # Fallback to original_message if needed
        if not text:
            original_message = event.get("message", {}) or {}
            text = (original_message.get("text") or "").strip()

        text = strip_mentions(text)
        if not text:
            _set_loading_status(client, channel=channel, thread_ts=thread_ts, status="")
            return

        reply_prefix = f":flag-{cc}: ({target_language})\n"
        reply_suffix = f"\n\n_(auto-translation by {OLLAMA_TRANSLATION_MODEL})_"
        reply_stream = None
        translated_chunks: list[str] = []

        for chunk in translate_with_ollama_stream(text, target_language):
            translated_chunks.append(chunk)

            if reply_stream is None:
                reply_stream = _SlackReplyStream(
                    client,
                    channel=channel,
                    thread_ts=thread_ts,
                    initial_text=f"{reply_prefix}{chunk}",
                    recipient_user_id=reactor_user,
                    recipient_team_id=recipient_team_id,
                    reply_broadcast=False,
                )
            else:
                reply_stream.append(chunk)

        if reply_stream is None:
            translated = translate_with_ollama(text, target_language)
            client.chat_postMessage(
                channel=channel,
                thread_ts=thread_ts,
                text=f"{reply_prefix}{translated}{reply_suffix}",
            )
        else:
            reply_stream.append(reply_suffix)
            reply_stream.stop()
    except Exception as e:
        logger.exception("failed to process reaction translation: %s", e)
        _set_loading_status(client, channel=channel, thread_ts=thread_ts, status="")
        return
    finally:
        # Clear loading status after completion
        _set_loading_status(client, channel=channel, thread_ts=thread_ts, status="")


@app.event("app_mention")
def on_mention(body, say, client, logger):
    """Handle app mentions in channels and threads."""
    event = body.get("event", {}) or {}
    _process_request("app_mention", event, say=say, client=client, logger=logger)


def _handle_dm_message(event: dict, *, say, client, logger) -> None:
    """Handle DM messages."""
    dm_kind = "dm_thread" if (event.get("thread_ts") and event.get("thread_ts") != event.get("ts")) else "dm"
    _process_request(dm_kind, event, say=say, client=client, logger=logger)


def _handle_channel_message(event: dict, *, client, logger) -> None:
    """Handle channel messages (auto-summarize arXiv links)."""
    channel = event.get("channel")
    if not channel:
        return
    _process_request("arxiv_auto", event, say=_build_say(channel, client), client=client, logger=logger)


def _retry_using_existing_handler(payload: dict, *, client, logger) -> None:
    """Retry by rebuilding a fresh event and using the common request path."""
    kind = payload.get("kind")
    channel = payload.get("channel")
    source_ts = payload.get("source_ts")
    user = payload.get("user")
    thread_ts = payload.get("thread_ts")

    if not channel or not source_ts:
        return

    event = _fetch_message_event(client, channel, source_ts)
    if not event:
        return

    event["channel"] = channel
    event["ts"] = source_ts
    if user:
        event["user"] = user

    if kind in {"app_mention", "dm_thread"} and thread_ts:
        event["thread_ts"] = thread_ts
    if kind in {"dm", "arxiv_auto"}:
        event.pop("thread_ts", None)

    _process_request(kind, event, say=_build_say(channel, client), client=client, logger=logger)


@app.action("retry_llm_response")
def on_retry_llm_response(ack, body, client, logger):
    """Retry LLM response when user clicks retry button."""
    ack()

    actions = body.get("actions") or []
    if not actions:
        return

    value = actions[0].get("value")
    if not value:
        return

    try:
        payload = json.loads(value)
    except Exception as e:
        logger.exception("failed to parse retry payload: %s", e)
        return

    clicked_user = (body.get("user") or {}).get("id")
    if payload.get("user") and clicked_user != payload.get("user"):
        return

    _delete_ephemeral_retry_message(client, body, logger)
    _retry_using_existing_handler(payload, client=client, logger=logger)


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
