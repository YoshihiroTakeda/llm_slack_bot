"""Tests for app module (main event handlers)."""

import importlib
import os
import sys
from unittest.mock import MagicMock, Mock, patch

import pytest

# Skip all app.py tests if Slack tokens not available and app can't initialize
pytestmark = pytest.mark.skipif(
    not os.environ.get("SLACK_BOT_TOKEN"),
    reason="Slack tokens not configured - skipping app tests"
)


class TestIsTargetArxivSummaryChannel:
    """Test channel targeting for arXiv auto-summary."""

    @patch('app.ARXIV_SUMMARY_CHANNELS', {'C123456', 'C789012'})
    def test_is_target_channel_in_set(self):
        """Test detection of channel in summary set."""
        # Import after patch
        from app import _is_target_arxiv_summary_channel
        assert _is_target_arxiv_summary_channel("C123456") is True
        assert _is_target_arxiv_summary_channel("C789012") is True

    @patch('app.ARXIV_SUMMARY_CHANNELS', {'C123456'})
    def test_is_target_channel_not_in_set(self):
        """Test non-target channel."""
        from app import _is_target_arxiv_summary_channel
        assert _is_target_arxiv_summary_channel("C999999") is False

    @patch('app.ARXIV_SUMMARY_CHANNELS', set())
    def test_is_target_channel_empty_set(self):
        """Test with empty channel set."""
        from app import _is_target_arxiv_summary_channel
        assert _is_target_arxiv_summary_channel("C123456") is False

    def test_is_target_channel_none(self):
        """Test with None channel."""
        from app import _is_target_arxiv_summary_channel
        assert _is_target_arxiv_summary_channel(None) is False

    def test_is_target_channel_empty_string(self):
        """Test with empty string."""
        from app import _is_target_arxiv_summary_channel
        assert _is_target_arxiv_summary_channel("") is False


class TestShouldAutoSummarizeArxivMessage:
    """Test arXiv auto-summary trigger conditions."""

    @patch('app._is_target_arxiv_summary_channel', return_value=True)
    @patch('app.is_only_arxiv_links', return_value=True)
    def test_should_auto_summarize_arxiv_only_message(self, mock_is_only, mock_is_target):
        """Test with arXiv-only message in target channel."""
        from app import _should_auto_summarize_arxiv_message

        event = {
            "channel": "C123456",
            "text": "https://arxiv.org/abs/2410.10169",
        }

        result = _should_auto_summarize_arxiv_message(event)
        assert result is True

    @patch('app._is_target_arxiv_summary_channel', return_value=False)
    @patch('app.is_only_arxiv_links', return_value=True)
    def test_should_not_summarize_wrong_channel(self, mock_is_only, mock_is_target):
        """Test that non-target channel is skipped."""
        from app import _should_auto_summarize_arxiv_message

        event = {
            "channel": "C999999",
            "text": "https://arxiv.org/abs/2410.10169",
        }

        result = _should_auto_summarize_arxiv_message(event)
        assert result is False

    @patch('app._is_target_arxiv_summary_channel', return_value=True)
    @patch('app.is_bot_event', return_value=True)
    @patch('app.is_only_arxiv_links', return_value=True)
    def test_should_not_summarize_bot_message(self, mock_is_only, mock_is_bot, mock_is_target):
        """Test that bot messages are skipped."""
        from app import _should_auto_summarize_arxiv_message

        event = {
            "channel": "C123456",
            "text": "https://arxiv.org/abs/2410.10169",
            "bot_id": "B123456",
        }

        result = _should_auto_summarize_arxiv_message(event)
        assert result is False

    @patch('app._is_target_arxiv_summary_channel', return_value=True)
    @patch('app.is_only_arxiv_links', return_value=True)
    def test_should_not_summarize_empty_text(self, mock_is_only, mock_is_target):
        """Test that empty text is skipped."""
        from app import _should_auto_summarize_arxiv_message

        event = {
            "channel": "C123456",
            "text": "",
        }

        result = _should_auto_summarize_arxiv_message(event)
        assert result is False

    @patch('app._is_target_arxiv_summary_channel', return_value=True)
    @patch('app.is_only_arxiv_links', return_value=False)
    def test_should_not_summarize_mixed_content(self, mock_is_only, mock_is_target):
        """Test that mixed content is skipped."""
        from app import _should_auto_summarize_arxiv_message

        event = {
            "channel": "C123456",
            "text": "Check this paper: https://arxiv.org/abs/2410.10169",
        }

        result = _should_auto_summarize_arxiv_message(event)
        assert result is False


class TestReactionAddedHandler:
    """Test reaction_added event handler."""

    @patch('app.translate_with_ollama_stream')
    @patch('app.fetch_message_text')
    @patch('app.strip_mentions')
    def test_on_reaction_added_with_valid_flag(
        self, mock_strip, mock_fetch, mock_translate_stream
    ):
        """Test translation on flag emoji reaction."""
        mock_fetch.return_value = "Hello world"
        mock_strip.return_value = "Hello world"
        mock_translate_stream.return_value = iter(["こんにちは", " 世界"])

        mock_client = Mock()
        mock_client.chat_postMessage.return_value = {"ts": "111.222"}
        event = {
            "reaction": "flag-jp",
            "user": "U999",
            "item": {
                "type": "message",
                "channel": "C123456",
                "ts": "1234567890.000100",
            },
        }
        body = {"event": event}

        # Import and call handler
        from app import on_reaction_added

        on_reaction_added(body, mock_client, Mock())

        mock_translate_stream.assert_called_once()
        mock_client.chat_postMessage.assert_called_once()
        mock_client.chat_update.assert_called()

    @patch('app.translate_with_ollama_stream')
    @patch('app.fetch_message_text')
    @patch('app.strip_mentions')
    def test_on_reaction_added_falls_back_when_stream_empty(
        self, mock_strip, mock_fetch, mock_translate_stream
    ):
        """Test fallback one-shot post when no stream chunks are emitted."""
        mock_fetch.return_value = "Hello world"
        mock_strip.return_value = "Hello world"
        mock_translate_stream.return_value = iter([])

        mock_client = Mock()
        event = {
            "reaction": "flag-jp",
            "user": "U999",
            "item": {
                "type": "message",
                "channel": "C123456",
                "ts": "1234567890.000100",
            },
        }
        body = {"event": event}

        from app import on_reaction_added

        with patch('app.translate_with_ollama', return_value='こんにちは 世界') as mock_translate:
            on_reaction_added(body, mock_client, Mock())

        mock_translate.assert_called_once()
        mock_client.chat_postMessage.assert_called_once()

    @patch('app.fetch_message_text')
    def test_on_reaction_added_invalid_flag(self, mock_fetch):
        """Test that invalid flag is ignored."""
        mock_client = Mock()
        event = {
            "reaction": "heart",  # Not a flag
            "item": {
                "type": "message",
                "channel": "C123456",
                "ts": "1234567890.000100",
            },
        }
        body = {"event": event}

        from app import on_reaction_added

        on_reaction_added(body, mock_client, Mock())

        # Should not process
        mock_fetch.assert_not_called()
        mock_client.chat_postMessage.assert_not_called()

    @patch('app.fetch_message_text')
    def test_on_reaction_added_non_message_item(self, mock_fetch):
        """Test that non-message items are skipped."""
        mock_client = Mock()
        event = {
            "reaction": "flag-jp",
            "item": {
                "type": "file",  # Not a message
                "channel": "C123456",
                "ts": "1234567890.000100",
            },
        }
        body = {"event": event}

        from app import on_reaction_added

        on_reaction_added(body, mock_client, Mock())

        mock_fetch.assert_not_called()


class TestAppMentionHandler:
    """Test app_mention event handler."""

    def test_build_app_mention_request_sets_reply_broadcast_for_arxiv_only(self):
        from app import _build_app_mention_request

        client = Mock()
        logger = Mock()
        event = {
            "text": "<@U999> https://arxiv.org/abs/2410.10169",
            "channel": "C123456",
            "ts": "1234567890.000100",
            "user": "U123",
        }

        with patch('app.fetch_thread_messages', return_value=[]), \
             patch('app.is_only_arxiv_links', return_value=True), \
             patch('app.build_arxiv_context', return_value='ctx'), \
             patch('app.apply_default_user_message', return_value='summary prompt'), \
             patch('app.build_llm_prompt_parts', return_value=('system', 'user')):
            ctx = _build_app_mention_request(event, client=client, logger=logger)

        assert ctx is not None
        assert ctx.reply_broadcast is True

    def test_build_app_mention_request_disables_reply_broadcast_for_normal_text(self):
        from app import _build_app_mention_request

        client = Mock()
        logger = Mock()
        event = {
            "text": "<@U999> Explain this paper",
            "channel": "C123456",
            "ts": "1234567890.000100",
            "user": "U123",
        }

        with patch('app.fetch_thread_messages', return_value=[]), \
             patch('app.is_only_arxiv_links', return_value=False), \
             patch('app.build_arxiv_context', return_value=''), \
             patch('app.apply_default_user_message', return_value='Explain this paper'), \
             patch('app.build_llm_prompt_parts', return_value=('system', 'user')):
            ctx = _build_app_mention_request(event, client=client, logger=logger)

        assert ctx is not None
        assert ctx.reply_broadcast is False

    @patch('app._execute_request')
    @patch('app.build_llm_prompt_parts')
    @patch('app.build_arxiv_context')
    @patch('app.fetch_thread_messages')
    def test_on_mention_simple(
        self, mock_fetch_thread, mock_arxiv, mock_prompt, mock_execute
    ):
        """Test simple mention handling."""
        mock_fetch_thread.return_value = []
        mock_arxiv.return_value = ""
        mock_prompt.return_value = ("system", "user")

        mock_say = Mock()
        mock_client = Mock()
        event = {
            "text": "<@U123456> What is AI?",
            "channel": "C123456",
            "ts": "1234567890.000100",
        }
        body = {"event": event}

        from app import on_mention

        on_mention(body, mock_say, mock_client, Mock())

        mock_execute.assert_called_once()

    @patch('app._execute_request')
    @patch('app.build_llm_prompt_parts')
    def test_on_mention_with_thread(self, mock_prompt, mock_execute):
        """Test mention in thread."""
        mock_prompt.return_value = ("system", "user")

        mock_say = Mock()
        mock_client = Mock()
        mock_client.auth_test.return_value = {"user_id": "U999"}

        event = {
            "text": "<@U123456> What about this?",
            "channel": "C123456",
            "ts": "1234567890.000200",
            "thread_ts": "1234567890.000100",
        }
        body = {"event": event}

        from app import on_mention

        with patch('app.fetch_thread_messages') as mock_fetch:
            mock_fetch.return_value = []
            with patch('app.build_arxiv_context') as mock_arxiv:
                mock_arxiv.return_value = ""
                on_mention(body, mock_say, mock_client, Mock())

        mock_execute.assert_called_once()


class TestMessageHandler:
    """Test message event handler."""

    @patch('app._handle_dm_message')
    def test_on_message_dm(self, mock_dm_handler):
        """Test routing to DM handler."""
        event = {
            "channel_type": "im",
            "type": "message",
            "text": "Hello",
        }
        body = {"event": event}

        from app import on_message

        on_message(body, Mock(), Mock(), Mock())

        mock_dm_handler.assert_called_once()

    @patch('app._handle_channel_message')
    def test_on_message_channel(self, mock_channel_handler):
        """Test routing to channel handler."""
        event = {
            "channel_type": "channel",
            "type": "message",
            "text": "https://arxiv.org/abs/2410.10169",
            "channel": "C123456",
        }
        body = {"event": event}

        from app import on_message

        on_message(body, Mock(), Mock(), Mock())

        mock_channel_handler.assert_called_once()


class TestDmMessageHandler:
    """Test DM message handling."""

    @patch('app._execute_request')
    @patch('app.build_llm_prompt_parts')
    def test_handle_dm_simple(self, mock_prompt, mock_execute):
        """Test simple DM handling."""
        mock_prompt.return_value = ("system", "user")

        mock_say = Mock()
        mock_client = Mock()
        mock_client.auth_test.return_value = {"user_id": "U123"}
        event = {
            "channel": "D123456",
            "text": "Hello bot",
        }

        from app import _handle_dm_message

        with patch('app.message_has_image_files', return_value=False):
            with patch('app.is_only_arxiv_links', return_value=False):
                with patch('app.build_arxiv_context', return_value=""):
                    _handle_dm_message(event, say=mock_say, client=mock_client, logger=Mock())

        mock_execute.assert_called_once()

    def test_handle_dm_bot_message_ignored(self):
        """Test that bot messages are ignored in DM."""
        mock_say = Mock()
        mock_client = Mock()
        event = {
            "channel": "D123456",
            "text": "Hello",
            "bot_id": "B123456",
        }

        from app import _handle_dm_message

        with patch('app.is_bot_event', return_value=True):
            _handle_dm_message(event, say=mock_say, client=mock_client, logger=Mock())

        mock_say.assert_not_called()

    def test_build_dm_request_replies_to_original_message_for_arxiv_only(self):
        from app import _build_dm_request

        client = Mock()
        client.auth_test.return_value = {"user_id": "U123"}
        logger = Mock()
        event = {
            "channel": "D123456",
            "text": "https://arxiv.org/abs/2410.10169",
            "ts": "1234567890.000100",
            "user": "U123",
        }

        with patch('app.is_bot_event', return_value=False), \
             patch('app.message_has_image_files', return_value=False), \
             patch('app.is_only_arxiv_links', return_value=True), \
             patch('app.build_arxiv_context', return_value='ctx'), \
             patch('app.build_llm_prompt_parts', return_value=('system', 'user')):
            ctx = _build_dm_request(event, client=client, logger=logger)

        assert ctx is not None
        assert ctx.reply_broadcast is False
        assert ctx.reply_thread_ts == "1234567890.000100"
        assert ctx.mirror_to_channel is False

    def test_build_dm_request_disables_top_level_mirror_for_normal_text(self):
        from app import _build_dm_request

        client = Mock()
        client.auth_test.return_value = {"user_id": "U123"}
        logger = Mock()
        event = {
            "channel": "D123456",
            "text": "Explain this paper",
            "ts": "1234567890.000100",
            "user": "U123",
        }

        with patch('app.is_bot_event', return_value=False), \
             patch('app.message_has_image_files', return_value=False), \
             patch('app.is_only_arxiv_links', return_value=False), \
             patch('app.build_arxiv_context', return_value=''), \
             patch('app.build_llm_prompt_parts', return_value=('system', 'user')):
            ctx = _build_dm_request(event, client=client, logger=logger)

        assert ctx is not None
        assert ctx.reply_broadcast is False
        assert ctx.mirror_to_channel is False
        assert ctx.reply_thread_ts == "1234567890.000100"


class TestChannelMessageHandler:
    """Test channel message handling."""

    @patch('app._execute_request')
    @patch('app.build_arxiv_context')
    @patch('app._should_auto_summarize_arxiv_message', return_value=True)
    def test_handle_channel_arxiv_summary(
        self, mock_should_summarize, mock_arxiv, mock_execute
    ):
        """Test arXiv auto-summary in channel."""
        mock_arxiv.return_value = "[arXiv:2410.10169]\nTitle: Test"

        mock_client = Mock()
        event = {
            "channel": "C123456",
            "ts": "1234567890.000100",
            "text": "https://arxiv.org/abs/2410.10169",
        }

        from app import _handle_channel_message

        with patch('app.is_bot_event', return_value=False):
            _handle_channel_message(event, client=mock_client, logger=Mock())

        mock_execute.assert_called_once()

    @patch('app._should_auto_summarize_arxiv_message', return_value=False)
    def test_handle_channel_no_summary(self, mock_should_summarize):
        """Test that non-arXiv messages are skipped."""
        mock_client = Mock()
        event = {
            "channel": "C123456",
            "text": "Regular message",
        }

        from app import _handle_channel_message

        _handle_channel_message(event, client=mock_client, logger=Mock())

        mock_client.chat_postMessage.assert_not_called()


class TestSlackReplyStream:
    """Tests for Slack reply streaming helper."""

    def test_message_update_fallback_posts_then_updates(self):
        from app import _SlackReplyStream

        client = Mock()
        client.chat_postMessage.return_value = {"ts": "111.222"}

        stream = _SlackReplyStream(
            client,
            channel="C123456",
            thread_ts="111.000",
            initial_text="Hello",
            recipient_user_id="U123",
            recipient_team_id="T123",
            reply_broadcast=True,
        )

        stream.append(" world\n")
        stream.stop()

        client.chat_postMessage.assert_called_once()
        client.chat_update.assert_called()
        assert client.chat_postMessage.call_args.kwargs.get("reply_broadcast") is None
        assert client.chat_update.call_args_list[0].kwargs["text"] == "Hello world\n"
        assert "reply_broadcast" not in client.chat_update.call_args_list[0].kwargs
        assert client.chat_update.call_args_list[1].kwargs == {
            "channel": "C123456",
            "ts": "111.222",
            "reply_broadcast": True,
        }

    def test_native_chat_stream_is_used_when_available(self):
        from app import _SlackReplyStream

        client = Mock()
        native_stream = Mock()
        client.chat_stream.return_value = native_stream

        stream = _SlackReplyStream(
            client,
            channel="D123456",
            thread_ts="111.000",
            initial_text="Hello",
            recipient_user_id="U123",
            recipient_team_id=None,
            reply_broadcast=False,
        )

        stream.append(" world")
        stream.stop()

        client.chat_stream.assert_called_once()
        client.chat_postMessage.assert_not_called()
        assert native_stream.append.call_count == 2
        native_stream.stop.assert_called_once()

    def test_message_update_fallback_broadcasts_after_stop(self):
        from app import _SlackReplyStream

        client = Mock()
        client.chat_postMessage.return_value = {"ts": "111.222"}

        stream = _SlackReplyStream(
            client,
            channel="C123456",
            thread_ts="111.000",
            initial_text="Hello",
            recipient_user_id="U123",
            recipient_team_id="T123",
            reply_broadcast=True,
        )

        stream.append(" world")
        stream.stop()

        client.chat_stream.assert_not_called()
        client.chat_postMessage.assert_called_once_with(
            channel="C123456",
            thread_ts="111.000",
            text="Hello",
        )
        assert client.chat_update.call_args_list[-1].kwargs == {
            "channel": "C123456",
            "ts": "111.222",
            "reply_broadcast": True,
        }


class TestExecuteRequest:
    """Tests for the streaming request execution path."""

    def test_execute_request_streams_and_finalizes_without_say(self):
        app_module = importlib.import_module("app")
        ctx = app_module.LLMRequestContext(
            kind="dm",
            channel="D123456",
            user="U123",
            source_ts="111.000",
            reply_thread_ts="111.000",
            system_prompt="system",
            user_prompt="user",
        )

        async def fake_stream(*args, **kwargs):
            for chunk in ["Hello", " world"]:
                yield chunk

        reply_stream = Mock()
        say = Mock()
        client = Mock()
        logger = Mock()

        with patch.object(app_module, "ask_ollama_stream", fake_stream), \
             patch.object(app_module, "_SlackReplyStream", return_value=reply_stream), \
             patch.object(app_module, "_set_loading_status"), \
             patch.object(app_module, "_get_bot_team_id", return_value="T123"):
            app_module._execute_request(ctx, say=say, client=client, logger=logger)

        say.assert_not_called()
        reply_stream.append.assert_called_once_with(" world")
        reply_stream.stop.assert_called_once()

    def test_execute_request_posts_final_reply_when_stream_has_no_chunks(self):
        app_module = importlib.import_module("app")
        ctx = app_module.LLMRequestContext(
            kind="dm",
            channel="D123456",
            user="U123",
            source_ts="111.000",
            reply_thread_ts="111.000",
            system_prompt="system",
            user_prompt="user",
        )

        async def empty_stream(*args, **kwargs):
            if False:
                yield "never"

        say = Mock()
        client = Mock()
        logger = Mock()

        with patch.object(app_module, "ask_ollama_stream", empty_stream), \
             patch.object(app_module, "_set_loading_status"), \
             patch.object(app_module, "_get_bot_team_id", return_value="T123"):
            app_module._execute_request(ctx, say=say, client=client, logger=logger)

        say.assert_called_once_with("no result", thread_ts="111.000")

