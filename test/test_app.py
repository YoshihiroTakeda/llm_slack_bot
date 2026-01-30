"""Tests for app module (main event handlers)."""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import os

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
        event = {
            "channel": "C123456",
            "text": "Check this paper: https://arxiv.org/abs/2410.10169",
        }

        result = _should_auto_summarize_arxiv_message(event)
        assert result is False


class TestReactionAddedHandler:
    """Test reaction_added event handler."""

    @patch('app.ask_ollama')
    @patch('app.translate_with_ollama')
    @patch('app.fetch_message_text')
    @patch('app.strip_mentions')
    def test_on_reaction_added_with_valid_flag(
        self, mock_strip, mock_fetch, mock_translate, mock_ask
    ):
        """Test translation on flag emoji reaction."""
        mock_fetch.return_value = "Hello world"
        mock_strip.return_value = "Hello world"
        mock_translate.return_value = "こんにちは 世界"

        mock_client = Mock()
        event = {
            "reaction": "flag-jp",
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

        # Verify translation was called
        mock_translate.assert_called_once()
        # Verify message was posted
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

    @patch('app.ask_ollama')
    @patch('app.build_llm_prompt_parts')
    @patch('app.build_arxiv_context')
    @patch('app.fetch_thread_messages')
    def test_on_mention_simple(
        self, mock_fetch_thread, mock_arxiv, mock_prompt, mock_ask
    ):
        """Test simple mention handling."""
        mock_fetch_thread.return_value = []
        mock_arxiv.return_value = ""
        mock_prompt.return_value = ("system", "user")
        mock_ask.return_value = "Response"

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

        # Verify response was posted
        mock_say.assert_called_once()

    @patch('app.ask_ollama')
    @patch('app.build_llm_prompt_parts')
    def test_on_mention_with_thread(self, mock_prompt, mock_ask):
        """Test mention in thread."""
        mock_prompt.return_value = ("system", "user")
        mock_ask.return_value = "Response"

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

        mock_say.assert_called_once()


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

    @patch('app.ask_ollama')
    @patch('app.build_llm_prompt_parts')
    def test_handle_dm_simple(self, mock_prompt, mock_ask):
        """Test simple DM handling."""
        mock_prompt.return_value = ("system", "user")
        mock_ask.return_value = "Response"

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

        mock_say.assert_called_once()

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


class TestChannelMessageHandler:
    """Test channel message handling."""

    @patch('app.ask_ollama')
    @patch('app.build_arxiv_context')
    @patch('app._should_auto_summarize_arxiv_message', return_value=True)
    def test_handle_channel_arxiv_summary(
        self, mock_should_summarize, mock_arxiv, mock_ask
    ):
        """Test arXiv auto-summary in channel."""
        mock_arxiv.return_value = "[arXiv:2410.10169]\nTitle: Test"
        mock_ask.return_value = "Summary of paper"

        mock_client = Mock()
        event = {
            "channel": "C123456",
            "ts": "1234567890.000100",
            "text": "https://arxiv.org/abs/2410.10169",
        }

        from app import _handle_channel_message

        with patch('app.is_bot_event', return_value=False):
            _handle_channel_message(event, client=mock_client, logger=Mock())

        mock_client.chat_postMessage.assert_called_once()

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
