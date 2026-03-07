"""Tests for message_utils module."""

import pytest
from unittest.mock import Mock, patch

from src.utils.message_utils import (
    strip_mentions,
    translate_with_ollama,
    translate_with_ollama_stream,
    fetch_message_text,
    fetch_thread_messages,
    apply_default_user_message,
    is_bot_event,
)


class TestStripMentions:
    """Test mention stripping functionality."""

    def test_strip_mentions_removes_single_mention(self):
        """Test stripping single mention."""
        text = "<@U123ABC> hello world"
        result = strip_mentions(text)
        assert result == "hello world"

    def test_strip_mentions_removes_multiple_mentions(self):
        """Test stripping multiple mentions."""
        text = "<@U123> hello <@U456> world"
        result = strip_mentions(text)
        # Check that mentions are removed and key text remains
        assert "hello" in result
        assert "world" in result
        assert "<@" not in result

    def test_strip_mentions_preserves_non_mention_text(self):
        """Test that non-mention text is preserved."""
        text = "hello world"
        result = strip_mentions(text)
        assert result == "hello world"

    def test_strip_mentions_handles_empty_string(self):
        """Test handling of empty string."""
        result = strip_mentions("")
        assert result == ""

    def test_strip_mentions_handles_only_mention(self):
        """Test handling of string with only mention."""
        text = "<@U123ABC>"
        result = strip_mentions(text)
        assert result == ""

    def test_strip_mentions_preserves_url_format(self):
        """Test that URLs are not affected."""
        text = "check <@U123> https://example.com"
        result = strip_mentions(text)
        assert "https://example.com" in result


class TestApplyDefaultUserMessage:
    """Test default message application."""

    def test_apply_default_empty_string(self):
        """Test default message for empty string."""
        result = apply_default_user_message("")
        assert result == "こんにちは"

    def test_apply_default_non_empty_text(self):
        """Test that non-empty text is returned as-is."""
        text = "hello world"
        result = apply_default_user_message(text)
        assert result == "hello world"

    def test_apply_default_with_arxiv_link(self):
        """Test that arXiv-only text gets summary instruction."""
        text = "https://arxiv.org/abs/2410.10169"
        result = apply_default_user_message(text)
        assert "論文" in result or "要点" in result or "背景" in result


class TestIsBotEvent:
    """Test bot event detection."""

    def test_is_bot_event_detects_bot_id(self):
        """Test detection of bot_id field."""
        event = {"bot_id": "B123456"}
        assert is_bot_event(event) is True

    def test_is_bot_event_detects_bot_message_subtype(self):
        """Test detection of bot_message subtype."""
        event = {"subtype": "bot_message"}
        assert is_bot_event(event) is True

    def test_is_bot_event_returns_false_for_user_message(self):
        """Test that user messages are not detected as bot."""
        event = {"user": "U123456", "text": "hello"}
        assert is_bot_event(event) is False

    def test_is_bot_event_handles_empty_event(self):
        """Test handling of empty event."""
        assert is_bot_event({}) is False

    def test_is_bot_event_handles_none_values(self):
        """Test handling of None values."""
        event = {"bot_id": None, "subtype": None}
        assert is_bot_event(event) is False


class TestFetchMessageText:
    """Test message text fetching."""

    @patch('src.utils.message_utils.requests')
    def test_fetch_message_text_from_thread(self, mock_requests):
        """Test fetching message from thread replies."""
        mock_client = Mock()
        mock_client.conversations_replies.return_value = {
            "messages": [
                {"ts": "1234567890.000100", "text": "first message"},
                {"ts": "1234567890.000200", "text": "target message"},
                {"ts": "1234567890.000300", "text": "last message"},
            ]
        }

        result = fetch_message_text(mock_client, "C123456", "1234567890.000200")
        assert result == "target message"

    @patch('src.utils.message_utils.requests')
    def test_fetch_message_text_from_history(self, mock_requests):
        """Test fetching message from channel history."""
        mock_client = Mock()
        mock_client.conversations_replies.side_effect = Exception("not a thread")
        mock_client.conversations_history.return_value = {
            "messages": [
                {"ts": "1234567890.000100", "text": "old message"},
                {"ts": "1234567890.000200", "text": "target message"},
            ]
        }

        result = fetch_message_text(mock_client, "C123456", "1234567890.000200")
        assert result == "target message"

    @patch('src.utils.message_utils.requests')
    def test_fetch_message_text_not_found(self, mock_requests):
        """Test handling when message is not found."""
        mock_client = Mock()
        mock_client.conversations_replies.side_effect = Exception()
        mock_client.conversations_history.return_value = {"messages": []}

        result = fetch_message_text(mock_client, "C123456", "9999999999.999999")
        assert result == ""


class TestFetchThreadMessages:
    """Test thread message fetching."""

    def test_fetch_thread_messages_sorts_chronologically(self):
        """Test that messages are sorted by timestamp."""
        mock_client = Mock()
        mock_client.conversations_replies.return_value = {
            "messages": [
                {"ts": "1234567890.000300", "text": "last"},
                {"ts": "1234567890.000100", "text": "first"},
                {"ts": "1234567890.000200", "text": "middle"},
            ]
        }

        result = fetch_thread_messages(mock_client, "C123456", "1234567890.000100")
        assert len(result) == 3
        assert result[0]["text"] == "first"
        assert result[1]["text"] == "middle"
        assert result[2]["text"] == "last"

    def test_fetch_thread_messages_respects_limit(self):
        """Test that limit parameter is passed to API."""
        mock_client = Mock()
        mock_client.conversations_replies.return_value = {"messages": []}

        fetch_thread_messages(mock_client, "C123456", "1234567890.000100", limit=30)
        mock_client.conversations_replies.assert_called_once()
        call_args = mock_client.conversations_replies.call_args
        assert call_args[1]["limit"] == 30


class TestTranslateWithOllama:
    """Test translation with Ollama."""

    @patch('src.utils.message_utils.requests.post')
    def test_translate_with_ollama_stream_yields_chunks(self, mock_post):
        """Test that streaming translation yields Ollama chunks."""
        mock_response = Mock()
        mock_response.iter_lines.return_value = [
            '{"response":"これは","done":false}',
            '{"response":"翻訳です","done":false}',
            '{"response":"","done":true}',
        ]
        mock_post.return_value = mock_response

        result = list(translate_with_ollama_stream("Hello world", "Japanese"))

        assert result == ["これは", "翻訳です"]
        mock_post.assert_called_once()
        request_payload = mock_post.call_args.kwargs["json"]
        assert request_payload["stream"] is True
        assert request_payload["temperature"] == 0.1
        assert request_payload["think"] is False

    def test_translate_with_ollama_calls_api(self):
        """Test that translation API is called."""
        with patch(
            'src.utils.message_utils.translate_with_ollama_stream',
            return_value=iter(["これは", "翻訳です"]),
        ):
            result = translate_with_ollama("Hello world", "Japanese")

        assert result == "これは翻訳です"

    def test_translate_with_ollama_handles_empty_response(self):
        """Test handling of empty response."""
        with patch('src.utils.message_utils.translate_with_ollama_stream', return_value=iter([])):
            result = translate_with_ollama("Hello", "Japanese")

        assert result == ""

    def test_translate_with_ollama_raises_on_error(self):
        """Test that exceptions are raised on API error."""
        with patch('src.utils.message_utils.translate_with_ollama_stream', side_effect=Exception("API Error")):
            with pytest.raises(Exception):
                translate_with_ollama("Hello", "Japanese")
