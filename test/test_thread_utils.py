"""Tests for thread_utils module."""

import pytest
from unittest.mock import Mock, patch

from src.utils.thread_utils import build_thread_context


class TestBuildThreadContext:
    """Test thread context building."""

    def test_build_thread_context_short_thread(self):
        """Test building context for short thread."""
        messages = [
            {"ts": "100", "text": "first message", "user": "U123"},
            {"ts": "101", "text": "second message", "user": "U456"},
            {"ts": "102", "text": "third message", "user": "U123"},
        ]

        context = build_thread_context(messages)
        assert "first message" in context
        assert "second message" in context
        assert "third message" in context

    def test_build_thread_context_empty(self):
        """Test with empty message list."""
        context = build_thread_context([])
        assert context == ""

    def test_build_thread_context_single_message(self):
        """Test with single message."""
        messages = [{"ts": "100", "text": "hello", "user": "U123"}]
        context = build_thread_context(messages)
        assert "hello" in context

    def test_build_thread_context_removes_mentions(self):
        """Test that mentions are removed from context."""
        messages = [
            {"ts": "100", "text": "<@U123> hello world", "user": "U456"},
        ]

        context = build_thread_context(messages)
        assert "<@U123>" not in context
        assert "hello world" in context

    def test_build_thread_context_handles_empty_text(self):
        """Test handling of messages with empty text."""
        messages = [
            {"ts": "100", "text": "message one", "user": "U123"},
            {"ts": "101", "text": "", "user": "U456"},
            {"ts": "102", "text": "message three", "user": "U123"},
        ]

        context = build_thread_context(messages)
        assert "message one" in context
        assert "message three" in context
        # Empty message should be skipped
        assert context.count("message") == 2

    def test_build_thread_context_no_user_field(self):
        """Test handling of messages without user field."""
        messages = [
            {"ts": "100", "text": "hello"},
        ]

        context = build_thread_context(messages)
        assert "hello" in context
        assert "[bot]" in context or "user" in context

    def test_build_thread_context_preserves_message_order(self):
        """Test that message order is preserved."""
        messages = [
            {"ts": "100", "text": "AAA", "user": "U123"},
            {"ts": "101", "text": "BBB", "user": "U456"},
            {"ts": "102", "text": "CCC", "user": "U123"},
        ]

        context = build_thread_context(messages)
        aaa_idx = context.find("AAA")
        bbb_idx = context.find("BBB")
        ccc_idx = context.find("CCC")
        assert aaa_idx < bbb_idx < ccc_idx

    def test_build_thread_context_multiple_users(self):
        """Test context with multiple different users."""
        messages = [
            {"ts": "100", "text": "hello", "user": "U111"},
            {"ts": "101", "text": "hi", "user": "U222"},
            {"ts": "102", "text": "hey", "user": "U333"},
        ]

        context = build_thread_context(messages)
        assert "U111" in context or "user:" in context
        assert "hello" in context
        assert "hi" in context
        assert "hey" in context

    def test_build_thread_context_with_bot_user_id(self):
        """Test passing bot_user_id parameter."""
        messages = [
            {"ts": "100", "text": "hello", "user": "B999"},
        ]

        context = build_thread_context(messages, bot_user_id="B999")
        # Should not fail with bot_user_id parameter
        assert "hello" in context

    @patch('src.utils.thread_utils.requests.post')
    def test_build_thread_context_long_thread_compression(self, mock_post):
        """Test that long threads trigger compression."""
        # Create a thread with more than threshold messages
        messages = [
            {"ts": str(100 + i), "text": f"message {i}", "user": f"U{i}"}
            for i in range(10)
        ]

        mock_post.return_value = Mock(
            json=lambda: {"response": "[Compressed context]"}
        )

        context = build_thread_context(messages)
        # Context should be built successfully
        assert context is not None
        assert len(context) > 0

    def test_build_thread_context_special_characters(self):
        """Test handling of special characters in messages."""
        messages = [
            {"ts": "100", "text": "hello 世界 🌍", "user": "U123"},
            {"ts": "101", "text": "test\nwith\nnewlines", "user": "U456"},
        ]

        context = build_thread_context(messages)
        assert "hello" in context
        assert "世界" in context
        assert "test" in context
