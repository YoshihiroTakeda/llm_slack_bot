"""Tests for prompt_builder module."""

import pytest
from src.utils.prompt_builder import build_llm_prompt_parts


class TestBuildLlmPromptParts:
    """Test LLM prompt building."""

    def test_build_llm_prompt_basic(self):
        """Test basic prompt building."""
        system, user = build_llm_prompt_parts(
            system_preamble="You are helpful",
            user_message="What is AI?"
        )

        assert "helpful" in system
        assert "What is AI?" in user

    def test_build_llm_prompt_with_thread_context(self):
        """Test prompt with thread context."""
        system, user = build_llm_prompt_parts(
            system_preamble="System",
            user_message="Query",
            thread_ctx="Previous: hello\nLatest: hi"
        )

        assert "Previous" in system or "Conversation context" in system
        assert "Query" in user

    def test_build_llm_prompt_with_arxiv_context(self):
        """Test prompt with arXiv context."""
        system, user = build_llm_prompt_parts(
            system_preamble="System",
            user_message="Explain the paper",
            arxiv_ctx="[arXiv:2410.10169]\nTitle: Test Paper\nAbstract: Summary"
        )

        assert "arXiv" in system or "ARXIV_CONTEXT" in system

    def test_build_llm_prompt_with_images(self):
        """Test prompt indicating image presence."""
        system, user = build_llm_prompt_parts(
            system_preamble="System",
            user_message="Analyze the image",
            has_images=True
        )

        assert "Images" in system or "image" in system or "visual" in system

    def test_build_llm_prompt_rules_included(self):
        """Test that formatting rules are included."""
        system, user = build_llm_prompt_parts(
            system_preamble="System",
            user_message="Query"
        )

        # Should include Slack formatting rules
        assert "Slack" in system or "mrkdwn" in system or "asterisk" in system

    def test_build_llm_prompt_empty_contexts(self):
        """Test with empty optional contexts."""
        system, user = build_llm_prompt_parts(
            system_preamble="System",
            user_message="Query",
            arxiv_ctx="",
            thread_ctx="",
            has_images=False
        )

        assert len(system) > 0
        assert len(user) > 0

    def test_build_llm_prompt_returns_tuple(self):
        """Test that return value is a tuple."""
        result = build_llm_prompt_parts(
            system_preamble="System",
            user_message="Query"
        )

        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_build_llm_prompt_system_is_string(self):
        """Test that system prompt is string."""
        system, user = build_llm_prompt_parts(
            system_preamble="System",
            user_message="Query"
        )

        assert isinstance(system, str)
        assert len(system) > 0

    def test_build_llm_prompt_user_is_string(self):
        """Test that user prompt is string."""
        system, user = build_llm_prompt_parts(
            system_preamble="System",
            user_message="Query"
        )

        assert isinstance(user, str)
        assert len(user) > 0

    def test_build_llm_prompt_with_all_contexts(self):
        """Test with all contexts provided."""
        system, user = build_llm_prompt_parts(
            system_preamble="You are helpful",
            user_message="Analyze this",
            arxiv_ctx="[arXiv:2410.10169]\nTitle: Paper",
            thread_ctx="Context: previous messages",
            has_images=True
        )

        # All parts should be included
        assert len(system) > 100  # Should be substantial
        assert "Analyze this" in user

    def test_build_llm_prompt_whitespace_handling(self):
        """Test that whitespace is handled correctly."""
        system, user = build_llm_prompt_parts(
            system_preamble="  System  ",
            user_message="  Query  "
        )

        # Should strip/normalize whitespace
        assert not system.startswith(" ")
        assert not user.startswith(" ")

    def test_build_llm_prompt_special_characters(self):
        """Test handling of special characters."""
        system, user = build_llm_prompt_parts(
            system_preamble="System with special: !@#$%",
            user_message="Query with unicode: 日本語"
        )

        assert "special" in system
        assert "日本語" in user
