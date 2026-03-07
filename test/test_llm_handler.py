"""Tests for llm_handler module."""

import asyncio
from unittest.mock import AsyncMock, patch

from src.handlers.llm_handler import (
    _build_agent,
    _extract_stream_text,
    ask_ollama,
    collect_ollama_stream,
)
from src.core.tools import arxiv_rag_answer, open_url_context, web_search


class _DummyToken:
    def __init__(self, *, text=None, content=None, content_blocks=None):
        self.text = text
        self.content = content
        self.content_blocks = content_blocks


class TestExtractStreamText:
    """Tests for streamed token text extraction."""

    def test_extracts_text_from_model_chunk(self):
        token = _DummyToken(text="hello")

        result = _extract_stream_text(token, {"langgraph_node": "model"})

        assert result == "hello"

    def test_ignores_tool_node_chunks(self):
        token = _DummyToken(text="tool output")

        result = _extract_stream_text(token, {"langgraph_node": "tools"})

        assert result == ""

    def test_extracts_text_from_content_blocks(self):
        token = _DummyToken(
            text="",
            content_blocks=[
                {"type": "tool_call_chunk", "args": "{"},
                {"type": "text", "text": "hello"},
                {"type": "text", "text": " world"},
            ],
        )

        result = _extract_stream_text(token, {"langgraph_node": "model"})

        assert result == "hello world"


class TestCollectOllamaStream:
    """Tests for streamed response aggregation."""

    def test_collects_streamed_chunks(self):
        observed = []

        async def fake_stream(*args, **kwargs):
            for chunk in ["Hel", "lo", " world"]:
                yield chunk

        with patch("src.handlers.llm_handler.ask_ollama_stream", fake_stream):
            result = asyncio.run(
                collect_ollama_stream(
                    "system",
                    "user",
                    on_chunk=lambda chunk: observed.append(chunk),
                )
            )

        assert result == "Hello world"
        assert observed == ["Hel", "lo", " world"]

    def test_returns_no_result_when_stream_empty(self):
        async def fake_stream(*args, **kwargs):
            if False:
                yield "never"

        with patch("src.handlers.llm_handler.ask_ollama_stream", fake_stream):
            result = asyncio.run(collect_ollama_stream("system", "user"))

        assert result == "no result"


class TestAskOllama:
    """Tests for sync compatibility wrapper."""

    def test_aggregates_stream_via_sync_wrapper(self):
        with patch(
            "src.handlers.llm_handler.collect_ollama_stream",
            new=AsyncMock(return_value="streamed reply"),
        ):
            result = ask_ollama("system", "user")

        assert result == "streamed reply"


class TestBuildAgent:
    """Tests for agent tool registration."""

    @patch("src.handlers.llm_handler.create_agent")
    def test_build_agent_registers_url_context_tool(self, mock_create_agent):
        _build_agent("system")

        _, kwargs = mock_create_agent.call_args
        assert kwargs["tools"] == [web_search, arxiv_rag_answer, open_url_context]
