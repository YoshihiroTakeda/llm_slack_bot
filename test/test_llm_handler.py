"""Tests for llm_handler module."""

import asyncio
from unittest.mock import AsyncMock, patch

from ollama import ResponseError

from src.handlers.llm_handler import (
    _build_agent,
    _extract_stream_text,
    _is_retryable_ollama_stream_error,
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


class _FakeAgent:
    def __init__(self, outcomes):
        self._outcomes = outcomes

    async def astream(self, *args, **kwargs):
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome

        for token, metadata in outcome:
            yield token, metadata


class TestAskOllamaStream:
    def test_retries_transient_json_parse_error_before_yielding(self):
        outcomes = [
            ResponseError("failed to parse JSON: invalid character 'w' looking for beginning of value", -1),
            [(_DummyToken(text="hello"), {"langgraph_node": "model"})],
        ]

        async def run_test():
            chunks = []
            with patch("src.handlers.llm_handler._build_agent", side_effect=lambda *_: _FakeAgent(outcomes)), \
                 patch("src.handlers.llm_handler.asyncio.sleep", new=AsyncMock()):
                from src.handlers.llm_handler import ask_ollama_stream

                async for chunk in ask_ollama_stream("system", "user"):
                    chunks.append(chunk)
            return chunks

        assert asyncio.run(run_test()) == ["hello"]

    def test_does_not_retry_non_retryable_error(self):
        error = ResponseError("model not found", 404)

        async def run_test():
            with patch("src.handlers.llm_handler._build_agent", return_value=_FakeAgent([error])):
                from src.handlers.llm_handler import ask_ollama_stream

                return [chunk async for chunk in ask_ollama_stream("system", "user")]

        try:
            asyncio.run(run_test())
            assert False, "Expected ResponseError"
        except ResponseError as exc:
            assert exc is error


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


class TestRetryableOllamaStreamError:
    def test_detects_json_parse_failure(self):
        error = ResponseError("failed to parse JSON: invalid character 'w' looking for beginning of value", -1)

        assert _is_retryable_ollama_stream_error(error) is True

    def test_rejects_other_response_errors(self):
        error = ResponseError("model not found", 404)

        assert _is_retryable_ollama_stream_error(error) is False
