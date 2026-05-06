"""LLM interaction utilities."""

import asyncio
import inspect
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Dict, List, Optional

from langchain_ollama import ChatOllama
from langchain.agents import create_agent

try:
    from ollama import ResponseError as OllamaResponseError
except ImportError:
    from ollama._types import ResponseError as OllamaResponseError

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.core.tools import web_search, arxiv_rag_answer, open_url_context
from src.handlers.image_handler import _is_vision_model


logger = logging.getLogger(__name__)
_OLLAMA_STREAM_RETRY_ATTEMPTS = 2
_OLLAMA_STREAM_RETRY_DELAY_SEC = 0.5


class LLMTimeoutError(Exception):
    """Raised when LLM request times out (e.g., due to insufficient VRAM)."""
    pass


def send_timeout_message(
    client,
    channel: str,
    user: str,
    logger,
    retry_payload: Optional[Dict[str, Any]] = None,
) -> None:
    """Send ephemeral timeout message to user.
    
    Args:
        client: Slack client
        channel: Channel ID
        user: User ID
        logger: Logger instance
        retry_payload: Optional payload for retry button action
    """
    if not channel or not user:
        return

    text = (
        ":warning: すみません、ただいま応答の生成に時間がかかっており、処理を完了できませんでした。\n"
        "研究用途でGPUを使用しているために、メモリ不足などで一時的に失敗している可能性があります。"
    )

    if retry_payload:
        text += "\n少し時間をおいてから、下の *再試行* ボタンを押してください。"
    else:
        text += "\n少し時間をおいてから、もう一度メッセージを送ってください。"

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
            logger.exception("Failed to build retry payload block: %s", e)

    try:
        client.chat_postEphemeral(
            channel=channel,
            user=user,
            text=text,
            blocks=blocks,
        )
    except Exception as post_err:
        logger.exception(f"Failed to post ephemeral timeout message: {post_err}")


def extract_final_text(result: dict) -> str:
    """Extract the final assistant text from agent invoke result."""
    msgs = result.get("messages", [])
    # Search for last assistant message
    for m in reversed(msgs):
        role = m.get("role") if isinstance(m, dict) else getattr(m, "type", None)
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        if role in ("assistant", "ai"):
            # Handle multipart content
            if isinstance(content, list):
                return "\n".join([str(x) for x in content if x])
            return str(content or "")
    return "no result"


def _build_llm() -> ChatOllama:
    """Build the configured ChatOllama instance."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        validate_model_on_init=False,
    )


def _build_agent(system_prompt: str):
    """Build LangChain agent with tool-calling enabled."""
    return create_agent(
        model=_build_llm(),
        tools=[web_search, arxiv_rag_answer, open_url_context],
        system_prompt=system_prompt,
    )


def _build_user_message(
    user_prompt: Optional[str] = None,
    *,
    images: Optional[List[str]] = None,
) -> dict[str, Any]:
    """Build a user message payload with optional multimodal content."""
    content = (user_prompt or "").strip()
    vision_enabled = bool(images) and _is_vision_model(OLLAMA_MODEL)

    if vision_enabled and images:
        parts = [{"type": "text", "text": content}]
        for data_url in images:
            parts.append({"type": "image_url", "image_url": {"url": data_url}})
        return {"role": "user", "content": parts}

    return {"role": "user", "content": content}


def _extract_stream_text(token: Any, metadata: Optional[Dict[str, Any]] = None) -> str:
    """Extract assistant text from a streamed agent token.

    Only final assistant-model text is returned; tool execution updates are ignored.
    """
    if metadata and metadata.get("langgraph_node") != "model":
        return ""

    text = getattr(token, "text", None)
    if isinstance(text, str) and text:
        return text

    content_blocks = getattr(token, "content_blocks", None)
    if isinstance(content_blocks, list):
        texts = [
            block.get("text", "")
            for block in content_blocks
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
        ]
        if texts:
            return "".join(texts)

    content = getattr(token, "content", None)
    if isinstance(content, str) and content:
        return content

    return ""


def _is_retryable_ollama_stream_error(error: Exception) -> bool:
    """Return True for transient Ollama stream errors worth retrying once."""
    if not isinstance(error, OllamaResponseError):
        return False

    message = str(error).lower()
    retryable_markers = (
        "failed to parse json",
        "invalid character",
        "unexpected end of json input",
        "connection reset",
        "broken pipe",
        "unexpected eof",
    )
    return any(marker in message for marker in retryable_markers)

### Avoiding streaming for retries due to potential JSON parse errors in Ollama streaming responses, which can occur transiently and may be resolved by a simple retry.
def _build_llm_no_stream() -> ChatOllama:
    """Build a ChatOllama instance with streaming explicitly disabled."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        validate_model_on_init=False,
        disable_streaming=True,
    )


def _build_agent_no_stream(system_prompt: str):
    """Build LangChain agent with streaming disabled."""
    return create_agent(
        model=_build_llm_no_stream(),
        tools=[web_search, arxiv_rag_answer, open_url_context],
        system_prompt=system_prompt,
    )


async def _ask_ollama_no_stream(
    system_prompt: str,
    user_prompt: Optional[str] = None,
    *,
    images: Optional[List[str]] = None,
) -> str:
    """Invoke the LangChain agent without streaming as a fallback."""
    user_msg = _build_user_message(user_prompt, images=images)
    agent = _build_agent_no_stream(system_prompt)
    result = agent.invoke({"messages": [user_msg]})
    return extract_final_text(result)


async def ask_ollama_stream(
    system_prompt: str,
    user_prompt: Optional[str] = None,
    *,
    images: Optional[List[str]] = None,
) -> AsyncIterator[str]:
    """Stream assistant text from a LangChain agent while keeping tool calling enabled.

    If all stream retry attempts fail with a transient Ollama JSON parse error,
    automatically falls back to non-streaming ainvoke.
    """
    user_msg = _build_user_message(user_prompt, images=images)
    last_stream_error: Optional[Exception] = None

    for attempt in range(1, _OLLAMA_STREAM_RETRY_ATTEMPTS + 1):
        agent = _build_agent(system_prompt)
        yielded_any = False

        try:
            async for token, metadata in agent.astream(
                {"messages": [user_msg]},
                stream_mode="messages",
            ):
                text = _extract_stream_text(token, metadata)
                if text:
                    yielded_any = True
                    yield text
            return
        except Exception as error:
            if _is_retryable_ollama_stream_error(error) and not yielded_any:
                last_stream_error = error
                if attempt < _OLLAMA_STREAM_RETRY_ATTEMPTS:
                    logger.warning(
                        "Retrying Ollama stream after transient error on attempt %s/%s: %s",
                        attempt,
                        _OLLAMA_STREAM_RETRY_ATTEMPTS,
                        error,
                    )
                    await asyncio.sleep(_OLLAMA_STREAM_RETRY_DELAY_SEC)
                    continue
                # All retries exhausted — fall back to non-streaming
                break
            raise

    # Fallback: non-streaming invoke
    logger.warning(
        "Falling back to non-streaming Ollama invoke after %s stream attempt(s): %s",
        _OLLAMA_STREAM_RETRY_ATTEMPTS,
        last_stream_error,
    )
    text = await _ask_ollama_no_stream(system_prompt, user_prompt, images=images)
    if text:
        yield text


async def collect_ollama_stream(
    system_prompt: str,
    user_prompt: Optional[str] = None,
    *,
    images: Optional[List[str]] = None,
    on_chunk: Optional[Callable[[str], None | Awaitable[None]]] = None,
) -> str:
    """Collect a streamed agent response, optionally forwarding each chunk."""
    chunks: list[str] = []

    async for chunk in ask_ollama_stream(system_prompt, user_prompt, images=images):
        chunks.append(chunk)
        if on_chunk is not None:
            maybe_awaitable = on_chunk(chunk)
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable

    return "".join(chunks) or "no result"


def ask_ollama(
    system_prompt: str,
    user_prompt: Optional[str] = None,
    *,
    images: Optional[List[str]] = None,
    timeout: int = 900,
) -> str:
    """Query Ollama/LangChain agent with system and user prompts.
    
    Args:
        system_prompt: System instruction and context
        user_prompt: User query
        images: List of image data URLs for vision models
        timeout: Timeout in seconds (default: 900s)
        
    Returns:
        LLM response text
        
    Raises:
        LLMTimeoutError: If request times out
    """
    try:
        result = asyncio.run(
            asyncio.wait_for(
                collect_ollama_stream(
                    system_prompt,
                    user_prompt,
                    images=images,
                ),
                timeout=timeout,
            )
        )
    except asyncio.TimeoutError:
        raise LLMTimeoutError(
            f"LLM request timed out after {timeout}s. "
            "This may be due to insufficient VRAM or system resources."
        )

    return result
