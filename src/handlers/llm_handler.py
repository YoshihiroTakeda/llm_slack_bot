"""LLM interaction utilities."""

import asyncio
import json
from typing import Any, Dict, List, Optional

from langchain_ollama import ChatOllama
from langchain.agents import create_agent

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.core.tools import web_search, arxiv_rag_answer
from src.handlers.image_handler import _is_vision_model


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


def ask_ollama(
    system_prompt: str,
    user_prompt: Optional[str] = None,
    *,
    images: Optional[List[str]] = None,
    timeout: int = 300,
) -> str:
    """Query Ollama/LangChain agent with system and user prompts.
    
    Args:
        system_prompt: System instruction and context
        user_prompt: User query
        images: List of image data URLs for vision models
        timeout: Timeout in seconds (default: 300s)
        
    Returns:
        LLM response text
        
    Raises:
        LLMTimeoutError: If request times out
    """
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
        top_p = 0.95,
        top_k=20, 
        min_p=0.0, 
        presence_penalty=0.0, 
        repetition_penalty=1.0,
        validate_model_on_init=True,
    )

    agent = create_agent(
        model=llm,
        tools=[web_search, arxiv_rag_answer],
        system_prompt=system_prompt,
    )

    # Build user content with optional images
    content = (user_prompt or "").strip()
    vision_enabled = bool(images) and _is_vision_model(OLLAMA_MODEL)
    
    if vision_enabled and images:
        # OpenAI-style multimodal payload
        parts = [{"type": "text", "text": content}]
        for data_url in images:
            parts.append({"type": "image_url", "image_url": {"url": data_url}})
        user_msg = {"role": "user", "content": parts}
    else:
        user_msg = {"role": "user", "content": content}

    try:
        # Run with timeout to catch VRAM exhaustion or other hangs
        result = asyncio.run(
            asyncio.wait_for(
                asyncio.to_thread(agent.invoke, {"messages": [user_msg]}),
                timeout=timeout,
            )
        )
    except asyncio.TimeoutError:
        raise LLMTimeoutError(
            f"LLM request timed out after {timeout}s. "
            "This may be due to insufficient VRAM or system resources."
        )

    return extract_final_text(result)
