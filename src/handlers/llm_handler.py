"""LLM interaction utilities."""

from typing import List, Optional

from langchain_ollama import ChatOllama
from langchain.agents import create_agent

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.core.tools import web_search, arxiv_rag_answer
from src.handlers.image_handler import _is_vision_model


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
) -> str:
    """Query Ollama/LangChain agent with system and user prompts.
    
    Args:
        system_prompt: System instruction and context
        user_prompt: User query
        images: List of image data URLs for vision models
        
    Returns:
        LLM response text
    """
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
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

    result = agent.invoke({"messages": [user_msg]})

    return extract_final_text(result)
