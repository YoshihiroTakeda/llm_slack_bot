"""Prompt building utilities for the LLM."""

from typing import Tuple
from src.config import (
    PROMPT_RULES,
    THREAD_CONTEXT_HEADER,
    ARXIV_INSTRUCTION,
)


def build_llm_prompt_parts(
    *,
    system_preamble: str,
    user_message: str,
    arxiv_ctx: str = "",
    thread_ctx: str = "",
    has_images: bool = False,
) -> Tuple[str, str]:
    """Build LLM system and user prompts with all context.
    
    Returns:
        (system_prompt, user_prompt)
    """
    parts = [system_preamble, PROMPT_RULES]

    if thread_ctx:
        parts.append(THREAD_CONTEXT_HEADER.format(thread_ctx=thread_ctx))

    if has_images:
        parts.append(
            "Images attached in the Slack thread are provided. Carefully look at the images and use their visual details in your answer when relevant."
        )

    if arxiv_ctx:
        parts.append(ARXIV_INSTRUCTION.format(arxiv_ctx=arxiv_ctx))
        parts.append("\n")

    system_prompt = "".join(parts).strip() + "\n"
    user_prompt = (user_message or "").strip() + "\n"
    return system_prompt, user_prompt
