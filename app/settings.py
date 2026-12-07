"""
App Settings
============

Shared runtime objects for the platform.
"""

from os import getenv

from agno.models.openai import OpenAILike

# OpenAI-compatible base URL for the platform's LLM.
# Defaults to the self-hosted gateway. Override via AGENTOS_OPENAI_BASE_URL or OPENAI_BASE_URL.
BASE_URL = getenv("AGENTOS_OPENAI_BASE_URL") or getenv("OPENAI_BASE_URL") or "https://api.chenmilin.xyz/v1"
# Default model alias on the OpenAI-compatible endpoint. Override via AGENTOS_OPENAI_MODEL.
MODEL_ID = getenv("AGENTOS_OPENAI_MODEL", "free/hy4flash-free")


def default_model() -> OpenAILike:
    """Fresh model instance per agent — avoids shared-state footguns.

    OpenAILike talks to /chat/completions, which is what the OpenAI-compatible
    WeChat endpoint exposes. Passed base_url routes to the custom endpoint.

    api_key is passed explicitly because OpenAILike's default ("not-provided") is
    truthy, so it would otherwise never fall back to the OPENAI_API_KEY env var.
    """
    return OpenAILike(id=MODEL_ID, base_url=BASE_URL, api_key=getenv("OPENAI_API_KEY"))
