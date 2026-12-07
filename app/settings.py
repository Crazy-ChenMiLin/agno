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
MANAGER_MODEL_ID = getenv("AGENTOS_MANAGER_MODEL") or MODEL_ID


def default_model() -> OpenAILike:
    """Fresh model instance per agent — avoids shared-state footguns.

    OpenAILike talks to /chat/completions on the OpenAI-compatible gateway.
    api_key is passed explicitly because OpenAILike's default ("not-provided")
    is truthy and would otherwise never fall back to OPENAI_API_KEY.
    """
    return OpenAILike(id=MODEL_ID, base_url=BASE_URL, api_key=getenv("OPENAI_API_KEY"))


def manager_model() -> OpenAILike:
    """Model for OS Manager and Company Product Manager."""
    return OpenAILike(id=MANAGER_MODEL_ID, base_url=BASE_URL, api_key=getenv("OPENAI_API_KEY"))
