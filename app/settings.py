"""
App Settings
============

Shared runtime objects for the platform.
"""

from os import getenv

from agno.models.openai import OpenAILike

# OpenAI-compatible base URL for the platform's LLM.
# Uses WeChat's OpenAI-compatible endpoint. Override via AGENTOS_OPENAI_BASE_URL.
BASE_URL = getenv("AGENTOS_OPENAI_BASE_URL", "https://chatapi.weixin.qq.com/openai/v1")
# Model name on this OpenAI-compatible endpoint is case-sensitive: "Deepseek-v4-flash".
MODEL_ID = getenv("AGENTOS_OPENAI_MODEL", "Deepseek-v4-flash")


def default_model() -> OpenAILike:
    """Fresh model instance per agent — avoids shared-state footguns.

    OpenAILike talks to /chat/completions, which is what the OpenAI-compatible
    WeChat endpoint exposes. Passed base_url routes to the custom endpoint.

    api_key is passed explicitly because OpenAILike's default ("not-provided") is
    truthy, so it would otherwise never fall back to the OPENAI_API_KEY env var.
    """
    return OpenAILike(id=MODEL_ID, base_url=BASE_URL, api_key=getenv("OPENAI_API_KEY"))
