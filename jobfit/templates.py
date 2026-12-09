"""
Template Registry
=================

模板注册表（文档 §7）：稳定 template_id + 版本，用户选择后锁定。
默认模板来自配置，**模型不得临时设计版式**——它只能选择 template_id。
"""

import json
from functools import lru_cache
from pathlib import Path

from jobfit.models import TemplateSpec

_REGISTRY_PATH = Path(__file__).resolve().parent / "templates" / "registry.json"


@lru_cache(maxsize=1)
def _load() -> dict:
    return json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))


def list_templates() -> list[dict]:
    """返回可选模板、描述和版本（list_resume_templates 工具）。"""
    raw = _load()
    return [
        {
            "template_id": spec["template_id"],
            "version": spec["version"],
            "description": spec["description"],
            "max_pages": spec["max_pages"],
            "is_default": spec["template_id"] == raw["default_template_id"],
        }
        for spec in raw["templates"].values()
    ]


def default_template_id() -> str:
    return _load()["default_template_id"]


def get_spec(template_id: str) -> TemplateSpec:
    raw = _load()
    if template_id not in raw["templates"]:
        available = ", ".join(t["template_id"] for t in list_templates())
        raise ValueError(f"Unknown template_id: {template_id}. Available: {available}")
    return TemplateSpec(**raw["templates"][template_id])


def resolve_template(template_id: str | None) -> tuple[TemplateSpec, str]:
    """选择模板：未选择时用默认并记录来源（文档 §13）。

    返回 (spec, source)，source ∈ {"user", "default"}。
    """
    if template_id:
        return get_spec(template_id), "user"
    default_id = default_template_id()
    return get_spec(default_id), "default"
