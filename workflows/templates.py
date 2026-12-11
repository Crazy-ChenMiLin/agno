"""Shared resume template registry access.

预检阶段要把可选模板及适用场景写进 HITL 表单，ReAct 阶段又要锁定同一个
模板并落盘记录。两边必须读同一份 templates/registry.yaml，否则会出现
「展示的模板」和「实际渲染的模板」不一致。
"""

from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "templates" / "registry.yaml"


def load_registry() -> dict[str, Any]:
    """读取模板注册表；文件缺失或格式异常时返回空注册表。"""
    if not REGISTRY_PATH.exists():
        return {"templates": [], "default_template_id": ""}
    try:
        data = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 - 坏配置不应让 workflow 起不来
        return {"templates": [], "default_template_id": ""}
    if not isinstance(data, dict):
        return {"templates": [], "default_template_id": ""}
    templates = data.get("templates")
    if not isinstance(templates, list):
        data["templates"] = []
    return data


def all_templates() -> list[dict[str, Any]]:
    return [t for t in load_registry().get("templates") or [] if isinstance(t, dict)]


def default_template_id() -> str:
    registry = load_registry()
    return str(registry.get("default_template_id") or "")


def offered() -> list[dict[str, str]]:
    """给用户展示的选项快照：只含 ID 和适用场景。"""
    return [
        {
            "template_id": str(t.get("template_id") or ""),
            "description": str(t.get("description") or ""),
        }
        for t in all_templates()
        if t.get("template_id")
    ]


def options_text() -> str:
    """列出可选模板及适用场景，供 HITL 表单展示。"""
    options = offered()
    if not options:
        return "模板注册表为空，将使用代码内置版式。"
    lines = [f"- {item['template_id']}：{item['description'] or '未注明适用场景'}" for item in options]
    default = default_template_id()
    if default:
        lines.append(f"留空则使用默认模板 {default}。")
    return "\n".join(lines)


def resolve(template_id: str | None) -> tuple[str, dict[str, Any] | None, str]:
    """把用户输入/请求里的 ID 解析成已注册模板。

    返回 (实际 ID, 模板配置, 说明)。无效 ID 或空值回退到默认模板，
    并在说明里写清原因，便于写入选择记录。
    """
    templates = all_templates()
    default = default_template_id()
    if not templates:
        return "", None, "模板注册表为空，无法锁定模板。"

    wanted = str(template_id or "").strip()
    fallback_id = default or str(templates[0].get("template_id") or "")
    fallback = next((t for t in templates if str(t.get("template_id") or "") == fallback_id), templates[0])
    fallback_id = str(fallback.get("template_id") or "")

    if not wanted:
        return fallback_id, fallback, f"未指定模板，使用默认模板 {fallback_id}。"

    selected = next((t for t in templates if str(t.get("template_id") or "") == wanted), None)
    if selected is None:
        return (
            fallback_id,
            fallback,
            f"模板 {wanted} 不在注册表中，已回退到默认模板 {fallback_id}。",
        )
    return str(selected.get("template_id") or wanted), selected, f"已选定模板 {wanted}。"


def source_label(source: str) -> str:
    return {
        "user": "用户选择",
        "request": "请求指定",
        "default": "默认模板",
    }.get(source, source or "未记录")
