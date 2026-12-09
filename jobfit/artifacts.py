"""
JobFit Artifacts
================

文档 §12 的六个产物落盘 + trace.jsonl。所有文件写到 output_dir（默认 jobfit_output/）。
产物内容也作为 File artifact 附在 workflow 输出里，方便 API/UI 取用。
"""

import json
from pathlib import Path
from typing import Any

from jobfit.react import ReactState


def write_artifacts(
    output_dir: Path,
    *,
    fit_result: dict[str, Any],
    matches: list[dict[str, Any]],
    claim_checks: list[dict[str, Any]],
    draft: dict[str, Any],
    template_id: str,
    pdf_check: dict[str, Any],
    state: ReactState,
) -> dict[str, str]:
    """写六个文件：fit_report.json/.md, resume_draft.json, claim_checks.json,
    resume_<template_id>.pdf（由 renderer 落盘）, trace.jsonl。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    fit = {
        "overall_score": fit_result.get("overall_score", 0),
        "coverage": fit_result.get("coverage", {}),
        "requirements": fit_result.get("requirements", []),
        "matches": matches,
        "notes": fit_result.get("notes", []),
    }
    p = output_dir / "fit_report.json"
    p.write_text(json.dumps(fit, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["fit_report.json"] = str(p)

    lines = ["# 岗位适配报告", ""]
    lines.append(f"- 综合分：{fit['overall_score']}")
    cov = fit.get("coverage") or {}
    lines.append(
        f"- 覆盖：verified {cov.get('verified', 0)} / uncertain {cov.get('uncertain', 0)} / "
        f"missing {cov.get('missing', 0)} / contradicted {cov.get('contradicted', 0)}"
    )
    for requirement in fit.get("requirements") or []:
        rid = requirement.get("requirement_id") or requirement.get("id")
        desc = requirement.get("description") or requirement.get("requirement")
        lines.append(f"- {rid}：{desc}")
    for match in matches:
        lines.append(f"  - {match.get('requirement_id')}: {match.get('decision')} — {match.get('reason')}")
    p = output_dir / "fit_report.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths["fit_report.md"] = str(p)

    p = output_dir / "resume_draft.json"
    p.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["resume_draft.json"] = str(p)

    p = output_dir / "claim_checks.json"
    p.write_text(json.dumps(claim_checks, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["claim_checks.json"] = str(p)

    pdf = output_dir / f"resume_{template_id}.pdf"
    if pdf.exists():
        paths[pdf.name] = str(pdf)

    p = output_dir / "trace.jsonl"
    trace_lines: list[str] = []
    for step in state.steps:
        entry = step.to_trace()
        entry["event"] = "react_step"
        trace_lines.append(json.dumps(entry, ensure_ascii=False))
    for call in state.tool_history:
        entry = dict(call)
        entry["event"] = "tool_call"
        trace_lines.append(json.dumps(entry, ensure_ascii=False))
    trace_lines.append(
        json.dumps({"event": "template_selected", "template": state.selected_template}, ensure_ascii=False)
    )
    trace_lines.append(json.dumps({"event": "pdf_check", "check": pdf_check}, ensure_ascii=False))
    trace_lines.append(
        json.dumps(
            {"event": "react_done", "done_reason": state.done_reason, "state": state.summary()}, ensure_ascii=False
        )
    )
    p.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    paths["trace.jsonl"] = str(p)
    return paths
