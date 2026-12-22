"""ReAct orchestration for the Resume Builder.

This layer does NOT re-implement the resume logic. Every domain step is delegated
to the partner's existing agents (``agents.resume``) and deterministic functions
(``workflows.evidence`` / ``workflows.pdf``). What this module adds is the ReAct
loop required by the course spec:

    model decides one tool per turn -> program validates whitelist + arguments
    -> execute -> observation written back -> next turn -> completion gate.

Every turn is appended to ``trace.jsonl``. Six artifact types are written to
``output/<run_id>/``. The completion gate is decided by code, never by the model.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from agno.agent import Agent
from agno.media import File
from agno.workflow.types import StepInput, StepOutput
from pydantic import BaseModel, Field

from agents.resume import (
    ResumeDraft,
    draft_agent,
    jd_agent,
    match_agent,
    resume_parse_agent,
    score_agent,
    verify_agent,
)
from app.settings import default_model
from workflows import evidence, pdf
from workflows import templates as tpl

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"
DATA_DIR = ROOT / "data"

MAX_STEPS = 25
NO_PROGRESS_LIMIT = 4
_VERDICTS = {"verified", "uncertain", "contradicted", "missing"}

TOOL_NAMES = [
    "load_candidate_profile",
    "parse_job_requirements",
    "search_fact_cards",
    "parse_resume",
    "match_evidence",
    "verify_claim",
    "calculate_fit",
    "list_resume_templates",
    "select_resume_template",
    "save_resume_draft",
    "render_resume_pdf",
    "inspect_pdf_layout",
]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class ReActDecision(BaseModel):
    """One structured decision emitted by the reasoning model each turn."""

    reason: str = Field(description="Judge the current state and explain the next action.")
    action: str = Field(description="Exactly one tool name from the whitelist, or 'finish'.")
    action_input: dict[str, Any] = Field(default_factory=dict, description="JSON arguments for the tool.")
    done: bool = Field(default=False, description="True only when the completion gate is satisfied.")
    done_reason: str = Field(default="", description="Why the task is complete.")


# ---------------------------------------------------------------------------
# Session state + trace
# ---------------------------------------------------------------------------


class RunSession:
    """Holds all intermediate ReAct state and persists trace.jsonl."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.dir = OUTPUT_DIR / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.steps: list[dict[str, Any]] = []
        self.observations: list[str] = []
        self.completed_tools: list[str] = []
        self.goal = ""
        self.jd_text = ""
        self.resume_text = ""
        self.profile_path = ""
        self.template_id = ""
        # 预检阶段已完成的 JD 拆解结果（确定性编号 JD-01..N）。若提供，
        # tool_parse_jd 直接复用，避免二次拆解造成编号与弹窗/报告不一致。
        self.jd_breakdown: dict[str, Any] | None = None
        self.jd: dict[str, Any] = {}
        self.profile: dict[str, Any] = {}
        self.resume: dict[str, Any] = {}
        self.matches: dict[str, Any] = {}
        self.cards: list[dict[str, Any]] = []
        self.audit: dict[str, Any] = {}
        self.score: dict[str, Any] = {}
        self.template: dict[str, Any] | None = None
        self.template_choice: dict[str, Any] = {}
        self.draft: dict[str, Any] | None = None
        self.pdf_bytes: bytes = b""
        self.render_meta: dict[str, Any] = {}
        self.layout: dict[str, Any] | None = None
        self.questions: list[str] = []
        self.done_reason = ""

    def record(
        self,
        reason: str,
        action: str,
        action_input: dict[str, Any],
        observation: str,
        elapsed_ms: int = 0,
        error: str = "",
    ) -> None:
        self.steps.append(
            {
                "step": len(self.steps) + 1,
                "ts": datetime.now(UTC).isoformat(),
                "reason": reason,
                "action": action,
                "action_input": action_input,
                "observation": observation[:800],
                "elapsed_ms": elapsed_ms,
                "error": error,
            }
        )
        self.observations.append(observation[:400])
        blocked = observation.startswith(("错误：", "前置条件未满足：", "工具执行失败："))
        if action in TOOL_NAMES and not error and not blocked and action not in self.completed_tools:
            self.completed_tools.append(action)
        self.write_trace()

    def write_trace(self) -> None:
        (self.dir / "trace.jsonl").write_text(
            "\n".join(json.dumps(step, ensure_ascii=False, default=str) for step in self.steps) + "\n",
            encoding="utf-8",
        )

    def save_json(self, name: str, obj: Any) -> None:
        (self.dir / name).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# Small helpers (reuse partner conventions)
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _as_dict(content: Any) -> dict[str, Any]:
    if isinstance(content, BaseModel):
        return content.model_dump(exclude_none=True)
    if isinstance(content, dict):
        return content
    return {}


def _dump(content: Any) -> str:
    if content is None:
        return "{}"
    if isinstance(content, BaseModel):
        return content.model_dump_json(indent=2, exclude_none=True)
    if isinstance(content, (dict, list)):
        return json.dumps(content, ensure_ascii=False, indent=2, default=str)
    return str(content)


def _run_agent(agent: Agent, prompt: str) -> dict[str, Any]:
    response = agent.run(prompt)
    return _as_dict(response.content)


def _requirements(jd: dict[str, Any]) -> list[evidence.JdRequirement]:
    items: list[evidence.JdRequirement] = []
    for item in jd.get("items") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        items.append(
            evidence.JdRequirement(
                id=str(item["id"]),
                requirement=str(item.get("requirement") or ""),
                must_have=bool(item.get("must_have")),
            )
        )
    return items


def _facts(session: RunSession) -> list[dict[str, Any]]:
    raw = session.profile.get("facts") or session.resume.get("facts") or []
    return [f for f in raw if isinstance(f, dict)]


def _corpus(session: RunSession) -> str:
    """Verbatim corpus used by evidence.quote_found."""
    if session.resume_text.strip():
        return session.resume_text
    return "\n".join(str(f.get("claim") or "") for f in _facts(session))


# ---------------------------------------------------------------------------
# Tools — each delegates to partner's agent / deterministic function
# ---------------------------------------------------------------------------


def tool_load_profile(session: RunSession, params: dict[str, Any]) -> str:
    raw_path = str(params.get("profile_path") or session.profile_path or "").strip()
    path = Path(raw_path) if raw_path else Path()
    if raw_path and not path.is_absolute():
        path = ROOT / raw_path
    # Fall back to the bundled fact library when no path was supplied, the path
    # does not exist, or it points at a directory (e.g. ROOT when path is empty).
    if not raw_path or not path.is_file():
        candidates = sorted((DATA_DIR / "facts").glob("*.json"))
        if not candidates:
            return "错误：未找到事实库文件，且 data/facts 下无可用事实卡片。"
        path = candidates[0]
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return "错误：事实库根节点必须是对象。"
    session.profile = data
    session.profile_path = str(path)
    session.save_json("candidate_profile.json", data)
    facts = _facts(session)
    return f"已加载事实库 {path.name}：{len(facts)} 条带 fact_id 的事实卡片。"


def tool_parse_jd(session: RunSession, params: dict[str, Any]) -> str:
    jd_text = str(params.get("jd_text") or session.jd_text).strip()
    if not jd_text:
        demo = DATA_DIR / "jd" / "demo_jd.txt"
        jd_text = demo.read_text(encoding="utf-8") if demo.exists() else ""
    session.jd_text = jd_text
    # 复用预检阶段那一次拆解（已确定性编号），避免二次拆解导致编号漂移。
    # 直接调用 run_react（无预检）时没有 breakdown，才走原来的拆解路径。
    if session.jd_breakdown:
        session.jd = session.jd_breakdown
        items = session.jd.get("items") or []
        dropped = session.jd.get("dropped_duplicates") or []
        session.save_json("job_requirements.json", session.jd)
        note = f"，去重 {len(dropped)} 条" if dropped else ""
        return f"JD 拆解复用预检结果：{session.jd.get('role_title', '')}，共 {len(items)} 条要求{note}。"
    prompt = f"请把下面的岗位描述拆解为结构化要求，每条要求必须可验证。\n\n<jd>\n{jd_text}\n</jd>"
    session.jd = _run_agent(jd_agent, prompt)
    # Deterministic normalization (partner's e4fb790): re-id JD-01..N and drop
    # duplicates so downstream references and cross-run comparisons are stable.
    items, dropped = evidence.normalize_requirements(session.jd.get("items") or [])
    session.jd = {**session.jd, "items": items, "normalized": True, "dropped_duplicates": dropped}
    session.save_json("job_requirements.json", session.jd)
    note = f"，去重 {len(dropped)} 条" if dropped else ""
    return f"JD 拆解完成：{session.jd.get('role_title', '')}，共 {len(items)} 条要求{note}。"


def tool_search_facts(session: RunSession, params: dict[str, Any]) -> str:
    query = str(params.get("query") or "").strip()
    items = _facts(session)
    if not items:
        return "事实库为空，请先调用 load_candidate_profile。"
    keywords = [k.strip().lower() for k in query.replace("，", " ").replace(",", " ").split() if k.strip()]
    if keywords:
        matched = [f for f in items if any(k in str(f.get("claim", "")).lower() for k in keywords)]
    else:
        matched = items
    lines = [f"{f.get('fact_id', '?')}: {f.get('claim', '')}" for f in matched[:12]]
    return f"检索到 {len(matched)} 条相关事实：\n" + "\n".join(lines) if lines else "未检索到相关事实。"


def tool_parse_resume(session: RunSession, params: dict[str, Any]) -> str:
    text = str(params.get("resume_text") or session.resume_text).strip()
    if not text:
        text = _corpus(session)
    if not text:
        return "未提供简历原文；如使用事实库，load_candidate_profile 已足够。"
    prompt = f"请从下面的简历原文中抽取可核验事实，fact_id 依次编号。\n\n<resume>\n{text}\n</resume>"
    session.resume = _run_agent(resume_parse_agent, prompt)
    session.save_json("resume_data.json", session.resume)
    return f"简历解析完成：{len(session.resume.get('facts') or [])} 条事实。"


def tool_match_evidence(session: RunSession, params: dict[str, Any]) -> str:
    if not session.jd:
        return "错误：请先调用 parse_job_requirements。"
    prompt = (
        "请把 JD 要求与简历事实逐条匹配，evidence 必须逐字引用简历原文。\n\n"
        f"<jd_breakdown>\n{_dump(session.jd)}\n</jd_breakdown>\n\n"
        f"<resume_data>\n{_dump(session.resume or session.profile)}\n</resume_data>"
    )
    session.matches = _run_agent(match_agent, prompt)
    session.save_json("evidence_matches.json", session.matches)
    return f"证据匹配完成：{len(session.matches.get('matches') or [])} 条匹配。"


def tool_verify(session: RunSession, params: dict[str, Any]) -> str:
    if not session.jd:
        return "错误：请先调用 parse_job_requirements。"
    prompt = (
        "请对每条 JD 要求逐条核验（无证据也要给出 missing 卡片），evidence 必须逐字复制原文。\n\n"
        f"<jd_breakdown>\n{_dump(session.jd)}\n</jd_breakdown>\n\n"
        f"<matches>\n{_dump(session.matches)}\n</matches>\n\n"
        f"<resume_text>\n{_corpus(session)}\n</resume_text>\n\n"
        f"<resume_data>\n{_dump(session.resume or session.profile)}\n</resume_data>"
    )
    report = _run_agent(verify_agent, prompt)
    raw_cards: list[evidence.RawCard] = []
    for card in report.get("cards") or []:
        if not isinstance(card, dict) or not card.get("requirement_id"):
            continue
        try:
            confidence = float(card.get("confidence") or 0)
        except ValueError:
            confidence = 0.0
        except TypeError:
            confidence = 0.0
        raw_cards.append(
            evidence.RawCard(
                requirement_id=str(card["requirement_id"]),
                fact_id=str(card.get("fact_id") or ""),
                claim=str(card.get("claim") or ""),
                evidence=str(card.get("evidence") or ""),
                verdict=card.get("verdict") if card.get("verdict") in _VERDICTS else "uncertain",
                confidence=max(0.0, min(1.0, confidence)),
                note=str(card.get("note") or ""),
            )
        )
    requirements = _requirements(session.jd)
    audited = evidence.audit_cards(raw_cards, requirements, _corpus(session))
    covered = evidence.coverage(audited, requirements)
    session.cards = [card.model_dump() for card in audited]
    session.audit = {
        "requirements": [req.model_dump() for req in requirements],
        "cards": session.cards,
        "coverage": covered.model_dump(),
    }
    session.save_json("claim_checks.json", session.audit)
    for req_id in covered.missing_ids + covered.uncertain_ids:
        question = f"JD 条目 {req_id} 缺少可核验的事实支撑，请补充对应经历或证据。"
        if question not in session.questions:
            session.questions.append(question)
    return f"逐条核验完成：{covered.summary()}；待补充问题 {len(session.questions)} 条。"


def tool_calculate_fit(session: RunSession, params: dict[str, Any]) -> str:
    if not session.audit:
        return "错误：请先调用 verify_claim 生成核验卡。"
    requirements = _requirements(session.jd)
    prompt = (
        "请对每条 JD 要求打分，只依据通过核验的证据；无证据的条目给 0 分。\n\n"
        f"<coverage>\n{_dump(session.audit.get('coverage'))}\n</coverage>\n\n"
        f"<cards>\n{_dump(session.cards)}\n</cards>"
    )
    score = _run_agent(score_agent, prompt)
    rows: list[tuple[str, int]] = []
    for row in score.get("rows") or []:
        if not isinstance(row, dict) or not row.get("requirement_id"):
            continue
        try:
            value = int(row.get("score", 0))
        except ValueError:
            value = 0
        except TypeError:
            value = 0
        rows.append((str(row["requirement_id"]), value))
    llm_overall: int | None = None
    try:
        llm_overall = int(score["overall_score"]) if score.get("overall_score") is not None else None
    except ValueError:
        llm_overall = None
    except TypeError:
        llm_overall = None
    audit = evidence.audit_score(rows, requirements, llm_overall)
    session.score = {
        **score,
        "overall_score": audit.computed_overall,
        "score_audit": audit.model_dump(),
    }
    choice = dict(session.template_choice or {})
    if not choice:
        choice = {
            "selected": session.template_id or tpl.default_template_id(),
            "source": "request" if session.template_id else "default",
            "offered": tpl.offered(),
            "note": "未经 HITL 表单，按请求指定或默认模板生成。",
        }
    session.save_json(
        "fit_report.json",
        {
            "jd": session.jd,
            "coverage": session.audit.get("coverage"),
            "score": session.score,
            "template_selection": choice,
            "generated_at": _now(),
        },
    )
    coverage = evidence.Coverage(**(session.audit.get("coverage") or {}))
    md = [
        "# 岗位适配报告",
        "",
        f"- 目标岗位：{session.jd.get('role_title', '未识别')}",
        f"- 简历模板：{choice.get('selected') or '未选择'}"
        f"（来源：{tpl.source_label(str(choice.get('source') or ''))}）",
        f"- 综合匹配分（代码复算）：{audit.computed_overall}",
        f"- {coverage.summary()}",
        f"- {audit.summary()}",
        "",
        "## 待补充的事实",
    ]
    if session.questions:
        md.extend(f"- {q}" for q in session.questions)
    else:
        md.append("- 无")
    (session.dir / "fit_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return (
        f"匹配度计算完成：综合分 {audit.computed_overall}"
        f"（模型自报 {llm_overall}，代码复算 {audit.computed_overall}）。"
    )


def tool_list_templates(session: RunSession, params: dict[str, Any]) -> str:
    registry = tpl.load_registry()
    templates = registry.get("templates") or []
    lines = [f"{t.get('template_id')}: {t.get('description', '')} (v{t.get('version', '?')})" for t in templates]
    return "可选模板：\n" + "\n".join(lines) if lines else "模板注册表为空。"


def tool_select_template(session: RunSession, params: dict[str, Any]) -> str:
    # 用户已经选过的模板优先于模型临时传参，避免模型擅自改版式。
    wanted = str(session.template_id or params.get("template_id") or tpl.default_template_id())
    session.template_id, selected, note = tpl.resolve(wanted)
    if selected is None:
        return f"错误：{note}"
    session.template = selected
    choice = dict(session.template_choice or {})
    source = str(choice.get("source") or ("request" if wanted else "default"))
    choice.update(
        {
            "selected": session.template_id,
            "source": source,
            "selected_at": _now(),
            "offered": choice.get("offered") or tpl.offered(),
            "note": note,
        }
    )
    session.template_choice = choice
    session.save_json("selected_template.json", {**selected, "selection": choice})
    return (
        f"已锁定模板 {session.template_id} v{selected.get('version', '?')}"
        f"（来源：{tpl.source_label(source)}），版式由模板固定，模型不得临时设计。"
    )


def tool_save_draft(session: RunSession, params: dict[str, Any]) -> str:
    if not session.template:
        return "错误：请先调用 select_resume_template。"
    if not session.audit:
        return "错误：请先调用 verify_claim。"
    facts = _facts(session)
    verified = [c for c in session.cards if c.get("verdict") == "verified"]
    verified_ids = [str(c.get("requirement_id")) for c in verified if c.get("requirement_id")]
    basics = {
        "name": session.profile.get("name") or session.resume.get("name") or "",
        "current_role": session.resume.get("current_role") or "",
        "years_of_experience": session.resume.get("years_of_experience") or "",
    }
    prompt = (
        "请生成结构化简历草稿，事实只能来自 <resume_facts>，matched_requirements 只能引用 "
        "<verified_requirement_ids>。姓名必须来自 <resume_basics>，不得编造。\n\n"
        f"<template>\n{_dump(session.template)}\n</template>\n\n"
        f"<resume_basics>\n{_dump(basics)}\n</resume_basics>\n\n"
        f"<target_role>\n{session.jd.get('role_title', '')}\n</target_role>\n\n"
        f"<verified_requirement_ids>\n{_dump(verified_ids)}\n</verified_requirement_ids>\n\n"
        f"<resume_facts>\n{_dump(facts)}\n</resume_facts>\n\n"
        f"<verified_cards>\n{_dump(verified)}\n</verified_cards>"
    )
    session.draft = _run_agent(draft_agent, prompt)
    session.save_json("resume_draft.json", session.draft)
    experience = len(session.draft.get("experience") or [])
    skills = len(session.draft.get("skills") or [])
    return f"草稿已生成：{experience} 段经历，{skills} 项技能。"


def tool_render_pdf(session: RunSession, params: dict[str, Any]) -> str:
    if not session.draft:
        return "错误：请先调用 save_resume_draft。"
    draft = ResumeDraft.model_validate(session.draft)
    text = pdf.draft_to_text(draft, session.template)
    title = (
        " · ".join(
            part for part in (str(session.draft.get("name") or ""), str(session.jd.get("role_title") or "")) if part
        )
        or "简历"
    )
    try:
        session.render_meta = {}
        session.pdf_bytes = pdf.render_resume_pdf(text, title, session.template, meta=session.render_meta)
    except Exception as exc:  # noqa: BLE001 - 渲染失败如实暴露给 ReAct 观察
        return f"PDF 渲染失败：{exc}"
    name = f"resume_{session.template_id}.pdf"
    (session.dir / name).write_bytes(session.pdf_bytes)
    return f"PDF 已渲染：{name}，{len(session.pdf_bytes)} 字节。"


def tool_inspect_pdf(session: RunSession, params: dict[str, Any]) -> str:
    if not session.pdf_bytes:
        return "错误：请先调用 render_resume_pdf，PDF 不存在。"
    draft = ResumeDraft.model_validate(session.draft or {})
    text = pdf.draft_to_text(draft, session.template)
    report = pdf.check_layout(session.pdf_bytes, text, session.template, render_meta=session.render_meta)
    session.layout = report.model_dump()
    session.save_json("pdf_check.json", session.layout)
    return f"PDF 布局检查：{'通过' if report.ok else '未通过'}。{report.summary()}"


TOOLS: dict[str, Callable[[RunSession, dict[str, Any]], str]] = {
    "load_candidate_profile": tool_load_profile,
    "parse_job_requirements": tool_parse_jd,
    "search_fact_cards": tool_search_facts,
    "parse_resume": tool_parse_resume,
    "match_evidence": tool_match_evidence,
    "verify_claim": tool_verify,
    "calculate_fit": tool_calculate_fit,
    "list_resume_templates": tool_list_templates,
    "select_resume_template": tool_select_template,
    "save_resume_draft": tool_save_draft,
    "render_resume_pdf": tool_render_pdf,
    "inspect_pdf_layout": tool_inspect_pdf,
}


# ---------------------------------------------------------------------------
# Completion gate (decided by code)
# ---------------------------------------------------------------------------


def _gate(session: RunSession) -> tuple[bool, str]:
    required = [
        session.dir / "fit_report.json",
        session.dir / "fit_report.md",
        session.dir / "resume_draft.json",
        session.dir / "claim_checks.json",
        session.dir / f"resume_{session.template_id}.pdf",
        session.dir / "trace.jsonl",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return False, f"缺少产物：{', '.join(missing)}"
    if session.layout is None or not session.layout.get("ok"):
        return False, "PDF 布局检查未通过"
    return True, "6 类产物齐全且 PDF 布局检查通过"


# ---------------------------------------------------------------------------
# Decision agent
# ---------------------------------------------------------------------------

DECISION_INSTRUCTIONS = """\
You are the ReAct controller of a resume-building pipeline. Each turn you output exactly ONE
structured decision: reason, action, action_input, done, done_reason.

Rules:
- action must be exactly one tool name from the whitelist, or "finish".
- Set done=true ONLY when the completion gate is satisfied (all six artifacts exist and the PDF
  layout check passed). The gate is computed by code; you cannot force it.
- One tool per turn. Never claim completion prematurely.

Tool whitelist and required order (dependencies):
1 load_candidate_profile  (load fact cards with fact_id)
2 parse_job_requirements  (break down the JD)
3 search_fact_cards       (find supporting facts; optional, may be repeated)
4 parse_resume            (optional when raw resume text is supplied)
5 match_evidence          (needs parse_job_requirements)
6 verify_claim            (needs match_evidence)
7 calculate_fit           (needs verify_claim)
8 list_resume_templates   (list fixed templates)
9 select_resume_template  (needs list_resume_templates; locks template version)
10 save_resume_draft      (needs verify_claim + select_resume_template)
11 render_resume_pdf      (needs save_resume_draft)
12 inspect_pdf_layout     (needs render_resume_pdf)
finish                    (only after the gate passes)

Do not call inspect_pdf_layout before render_resume_pdf. Do not call save_resume_draft before
select_resume_template and verify_claim. Never invent a fact: only facts from the fact cards may
be written into the resume. If a JD item has no supporting fact, leave it as missing/uncertain and
let the pipeline record a question for the user — never auto-complete it.
"""

decision_agent = Agent(
    id="resume-react-decision",
    name="Resume ReAct 决策器",
    model=default_model(),
    instructions=DECISION_INSTRUCTIONS,
    output_schema=ReActDecision,
    use_json_mode=True,
    tool_call_limit=0,
)


def _decide(session: RunSession) -> ReActDecision | None:
    passed, gate_reason = _gate(session)
    summary = {
        "goal": session.goal,
        "gate_passed": passed,
        "gate_reason": gate_reason,
        "completed_tools": session.completed_tools,
        "selected_template": session.template_id or None,
        "files": sorted(p.name for p in session.dir.iterdir()),
        "open_questions": len(session.questions),
        "recent_observations": session.observations[-6:],
    }
    prompt = "根据当前状态，只输出下一步的一个结构化决策。\n" + json.dumps(summary, ensure_ascii=False)
    try:
        response = decision_agent.run(prompt)
        content = response.content
        if isinstance(content, ReActDecision):
            return content
        if isinstance(content, dict):
            return ReActDecision(**content)
        if isinstance(content, str):
            return ReActDecision(**json.loads(content))
    except Exception as exc:  # noqa: BLE001 - model unavailable -> deterministic fallback
        session.record(
            reason="模型决策不可用，使用确定性 fallback",
            action="fallback",
            action_input={},
            observation="",
            error=str(exc)[:300],
        )
    return None


def _fallback(session: RunSession) -> ReActDecision:
    done = {name for name in session.completed_tools}
    files = {p.name for p in session.dir.iterdir()}

    def dec(reason: str, action: str, params: dict[str, Any] | None = None) -> ReActDecision:
        return ReActDecision(reason=reason, action=action, action_input=params or {})

    if "candidate_profile.json" not in files:
        return dec("加载带 fact_id 的事实库", "load_candidate_profile", {"profile_path": session.profile_path})
    if "job_requirements.json" not in files:
        return dec("拆解 JD 为结构化要求", "parse_job_requirements", {"jd_text": session.jd_text})
    if "evidence_matches.json" not in files:
        return dec("逐条匹配 JD 与事实", "match_evidence")
    if "claim_checks.json" not in files:
        return dec("逐条核验事实并补卡", "verify_claim")
    if "fit_report.json" not in files:
        return dec("按固定权重复算匹配分", "calculate_fit")
    if "list_resume_templates" not in done:
        return dec("列出固定模板注册表", "list_resume_templates")
    if "selected_template.json" not in files:
        return dec("锁定模板版本", "select_resume_template", {"template_id": session.template_id})
    if "resume_draft.json" not in files:
        return dec("生成带事实引用的草稿", "save_resume_draft")
    if not session.pdf_bytes:
        return dec("按锁定模板渲染 PDF", "render_resume_pdf")
    if session.layout is None:
        return dec("回读 PDF 做布局检查", "inspect_pdf_layout")
    return ReActDecision(reason="完成闸门已满足", action="finish", action_input={}, done=True)


# Code-level dependency guard. The model proposes a tool; the program checks
# preconditions. This enforces the spec's "program validates the tool call" rule
# and prevents the model from drafting before verification, rendering before a
# draft exists, etc.
_DEPENDENCIES: dict[str, list[str]] = {
    "match_evidence": ["parse_job_requirements"],
    "verify_claim": ["parse_job_requirements", "match_evidence"],
    "calculate_fit": ["verify_claim"],
    "list_resume_templates": [],
    "select_resume_template": ["list_resume_templates"],
    "save_resume_draft": ["verify_claim", "select_resume_template"],
    "render_resume_pdf": ["save_resume_draft"],
    "inspect_pdf_layout": ["render_resume_pdf"],
}


def _deps_satisfied(session: RunSession, action: str) -> str:
    """Return an error message when preconditions are missing, else empty string."""
    for required in _DEPENDENCIES.get(action, []):
        if required not in session.completed_tools:
            return (
                f"前置条件未满足：'{action}' 需要已完成 '{required}'；"
                f"当前已完成：{', '.join(session.completed_tools) or '无'}。"
            )
    return ""


def _execute(session: RunSession, decision: ReActDecision) -> str:
    action = decision.action
    if action == "finish":
        passed, reason = _gate(session)
        return "完成闸门通过，结束。" if passed else f"完成闸门未通过：{reason}"
    tool = TOOLS.get(action)
    if tool is None:
        return f"错误：工具 '{action}' 不在白名单中。可用工具：{', '.join(TOOL_NAMES)}"
    blocked = _deps_satisfied(session, action)
    if blocked:
        return blocked
    try:
        return tool(session, decision.action_input)
    except Exception as exc:  # noqa: BLE001 - tool failure becomes an observation for the next turn
        return f"工具执行失败：{exc}"


# ---------------------------------------------------------------------------
# Main ReAct loop
# ---------------------------------------------------------------------------


def run_react(
    jd_text: str = "",
    profile_path: str = "",
    resume_text: str = "",
    template_id: str = "",
    run_id: str = "",
    use_model: bool = True,
    jd_breakdown: dict[str, Any] | None = None,
    template_choice: dict[str, Any] | None = None,
) -> RunSession:
    session = RunSession(run_id or f"run-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}")
    session.jd_text = jd_text
    session.profile_path = profile_path
    session.resume_text = resume_text
    session.template_id = template_id
    session.jd_breakdown = jd_breakdown
    session.template_choice = dict(template_choice or {})
    session.goal = "生成事实可追溯、版式固定的简历与 6 类审计产物"

    no_progress = 0
    last_signature = ""
    force_fallback = False

    for _step in range(MAX_STEPS):
        passed, gate_reason = _gate(session)
        if passed:
            session.done_reason = gate_reason
            session.record(
                reason="完成闸门由代码判定通过",
                action="finish",
                action_input={},
                observation=gate_reason,
            )
            break

        decision: ReActDecision | None
        if force_fallback:
            force_fallback = False
            decision = _fallback(session)
        else:
            decision = _decide(session) if use_model else None
        if decision is None:
            decision = _fallback(session)

        # A tool that already succeeded never needs re-running. If the model
        # picks one again, swap in the deterministic next unfinished step so we
        # do not waste an expensive agent call (e.g. regenerating the draft 6x).
        if decision.action in session.completed_tools:
            decision = _fallback(session)

        started = datetime.now(UTC)
        observation = _execute(session, decision)
        elapsed = int((datetime.now(UTC) - started).total_seconds() * 1000)
        session.record(
            reason=decision.reason,
            action=decision.action,
            action_input=decision.action_input,
            observation=observation,
            elapsed_ms=elapsed,
        )

        if observation.startswith(("前置条件未满足：", "工具执行失败：")):
            force_fallback = True

        signature = "|".join(session.completed_tools)
        if signature == last_signature:
            no_progress += 1
        else:
            no_progress = 0
            last_signature = signature
        if no_progress >= NO_PROGRESS_LIMIT:
            session.done_reason = f"连续 {NO_PROGRESS_LIMIT} 轮无进展，提前停止"
            break
    else:
        session.done_reason = f"达到最大步数 {MAX_STEPS}，提前停止"

    if not session.done_reason:
        session.done_reason = "循环结束"
    session.write_trace()
    return session


# ---------------------------------------------------------------------------
# Workflow entry point
# ---------------------------------------------------------------------------


def _executor_payload(content: Any) -> dict[str, Any]:
    """把 step 输入 / 上一步输出规范成 dict。"""
    if isinstance(content, BaseModel):
        return content.model_dump(exclude_none=True)
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except ValueError:
            return {"jd_text": content}
        except TypeError:
            return {"jd_text": content}
        return parsed if isinstance(parsed, dict) else {"jd_text": content}
    return {}


async def react_resume_executor(step_input: StepInput) -> StepOutput:
    """Single workflow step that drives the whole ReAct loop.

    run_react calls the model synchronously; executing it directly on the
    AgentOS event loop freezes every HTTP route for the duration of the
    generation (polling then times out / hits Cloudflare 524). Run it in a
    worker thread so status requests stay responsive while the loop works.
    """
    # step_input.input 始终是 workflow 的原始输入；预检拆解结果与 HITL 补充后的
    # 事实库路径都在 previous_step_content（上一步 collect_facts 的输出）里。
    # 合并时以上一步输出为准，这样 ReAct 用到的是共享拆解 + 用户补齐的事实库。
    req = {**_executor_payload(step_input.input), **_executor_payload(step_input.previous_step_content)}
    jd_text = str(req.get("jd_text") or "")
    profile_path = str(req.get("profile_path") or "")
    resume_text = str(req.get("resume_text") or "")
    template_id = str(req.get("template_id") or "")
    jd_breakdown = req.get("_jd_breakdown")
    template_choice = req.get("_template_choice")
    if not isinstance(jd_breakdown, dict):
        jd_breakdown = None

    extracted = ""
    for file in step_input.files or []:
        content = getattr(file, "content", None)
        if isinstance(content, (bytes, bytearray)):
            try:
                extracted += "\n" + bytes(content).decode("utf-8")
            except UnicodeDecodeError:
                continue
        elif isinstance(content, str):
            extracted += "\n" + content

    session = await asyncio.to_thread(
        run_react,
        jd_text=jd_text,
        profile_path=profile_path,
        resume_text=resume_text or extracted.strip(),
        template_id=template_id,
        jd_breakdown=jd_breakdown,
        template_choice=template_choice if isinstance(template_choice, dict) else None,
    )

    artifacts: list[File] = []
    if session.pdf_bytes:
        artifacts.append(
            File(
                id=str(uuid4()),
                content=session.pdf_bytes,
                mime_type="application/pdf",
                file_type="pdf",
                filename=f"resume_{session.template_id}.pdf",
                name=f"resume_{session.template_id}.pdf",
                size=len(session.pdf_bytes),
            )
        )

    lines = [
        "## 简历生成完成",
        "",
        f"- 结束原因：{session.done_reason}",
        f"- ReAct 轮数：{len(session.steps)}",
    ]
    # 优先用 Cloudflare R2 公开链接（真正可点可下载）；未配置 R2 时回退到
    # 原有的 /files 路径，不破坏合作者已有的输出格式。
    run_dir = Path("/app/output") / session.run_id
    if not run_dir.is_dir():
        run_dir = Path(__file__).resolve().parents[1] / "output" / session.run_id
    from workflows import r2_store

    public_urls = r2_store.upload_run(run_dir, session.run_id) if run_dir.is_dir() else {}
    if public_urls:
        pdf_name = next((n for n in public_urls if n.lower().endswith(".pdf")), None)
        if pdf_name:
            lines.extend(
                [
                    "",
                    "### 最终简历 PDF（点下面链接下载）",
                    f"简历PDF：{public_urls[pdf_name]}",
                    "",
                    "### 其余审计产物（作业要求的报告/草稿/核验记录）",
                ]
            )
        for name, url in public_urls.items():
            if name == pdf_name:
                continue
            # 聊天界面会把 Markdown [文字](url) 显示成域名，所以用"中文标签 + 裸 URL"
            lines.append(f"- {name}：{url}")
    else:
        lines.append(f"- 全部文件列表：https://agent.chenmilin.xyz/files/{session.run_id}")
        if run_dir.is_dir():
            for artifact_path in sorted(run_dir.iterdir()):
                if artifact_path.is_file():
                    lines.append(
                        f"- {artifact_path.name}：https://agent.chenmilin.xyz/files/{session.run_id}/{artifact_path.name}"
                    )
    if session.score:
        lines.append(f"- 综合匹配分（代码复算）：{session.score.get('overall_score')}")
    if session.audit.get("coverage"):
        coverage = evidence.Coverage(**session.audit["coverage"])
        lines.append(f"- {coverage.summary()}")
    if session.layout:
        lines.append(f"- PDF 布局：{'通过' if session.layout.get('ok') else '未通过'}")
    if session.questions:
        lines.append(f"- 需用户补充的事实：{len(session.questions)} 条（不自动补全）")
        lines.extend(f"  - {q}" for q in session.questions)
    lines.append("- 工具调用顺序：" + " → ".join(session.completed_tools))
    return StepOutput(content="\n".join(lines), files=artifacts)
