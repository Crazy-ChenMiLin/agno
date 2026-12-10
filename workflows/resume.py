"""
Resume Builder Workflow
=======================

流水线（6 次模型调用 + 若干纯函数步骤）：

    提取JD文本 -> JD拆解 -> 准备简历文本 -> 简历解析 -> 准备匹配输入 -> 证据匹配
    -> 准备核验输入 -> 逐条事实核验 -> 审计事实证据 -> 准备评分输入 -> 评分
    -> 校正综合分 -> 准备草稿输入 -> 结构化草稿 -> 渲染PDF并布局检查

设计原则：**"可信不可信"由代码判定，不由模型自述**。

- 模型负责理解（拆解、匹配、核验、打分、写稿）；
- ``workflows/evidence.py`` 负责裁决：引文必须能在简历原文里找到、覆盖率与
  综合分由代码复算、草稿数字必须能在原文中找到、每个 JD 条目必有核验卡；
- ``workflows/pdf.py`` 负责渲染并回读 PDF 做布局检查。

因此最终结论（支撑率、综合分、布局是否通过）都可以被审计复现。
"""

import json
from io import BytesIO
from typing import Any
from uuid import uuid4

from agno.media import File
from agno.workflow.step import Step
from agno.workflow.types import StepInput, StepOutput
from agno.workflow.workflow import Workflow
from pydantic import BaseModel

from db import get_postgres_db
from workflows import evidence, pdf
from workflows.intake import collect_facts, preflight_interview
from workflows.react import react_resume_executor

# 步骤名：函数步骤靠名字取上游结构化输出
STEP_JD_TEXT = "提取JD文本"
STEP_JD = "JD拆解"
STEP_JD_NORM = "规整JD条目"
STEP_RESUME_TEXT = "准备简历文本"
STEP_RESUME = "简历解析"
STEP_MATCH_PREP = "准备匹配输入"
STEP_MATCH = "证据匹配"
STEP_VERIFY_PREP = "准备核验输入"
STEP_VERIFY = "逐条事实核验"
STEP_AUDIT = "审计事实证据"
STEP_SCORE_PREP = "准备评分输入"
STEP_SCORE = "评分"
STEP_SCORE_AUDIT = "校正综合分"
STEP_DRAFT_PREP = "准备草稿输入"
STEP_DRAFT = "结构化草稿"
STEP_RENDER = "渲染PDF并布局检查"

_VERDICTS = {"verified", "uncertain", "contradicted", "missing"}


# ===========================================================================
# 输入与内容读取
# ===========================================================================


def _request_field(step_input: StepInput, field: str, default: str = "") -> str:
    """读取工作流输入字段。

    不设 input_schema：聊天入口直接粘 JD 纯文本时按 JD 原文处理；API 传 dict
    或 JSON 字符串时按字段取值。两条入口都不会被上游校验拦掉。
    """
    raw = step_input.input
    if isinstance(raw, BaseModel):
        value = getattr(raw, field, None)
    elif isinstance(raw, dict):
        value = raw.get(field)
    elif isinstance(raw, str):
        text = raw.strip()
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        except TypeError:
            parsed = None
        if isinstance(parsed, dict):
            value = parsed.get(field)
        elif field == "jd_text":
            value = text
        else:
            value = None
    else:
        value = None
    return default if value is None else str(value)


def _as_dict(content: Any) -> dict[str, Any]:
    """把步骤内容统一成 dict（模型解析失败时返回空 dict，让流水线降级而不是崩）。"""
    if isinstance(content, BaseModel):
        return content.model_dump(exclude_none=True)
    if isinstance(content, dict):
        return content
    return {}


def _step_dict(step_input: StepInput, name: str) -> dict[str, Any]:
    return _as_dict(step_input.get_step_content(name))


def _to_json(content: Any) -> str:
    if content is None:
        return "{}"
    if isinstance(content, BaseModel):
        return content.model_dump_json(indent=2, exclude_none=True)
    if isinstance(content, (dict, list)):
        return json.dumps(content, indent=2, ensure_ascii=False, default=str)
    return str(content)


def _requirements(jd: dict[str, Any]) -> list[evidence.JdRequirement]:
    items = []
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


def _cards_from(audit: dict[str, Any]) -> list[evidence.AuditedCard]:
    cards: list[evidence.AuditedCard] = []
    for card in audit.get("cards") or []:
        if not isinstance(card, dict) or not card.get("requirement_id"):
            continue
        payload = dict(card)
        if payload.get("verdict") not in _VERDICTS:
            payload["verdict"] = "uncertain"
        try:
            cards.append(evidence.AuditedCard(**payload))
        except Exception:  # noqa: BLE001 - 坏卡片跳过，不阻塞流水线
            continue
    return cards


def _extract_file_text(files: Any) -> str:
    """确定性抽取附件文本：PDF 用 pypdf，文本直接解码；图片交给多模态模型。"""
    parts: list[str] = []
    for file in files or []:
        name = getattr(file, "filename", None) or getattr(file, "name", None) or "attachment"
        content = getattr(file, "content", None)
        if content is None:
            continue
        if isinstance(content, str):
            parts.append(f"=== {name} ===\n{content}")
            continue
        if isinstance(content, (bytes, bytearray)):
            data = bytes(content)
            if data[:5] == b"%PDF-":
                try:
                    from pypdf import PdfReader

                    reader = PdfReader(BytesIO(data))
                    text = "\n".join((page.extract_text() or "") for page in reader.pages)
                    parts.append(f"=== {name} ===\n{text}")
                except Exception as exc:  # noqa: BLE001
                    parts.append(f"=== {name} ===\n[PDF 解析失败: {exc}]")
                continue
            for encoding in ("utf-8", "gb18030"):
                try:
                    parts.append(f"=== {name} ===\n{data.decode(encoding)}")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                parts.append(f"=== {name} ===\n[无法解码的二进制附件，请多模态模型直接读取]")
            continue
        parts.append(f"=== {name} ===\n{str(content)}")
    return "\n\n".join(parts)


# ===========================================================================
# 纯函数步骤
# ===========================================================================


def extract_jd_text(step_input: StepInput) -> StepOutput:
    jd_text = _request_field(step_input, "jd_text").strip()
    return StepOutput(content=jd_text or "（未提供 JD 文本）")


def normalize_jd(step_input: StepInput) -> StepOutput:
    """确定性规整：id 重编为 JD-01..JD-N，归一化去重。

    模型每次拆解的条目数/id 会漂移；顺序与 id 由代码固定后，下游引用和跨 run
    对比才有稳定锚点。条目内容本身不做语义合并——那需要另一个模型判断。
    """
    jd = _step_dict(step_input, STEP_JD)
    items, dropped = evidence.normalize_requirements(jd.get("items") or [])
    return StepOutput(content={**jd, "items": items, "normalized": True, "dropped_duplicates": dropped})


def prepare_resume_text(step_input: StepInput) -> StepOutput:
    """产出简历原文语料——后续所有"引文是否真实存在"的判断都用它。"""
    resume_text = _request_field(step_input, "resume_text").strip()
    if resume_text:
        return StepOutput(content=resume_text)
    extracted = _extract_file_text(step_input.files).strip()
    if extracted:
        return StepOutput(content=extracted)
    return StepOutput(
        content=(
            "未提供简历文本。若本轮运行附带了简历文件，请直接读取附件内容；"
            "若确实没有简历，请返回空结构并在 summary 中说明缺失。"
        )
    )


def prepare_match_input(step_input: StepInput) -> StepOutput:
    prompt = (
        "请把 JD 要求与简历事实逐条匹配。\n\n"
        f"<jd_breakdown>\n{_to_json(step_input.get_step_content(STEP_JD_NORM))}\n</jd_breakdown>\n\n"
        f"<resume_data>\n{_to_json(step_input.get_step_content(STEP_RESUME))}\n</resume_data>"
    )
    return StepOutput(content=prompt)


def prepare_verify_input(step_input: StepInput) -> StepOutput:
    prompt = (
        "请对每个 JD 条目逐条核验（没有证据的条目也要给出 missing 卡片），固定模板见输出结构。\n\n"
        f"<jd_breakdown>\n{_to_json(step_input.get_step_content(STEP_JD_NORM))}\n</jd_breakdown>\n\n"
        f"<matches>\n{_to_json(step_input.get_step_content(STEP_MATCH))}\n</matches>\n\n"
        f"<resume_text>\n{_to_json(step_input.get_step_content(STEP_RESUME_TEXT))}\n</resume_text>\n\n"
        f"<resume_data>\n{_to_json(step_input.get_step_content(STEP_RESUME))}\n</resume_data>"
    )
    return StepOutput(content=prompt)


def audit_evidence(step_input: StepInput) -> StepOutput:
    """确定性审计：编造引文降级、缺失条目补卡、覆盖率由代码统计。"""
    requirements = _requirements(_step_dict(step_input, STEP_JD_NORM))
    report = _step_dict(step_input, STEP_VERIFY)
    corpus = _to_json(step_input.get_step_content(STEP_RESUME_TEXT))

    raw_cards: list[evidence.RawCard] = []
    for card in report.get("cards") or []:
        if not isinstance(card, dict) or not card.get("requirement_id"):
            continue
        verdict = card.get("verdict")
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
                verdict=verdict if verdict in _VERDICTS else "uncertain",
                confidence=max(0.0, min(1.0, confidence)),
                note=str(card.get("note") or ""),
            )
        )

    cards = evidence.audit_cards(raw_cards, requirements, corpus)
    covered = evidence.coverage(cards, requirements)
    return StepOutput(
        content={
            "requirements": [req.model_dump() for req in requirements],
            "cards": [card.model_dump() for card in cards],
            "coverage": covered.model_dump(),
        }
    )


def prepare_score_input(step_input: StepInput) -> StepOutput:
    prompt = (
        "请对每条 JD 要求打分。只依据通过核验的证据；没有证据的条目给 0 分并说明缺失。\n\n"
        f"<coverage>\n{_to_json(_step_dict(step_input, STEP_AUDIT).get('coverage'))}\n</coverage>\n\n"
        f"<cards>\n{_to_json(_step_dict(step_input, STEP_AUDIT).get('cards'))}\n</cards>"
    )
    return StepOutput(content=prompt)


def audit_scoring(step_input: StepInput) -> StepOutput:
    """综合分由代码按 must_have 双权重复算，模型自报值只作对照。"""
    audit = _step_dict(step_input, STEP_AUDIT)
    requirements = [evidence.JdRequirement(**item) for item in audit.get("requirements") or [] if item.get("id")]
    score = _step_dict(step_input, STEP_SCORE)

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
        if score.get("overall_score") is not None:
            llm_overall = int(score["overall_score"])
    except ValueError:
        llm_overall = None
    except TypeError:
        llm_overall = None

    result = evidence.audit_score(rows, requirements, llm_overall)
    corrected = {**score, "overall_score": result.computed_overall, "score_audit": result.model_dump()}
    return StepOutput(content=corrected)


def prepare_draft_input(step_input: StepInput) -> StepOutput:
    """草稿的事实来源是**整份简历事实**，而不是只有 JD 相关的核验卡。

    简历事实都来自原文，写进简历不算编造；需要受限制的只是"这条内容支撑哪条 JD
    要求"——matched_requirements 只能引用通过核验的条目。
    """
    audit = _step_dict(step_input, STEP_AUDIT)
    cards = audit.get("cards") or []
    verified_cards = [card for card in cards if card.get("verdict") == "verified"]
    verified_ids = [str(card.get("requirement_id")) for card in verified_cards if card.get("requirement_id")]
    resume = _step_dict(step_input, STEP_RESUME)
    basics = {
        "name": resume.get("name") or "",
        "current_role": resume.get("current_role") or "",
        "years_of_experience": resume.get("years_of_experience") or "",
    }
    target_role = _request_field(step_input, "target_role") or basics["current_role"]
    prompt = (
        "请生成结构化简历草稿。\n"
        "事实来源：<resume_facts> 里的全部简历事实（它们都来自简历原文，可以直接使用）。\n"
        "限制：matched_requirements 只能引用 <verified_requirement_ids> 里的条目，其他条目一律不要写。\n"
        "name 必须填写候选人真实姓名（见 <resume_basics>），留空会导致成品没有姓名。\n"
        "工作经历与项目经历按简历原板块归类，不要把工作经历写进 projects。\n"
        "教育背景与技能等事实请根据 <resume_facts> 补全，不要留空。\n\n"
        f"<resume_basics>{_to_json(basics)}</resume_basics>\n\n"
        f"<target_role>{target_role or '从 JD 推断'}</target_role>\n\n"
        f"<verified_requirement_ids>{_to_json(verified_ids)}</verified_requirement_ids>\n\n"
        f"<resume_facts>\n{_to_json(resume.get('facts'))}\n</resume_facts>\n\n"
        f"<verified_cards>\n{_to_json(verified_cards)}\n</verified_cards>\n\n"
        f"<coverage>\n{_to_json(audit.get('coverage'))}\n</coverage>\n\n"
        f"<scores>\n{_to_json(step_input.get_step_content(STEP_SCORE_AUDIT))}\n</scores>"
    )
    return StepOutput(content=prompt)


def render_and_check(step_input: StepInput) -> StepOutput:
    """渲染 PDF、回读做布局检查，并把代码级审计结论汇总成最终答复。"""
    audit = _step_dict(step_input, STEP_AUDIT)
    cards = _cards_from(audit)
    requirements = [evidence.JdRequirement(**item) for item in audit.get("requirements") or [] if item.get("id")]
    corpus = _to_json(step_input.get_step_content(STEP_RESUME_TEXT))
    draft = step_input.get_step_content(STEP_DRAFT)

    warnings = evidence.draft_warnings(draft, cards, requirements, corpus)
    text = pdf.draft_to_text(draft)

    resume = _step_dict(step_input, STEP_RESUME)
    draft_dict = _as_dict(draft)
    name = str(draft_dict.get("name") or resume.get("name") or "").strip()
    role = (
        _request_field(step_input, "target_role")
        or str(draft_dict.get("target_role") or "").strip()
        or str(resume.get("current_role") or "").strip()
    )
    title = " · ".join(part for part in (name, role) if part) or "简历"

    try:
        data = pdf.render_resume_pdf(text, title)
    except Exception as exc:  # noqa: BLE001 - 渲染失败要如实暴露
        return StepOutput(content=f"PDF 渲染失败：{exc}", success=False, error=str(exc))

    layout = pdf.check_layout(data, text)
    covered = evidence.Coverage(**(audit.get("coverage") or {}))
    score_audit = evidence.ScoreAudit(**_step_dict(step_input, STEP_SCORE_AUDIT).get("score_audit", {}) or {})

    lines = ["## 简历生成结果", ""]
    lines.append(f"- {covered.summary()}")
    if covered.missing_ids:
        lines.append(f"- 简历完全没有相关事实（missing）：{', '.join(covered.missing_ids)}")
    if covered.uncertain_ids:
        lines.append(f"- 有相关事实但证据不足，建议补强（uncertain）：{', '.join(covered.uncertain_ids)}")
    if covered.contradicted_ids:
        lines.append(f"- 与简历事实矛盾（contradicted）：{', '.join(covered.contradicted_ids)}")
    lines.append(f"- {score_audit.summary()}")
    lines.append(f"- {layout.summary()}")
    if warnings:
        lines.append("- 草稿告警：")
        lines.extend(f"  - {warning}" for warning in warnings)
    else:
        lines.append("- 草稿告警：无（引用的条目均已核验，数字均可追溯）")
    if layout.notes:
        lines.extend(f"- 布局备注：{note}" for note in layout.notes)

    artifact = File(
        id=str(uuid4()),
        content=data,
        mime_type="application/pdf",
        file_type="pdf",
        filename="resume.pdf",
        name="resume.pdf",
        size=len(data),
    )
    return StepOutput(content="\n".join(lines), files=[artifact])


# ===========================================================================
# Workflow 定义
# ===========================================================================


# NOTE: the fact-confirmation step must be a TOP-LEVEL workflow step.
# Agno 3.1.12 only calls step_pause_status() for the workflow's top-level steps;
# a Step nested inside a Router's choices is executed directly by the Router and
# never checked for HITL requirements. That made the old Router-based branch
# render the input form in the UI but leave the run in "running" state, so ReAct
# kept generating before the user could answer. Keeping collect_facts at the top
# level lets @pause(requires_user_input=True) genuinely pause the run and resume
# it with the user's supplement injected into step_input.additional_data.
#
# Trade-off: requires_user_input is a static flag, so confirmation happens every
# run. When facts are complete the user simply answers "无" and the run continues.
# The deterministic preflight questions are still passed through in the content,
# so the UI can show exactly which facts are missing.

# The 15 deterministic steps above are kept intact as reusable building blocks.
# The workflow is now driven by a ReAct loop (workflows/react.py) that selects one
# tool per turn from this same toolkit; every tool still delegates to the partner
# agents (jd_agent, resume_parse_agent, ... ) and the deterministic evidence/pdf
# functions. Six audit artifacts + trace.jsonl are written to output/<run_id>/.
resume_workflow = Workflow(
    id="resume-builder",
    name="JobFit",
    description=(
        "ReAct-driven resume builder. Give a job description plus a fact-card profile "
        "({jd_text, profile_path, template_id} as JSON, or paste the JD as the message). "
        "The reasoning model picks one tool each turn; the program validates the whitelist "
        "and arguments, runs the partner's agents and deterministic evidence/PDF functions, "
        "and writes fit_report.json/md, resume_draft.json, claim_checks.json, a fixed-style "
        "PDF and trace.jsonl to output/<run_id>/."
    ),
    db=get_postgres_db(),
    store_events=True,
    steps=[
        Step(name="事实预检", executor=preflight_interview),
        Step(name="补充关键事实", executor=collect_facts),
        Step(name="ReAct 简历生成", executor=react_resume_executor),
    ],
)
