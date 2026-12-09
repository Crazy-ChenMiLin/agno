"""
JobFit Tool Registry
====================

文档 §10 的十个工具全部在这里实现为确定性函数。

ReAct 控制器只允许调用注册表中的工具（白名单），并用 pydantic 校验参数——
模型永远不能编造工具或参数。工具结果作为 observation 写回状态。

工具本身不做模型调用：语义判断（拆解、匹配理由、草稿措辞）由控制器步骤的
模型产出，工具负责确定性部分（读取、检索、计算、渲染、检查）。
"""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from jobfit import templates
from jobfit.models import (
    CandidateProfile,
    FactCard,
    JobRequirement,
    ResumeDraft,
)
from workflows import evidence as ev

# 产物输出目录（文档 §12 六个文件）
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "jobfit_output"


# ---------- 工具参数 schema（白名单 + 参数校验）----------


class LoadProfileArgs(BaseModel):
    profile: dict[str, Any]


class ParseRequirementsArgs(BaseModel):
    jd_text: str = ""
    items: list[dict[str, Any]] = Field(default_factory=list)


class SearchFactsArgs(BaseModel):
    query: str = ""
    category: str = ""


class CalculateFitArgs(BaseModel):
    requirements: list[dict[str, Any]] = Field(default_factory=list)
    matches: list[dict[str, Any]] = Field(default_factory=list)


class ListTemplatesArgs(BaseModel):
    pass


class SelectTemplateArgs(BaseModel):
    template_id: str | None = None


class SaveDraftArgs(BaseModel):
    draft: dict[str, Any]


class VerifyClaimArgs(BaseModel):
    claim: str
    evidence: str = ""
    corpus: str = ""


class RenderPdfArgs(BaseModel):
    draft: dict[str, Any]
    template_id: str
    output_dir: str = ""


class InspectPdfArgs(BaseModel):
    template_id: str
    expected_fields: list[str] = Field(default_factory=list)
    output_dir: str = ""
    check: dict[str, Any] | None = None


# ---------- 工具实现（确定性）----------


def load_candidate_profile(args: LoadProfileArgs) -> dict[str, Any]:
    """读取并校验事实库：识别教育/项目/实习/技能/偏好。"""
    data = args.profile
    raw_facts = data.get("facts") or data.get("fact_cards") or []
    facts: list[FactCard] = []
    seen: set[str] = set()
    for raw in raw_facts:
        if not isinstance(raw, dict):
            continue
        fid = str(raw.get("fact_id") or raw.get("id") or "").strip()
        claim = str(raw.get("claim") or "").strip()
        if not fid or not claim or fid in seen:
            continue
        seen.add(fid)
        facts.append(
            FactCard(
                fact_id=fid,
                claim=claim,
                category=raw.get("category") or "other",
                evidence_level=raw.get("evidence_level") or "medium",
                status=raw.get("status") or "active",
                raw_text=str(raw.get("raw_text") or ""),
                period=str(raw.get("period") or ""),
                tags=list(raw.get("tags") or []),
            )
        )
    profile = CandidateProfile(
        name=str(data.get("name") or ""),
        contact=dict(data.get("contact") or {}),
        preferences=dict(data.get("preferences") or {}),
        facts=facts,
    )
    return {"profile": profile.model_dump(), "fact_count": len(facts)}


def parse_job_requirements(args: ParseRequirementsArgs) -> dict[str, Any]:
    """把岗位文本/模型拆解结果转成结构化要求，id 由代码重编、去重。"""
    items = args.items
    normalized, dropped = ev.normalize_requirements(items)
    requirements = [
        JobRequirement(
            requirement_id=item["id"],
            kind=item.get("kind") or ("must" if item.get("must_have") else "nice"),
            description=item.get("requirement") or "",
            weight=float(item.get("weight") or (2.0 if item.get("must_have") else 1.0)),
            keywords=list(item.get("keywords") or []),
            must_have=bool(item.get("must_have") or item.get("kind") == "must"),
        ).model_dump()
        for item in normalized
    ]
    return {"requirements": requirements, "dropped_duplicates": dropped, "count": len(requirements)}


def search_fact_cards(profile: CandidateProfile, args: SearchFactsArgs) -> dict[str, Any]:
    """按技能/项目/职责关键词检索事实（确定性关键词打分 + evidence_level 排序）。"""
    if not profile.facts:
        return {"facts": [], "count": 0}
    terms = [t for t in re.split(r"[\s,，、/]+", args.query) if t]
    level_rank = {"strong": 3, "medium": 2, "weak": 1, "none": 0}
    scored: list[tuple[float, FactCard]] = []
    for card in profile.facts:
        if card.status != "active":
            continue
        if args.category and card.category != args.category:
            continue
        haystack = " ".join([card.claim, card.raw_text, " ".join(card.tags)])
        hits = sum(1 for term in terms if term and term.lower() in haystack.lower())
        score = hits + level_rank[card.evidence_level] * 0.01
        if hits:
            scored.append((score, card))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return {"facts": [card.model_dump() for _, card in scored[:10]], "count": len(scored)}


def calculate_fit(args: CalculateFitArgs) -> dict[str, Any]:
    """按固定权重计算覆盖率和匹配分（确定性，不采信模型自报）。"""
    requirements = [
        ev.JdRequirement(
            id=str(r["requirement_id"]),
            requirement=str(r.get("description") or r.get("requirement") or ""),
            must_have=bool(r.get("must_have") or r.get("kind") == "must"),
        )
        for r in args.requirements
        if r.get("requirement_id")
    ]
    rows: list[tuple[str, int]] = []
    for match in args.matches:
        rid = str(match.get("requirement_id") or "")
        try:
            score = int(match.get("score", 0))
        except TypeError, ValueError:
            score = 0
        if rid:
            rows.append((rid, score))
    audit = ev.audit_score(rows, requirements)
    # 兼容旧审计层（weight 缺省：must=2，其余=1）
    overall = ev.compute_overall(rows, requirements)
    return {
        "overall_score": overall,
        "llm_overall": audit.llm_overall,
        "mismatch": audit.mismatch,
        "missing_scored_ids": audit.missing_scored_ids,
        "requirement_count": len(requirements),
    }


def list_resume_templates(_: ListTemplatesArgs) -> dict[str, Any]:
    return {"templates": templates.list_templates(), "default": templates.default_template_id()}


def select_resume_template(args: SelectTemplateArgs) -> dict[str, Any]:
    spec, source = templates.resolve_template(args.template_id)
    return {"template_id": spec.template_id, "version": spec.version, "source": source, "spec": spec.model_dump()}


def save_resume_draft(args: SaveDraftArgs) -> dict[str, Any]:
    draft = ResumeDraft(**args.draft)
    return {"draft": draft.model_dump()}


def verify_claim(args: VerifyClaimArgs) -> dict[str, Any]:
    """核验单条表述是否有事实支持：引文必须逐字存在于语料。"""
    verbatim = ev.quote_found(args.evidence or args.claim, args.corpus)
    verdict = "verified" if verbatim and args.evidence else ("uncertain" if verbatim else "missing")
    return {"verdict": verdict, "evidence_verbatim": verbatim, "claim": args.claim, "evidence": args.evidence}


def render_resume_pdf(args: RenderPdfArgs) -> dict[str, Any]:
    """按选定模板生成固定样式 PDF（确定性渲染器）。"""
    from jobfit.renderer import render_with_template

    spec = templates.get_spec(args.template_id)
    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    result = render_with_template(args.draft, spec, out_dir)
    return result


def inspect_pdf_layout(args: InspectPdfArgs) -> dict[str, Any]:
    """检查页数、字体、溢出、空白页和关键文字。"""
    from jobfit.renderer import inspect_pdf

    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    path = out_dir / f"resume_{args.template_id}.pdf"
    check_data = args.check or {}
    return inspect_pdf(path, templates.get_spec(args.template_id), args.expected_fields, check_data).model_dump()


# ---------- 注册表 ----------


class Tool(BaseModel):
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[..., dict[str, Any]]
    needs: tuple[str, ...] = ()  # 由控制器注入的上下文字段名


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            name="load_candidate_profile",
            description="读取并校验候选人事实库",
            args_model=LoadProfileArgs,
            fn=load_candidate_profile,
        ),
        Tool(
            name="parse_job_requirements",
            description="把 JD 转成结构化要求并去重编号",
            args_model=ParseRequirementsArgs,
            fn=parse_job_requirements,
        ),
        Tool(
            name="search_fact_cards",
            description="按关键词检索候选人事实",
            args_model=SearchFactsArgs,
            fn=search_fact_cards,
            needs=("profile",),
        ),
        Tool(
            name="calculate_fit",
            description="按固定权重计算覆盖率和匹配分",
            args_model=CalculateFitArgs,
            fn=calculate_fit,
        ),
        Tool(
            name="list_resume_templates",
            description="返回可选模板、描述和版本",
            args_model=ListTemplatesArgs,
            fn=list_resume_templates,
        ),
        Tool(
            name="select_resume_template",
            description="记录用户选择并锁定模板版本",
            args_model=SelectTemplateArgs,
            fn=select_resume_template,
        ),
        Tool(
            name="save_resume_draft",
            description="保存带事实引用的结构化草稿",
            args_model=SaveDraftArgs,
            fn=save_resume_draft,
        ),
        Tool(
            name="verify_claim", description="核验单条表述是否有事实支持", args_model=VerifyClaimArgs, fn=verify_claim
        ),
        Tool(
            name="render_resume_pdf",
            description="按选定模板生成固定样式 PDF",
            args_model=RenderPdfArgs,
            fn=render_resume_pdf,
        ),
        Tool(
            name="inspect_pdf_layout",
            description="检查页数、字体、溢出、空白页和关键字段",
            args_model=InspectPdfArgs,
            fn=inspect_pdf_layout,
        ),
    ]
}


def tool_names() -> list[str]:
    return list(TOOLS)


def invoke(name: str, args: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """白名单 + 参数校验 + 执行。模型只能调用注册表中的工具。"""
    if name not in TOOLS:
        raise ValueError(f"Tool '{name}' is not in the registry. Allowed: {', '.join(tool_names())}")
    tool = TOOLS[name]
    try:
        validated = tool.args_model(**(args or {}))
    except ValidationError as exc:
        raise ValueError(f"Invalid arguments for '{name}': {exc}") from exc
    # needs 中的上下文字段位于参数对象之前（与工具函数签名一致）
    leading = [context[key] for key in tool.needs if key in context]
    return tool.fn(*leading, validated)


def tool_schemas() -> list[dict[str, Any]]:
    """给 ReAct 决策模型看的注册表描述（名称 + 参数 schema）。"""
    return [
        {
            "name": name,
            "description": tool.description,
            "parameters": tool.args_model.model_json_schema(),
        }
        for name, tool in TOOLS.items()
    ]
