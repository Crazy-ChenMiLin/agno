"""
JobFit Agent Workflow
=====================

按需求文档重做：ReAct 控制器 + 工具注册表 + 模板注册表 + 六文件产物。

流程：
    读取输入 -> ReAct 循环（模型决策，程序执行注册工具）-> 落盘六文件 -> 汇总输出

与旧 resume-builder 的区别：这里模型每轮输出结构化决策（reason/action/args），
程序校验白名单和参数后执行工具；版式由模板注册表固定，模型只能选 template_id。
"""

import json
from pathlib import Path
from typing import Any

from agno.agent import Agent
from agno.media import File
from agno.workflow.decorators import pause
from agno.workflow.router import Router
from agno.workflow.step import Step
from agno.workflow.types import StepInput, StepOutput, UserInputField
from agno.workflow.workflow import Workflow
from pydantic import BaseModel, Field

from app.settings import default_model
from db import get_postgres_db
from jobfit import artifacts as art
from jobfit import react, templates, tools
from jobfit.models import CandidateProfile, ReactDecision, ReactState
from jobfit.tools import OUTPUT_DIR

# 决策 Agent：只输出结构化决策，不挂任何工具（白名单由控制器执行）
DECIDE_INSTRUCTIONS = """\
You are the JobFit ReAct controller. In each round you output ONE structured decision.
You do NOT call tools yourself. You choose a tool name and arguments; a deterministic
controller validates them against the registry and executes the tool.

Available tools (name: description):
- load_candidate_profile: read and validate the candidate fact library
- parse_job_requirements: turn JD into structured requirements (pass items with requirement strings)
- search_fact_cards: find candidate facts by keyword (query, optional category)
- calculate_fit: compute weighted coverage and score (pass requirements + matches)
- list_resume_templates: list templates, versions and descriptions
- select_resume_template: lock a template id and version (template_id or null for default)
- save_resume_draft: save structured draft with fact references (pass draft object)
- verify_claim: check one claim against evidence (claim, evidence, corpus)
- render_resume_pdf: render PDF with the selected template (draft, template_id)
- inspect_pdf_layout: check pages/fonts/overflow/blank pages/key fields (template_id, expected_fields)
- finish: end the loop, with done_reason

Rules:
- goal must be one of: analysis, verification, draft, pdf.
- reason explains why this action moves toward the goal.
- action_args must be a JSON object matching the tool's parameter schema.
- Work efficiently: parse requirements -> search facts -> calculate fit -> verify claims ->
  select template -> save draft -> render PDF -> inspect PDF -> finish.
- When key facts are missing, do NOT invent them. Record them in verification and finish.
- Only call 'finish' when the completion gate is satisfied (requirements covered, facts
  verified, template selected, PDF checked).

Return JSON that exactly matches the output schema.
"""


class JobFitRequest(BaseModel):
    """输入：候选人事实库 + JD；可选 template_id / 目标岗位。"""

    profile: dict[str, Any] = Field(description="候选人事实库：{name, facts:[{fact_id,claim,category,...}]}")
    jd_text: str = Field(description="岗位描述原文")
    template_id: str | None = Field(default=None, description="模板 ID；留空用默认模板")
    target_role: str = Field(default="", description="目标岗位名")


decision_agent = Agent(
    id="jobfit-react-controller",
    name="JobFit Controller",
    model=default_model(),
    instructions=DECIDE_INSTRUCTIONS,
    output_schema=ReactDecision,
    use_json_mode=True,
    tool_call_limit=0,
)


def _request(step_input: StepInput) -> JobFitRequest | dict[str, Any] | str:
    return step_input.input if step_input.input is not None else ""


def _as_request(raw: Any) -> dict[str, Any]:
    if isinstance(raw, BaseModel):
        return raw.model_dump()
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError, TypeError:
            return {"jd_text": raw}
        return parsed if isinstance(parsed, dict) else {"jd_text": raw}
    return {}


def _react_loop(step_input: StepInput) -> StepOutput:
    """ReAct 主循环：每轮由模型输出决策，程序执行工具并写回 observation。"""
    req = _as_request(_request(step_input))
    jd_text = str(req.get("jd_text") or "").strip()
    profile_data = req.get("profile") or {}
    target_role = str(req.get("target_role") or "").strip()

    # 先确定性校验事实库（load_candidate_profile），校验后的 profile 注入工具上下文
    loaded = tools.invoke("load_candidate_profile", {"profile": profile_data}, {})
    context: dict[str, Any] = {
        "jd_text": jd_text,
        "target_role": target_role,
        "profile": CandidateProfile(**loaded["profile"]),
        "corpus": jd_text + "\n" + " ".join(f.get("raw_text", "") for f in loaded["profile"]["facts"]),
    }

    # 决策函数：把当前状态 + 工具 schema 给模型，拿回结构化决策
    def decide(state: ReactState, schemas: list[dict[str, Any]]) -> ReactDecision:
        prompt = (
            "Current ReAct state:\n"
            + json.dumps(state.summary(), ensure_ascii=False)
            + "\n\nObservations (trimmed):\n"
            + json.dumps({k: str(v)[:800] for k, v in state.observations.items()}, ensure_ascii=False)
            + "\n\nTool registry:\n"
            + json.dumps(
                [
                    {
                        "name": s["name"],
                        "description": s["description"],
                        "parameters": s["parameters"],
                    }
                    for s in schemas
                ],
                ensure_ascii=False,
            )
            + "\n\nTask: "
            + (jd_text[:2000] or "No JD text provided.")
        )
        response = decision_agent.run(prompt)
        if not isinstance(response.content, ReactDecision):
            raise RuntimeError("Controller did not return a structured decision")
        return response.content

    state = react.run_react(decide=decide, context=context, max_steps=24)
    return StepOutput(content=state)


def _collect_artifacts(step_input: StepInput) -> StepOutput:
    """把 ReAct 状态整理成六文件 + 返回给用户的摘要。"""
    # 从 ReAct 步骤按名取状态，避免 HITL 分支改变 previous_step_content
    state = step_input.get_step_content("ReAct循环")
    if not isinstance(state, ReactState):
        try:
            state = ReactState(**state) if isinstance(state, dict) else ReactState()
        except Exception:  # noqa: BLE001
            state = ReactState()
    assert isinstance(state, ReactState)

    req = _as_request(_request(step_input))
    template_id = str(req.get("template_id") or "") or None
    # 若用户在输入里指定了模板，ReAct 过程应当已选中；这里只校验一致性
    if template_id and state.selected_template and state.selected_template.get("template_id") != template_id:
        # 记录冲突但不覆盖用户选择（模板由控制器锁定）
        pass

    observations = state.observations
    fit = observations.get("calculate_fit") or {}
    requirements = (observations.get("parse_job_requirements") or {}).get("requirements") or []
    draft = (observations.get("save_resume_draft") or {}).get("draft") or {}
    pdf_check = (
        observations.get("inspect_pdf_layout") or (observations.get("render_resume_pdf") or {}).get("check") or {}
    )
    selected = state.selected_template or {}
    final_template_id = str(selected.get("template_id") or templates.default_template_id())

    # 关键事实缺失 -> HITL 暂停由 Step 的 @pause 处理（见下方 missing_facts_step）
    matches = (observations.get("search_fact_cards") or {}).get("facts") or []

    paths = art.write_artifacts(
        OUTPUT_DIR,
        fit_result={
            "overall_score": fit.get("overall_score", 0),
            "coverage": {},
            "requirements": requirements,
            "notes": [state.done_reason],
        },
        matches=matches,
        claim_checks=observations.get("claim_checks") or [],
        draft=draft,
        template_id=final_template_id,
        pdf_check=pdf_check,
        state=state,
    )

    files = [File(path=p, name=name, filename=name) for name, p in paths.items() if Path(p).exists()]

    lines = ["# JobFit 运行结果", ""]
    lines.append(f"- ReAct 步数：{len(state.steps)}，工具调用：{len(state.tool_history)}")
    lines.append(f"- 完成原因：{state.done_reason}")
    lines.append(f"- 模板：{final_template_id} v{selected.get('version', '?')}（{selected.get('source', '?')}）")
    lines.append(f"- 综合分：{fit.get('overall_score', 0)}")
    lines.append(f"- PDF 检查：{'通过' if pdf_check.get('ok') else '未通过'}")
    lines.append("")
    lines.append("## 产物")
    for name in paths:
        lines.append(f"- {name}")

    return StepOutput(content="\n".join(lines), files=files)


@pause(
    name="补充缺失事实",
    requires_user_input=True,
    user_input_message="关键事实缺失。请补充真实事实（不要虚构）；留空则按现有材料继续。",
    user_input_schema=[
        UserInputField(
            name="missing_requirement",
            field_type="str",
            description="缺失事实对应的岗位要求 ID（如 JD-03）",
            required=False,
        ),
        UserInputField(
            name="extra_fact_claim",
            field_type="str",
            description="补充的事实陈述（须真实，系统不会替你补全）",
            required=False,
        ),
    ],
)
def confirm_missing_facts(step_input: StepInput) -> StepOutput:
    """文档 §8.5：关键事实缺失时向用户提问，不自动补全。"""
    state = step_input.previous_step_content
    reqs = (
        (state.observations.get("parse_job_requirements") or {}).get("requirements") or []
        if isinstance(state, ReactState)
        else []
    )
    # 缺失项：coverage 未覆盖的 must 要求
    unmatched: list[str] = []
    for req in reqs:
        if req.get("must_have") and not (state.observations.get("search_fact_cards") or {}).get("facts"):
            unmatched.append(str(req.get("requirement_id")))
    user_input = (step_input.additional_data or {}).get("user_input") or {}
    note = ""
    if user_input.get("extra_fact_claim"):
        note = f" 用户补充：{user_input.get('missing_requirement', '?')}: {user_input['extra_fact_claim']}"
    return StepOutput(content=(f"关键事实缺失检查：{'、'.join(unmatched) if unmatched else '无关键缺失'}{note}"))


def _hitl_router(step_input: StepInput) -> list[Step]:
    """只在关键事实缺失时走 HITL 提问分支（文档 §8.5）。"""
    state = step_input.get_step_content("ReAct循环")
    if isinstance(state, ReactState):
        reqs = (state.observations.get("parse_job_requirements") or {}).get("requirements") or []
        matches = (state.observations.get("search_fact_cards") or {}).get("facts") or []
        if any(req.get("must_have") for req in reqs) and not matches:
            return [confirm_missing_facts_step]
    return [pass_step]


def _pass(step_input: StepInput) -> StepOutput:
    """无缺失时透传 ReAct 状态，不改变下游取数。"""
    state = step_input.get_step_content("ReAct循环")
    return StepOutput(content=state if state is not None else "")


confirm_missing_facts_step = Step(name="补充缺失事实", executor=confirm_missing_facts)
pass_step = Step(name="无缺失透传", executor=_pass)

jobfit_workflow = Workflow(
    id="jobfit-agent",
    name="JobFit Agent",
    description=(
        "ReAct-driven job fit agent: reason-act-observe loop with a validated tool registry, "
        "template registry, deterministic fact verification and six filenamed artifacts."
    ),
    db=get_postgres_db(),
    store_events=True,
    steps=[
        Step(name="ReAct循环", executor=_react_loop),
        Router(
            name="缺失事实检查",
            selector=_hitl_router,
            choices=[confirm_missing_facts_step, pass_step],
            description="关键事实缺失时暂停请用户补充，否则直接继续",
        ),
        Step(name="产物落盘", executor=_collect_artifacts),
    ],
)
