"""
ReAct Controller
================

文档 §5/§6/§11 的核心：每一轮 Reason → Act → Observe。

模型**不直接调用工具**：每轮输出结构化决策（reason + action + action_args），
控制器解析后校验工具白名单和参数，执行工具，把结果作为 observation 写回状态，
直到满足完成闸门或达到循环上限。

状态字段严格对应文档 §6：
- goal / observations / tool_history / selected_template / done_reason

完成闸门（§6）：关键要求已覆盖、事实已核验、模板已选择、PDF 已检查。
循环上限（§6）：max_steps + 连续无进展检测。
"""

import json
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from jobfit import tools
from jobfit.models import ReactStep

# 决策模型输出的结构（控制器强制解析）
DECISION_SCHEMA: dict[str, Any] = {
    "goal": "string — 当前子目标：analysis | verification | draft | pdf",
    "reason": "string — 为什么选择这个动作",
    "action": "string — 工具名（必须是注册表中的工具）或 finish",
    "action_args": "object — 工具参数（必须符合工具 schema）",
    "done_reason": "string — action=finish 时说明满足哪些完成条件",
}


class ReactDecision(BaseModel):
    goal: str = "analysis"
    reason: str = ""
    action: str = ""
    action_args: dict[str, Any] = Field(default_factory=dict)
    done_reason: str = ""


class ReactState(BaseModel):
    """文档 §6 的 ReAct 状态对象。"""

    goal: str = "analysis"
    observations: dict[str, Any] = Field(default_factory=dict)
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
    selected_template: dict[str, Any] | None = None
    done_reason: str = ""
    steps: list[ReactStep] = Field(default_factory=list)
    stalled: int = 0
    finished: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "observations": list(self.observations),
            "tool_calls": len(self.tool_history),
            "selected_template": self.selected_template,
            "done_reason": self.done_reason,
            "steps": len(self.steps),
            "finished": self.finished,
        }


# 完成闸门所需的最小证据
_GATE_KEYS = ("requirements", "matches", "draft", "pdf_check")


def gate_status(state: ReactState) -> dict[str, bool]:
    """文档 §6 完成闸门：关键要求覆盖 + 事实核验 + 模板选择 + PDF 检查。"""
    observations = state.observations
    return {
        "requirements_covered": bool(observations.get("requirements")),
        "facts_verified": bool(observations.get("matches")) and bool(observations.get("claim_checks")),
        "template_selected": state.selected_template is not None,
        "pdf_checked": bool(observations.get("pdf_check")),
    }


def is_complete(state: ReactState) -> bool:
    if not state.finished:
        return False
    return all(gate_status(state).values())


def _progress_key(decision: ReactDecision, result: dict[str, Any]) -> str:
    """连续无进展检测：相同工具 + 相同结果视为无进展。"""
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)
    return f"{decision.action}:{payload[:400]}"


def run_react(
    *,
    decide: Callable[[ReactState, list[dict[str, Any]]], ReactDecision],
    context: dict[str, Any],
    initial_goal: str = "analysis",
    max_steps: int = 24,
    stall_limit: int = 3,
) -> ReactState:
    """执行 ReAct 循环。

    decide(state, tool_schemas) -> ReactDecision
        由调用方提供，内部用模型输出结构化决策（不执行工具）。
    context: 工具执行所需的注入上下文（如 profile）。
    """
    state = ReactState(goal=initial_goal)
    last_progress = ""
    schemas = tools.tool_schemas()

    for step_index in range(1, max_steps + 1):
        started = time.time()
        try:
            decision = decide(state, schemas)
        except Exception as exc:  # noqa: BLE001 - 决策失败如实记录并终止
            state.steps.append(
                ReactStep(
                    step=step_index,
                    goal=state.goal,
                    reason="decision failed",
                    action="error",
                    error=str(exc),
                )
            )
            state.done_reason = f"决策失败：{exc}"
            return state

        state.goal = decision.goal or state.goal
        record = ReactStep(
            step=step_index,
            goal=state.goal,
            reason=decision.reason,
            action=decision.action,
            action_args=decision.action_args,
        )

        if decision.action == "finish":
            state.finished = True
            state.done_reason = decision.done_reason or "模型声明完成"
            record.observation = {"gate": gate_status(state)}
            record.elapsed_ms = int((time.time() - started) * 1000)
            state.steps.append(record)
            state.tool_history.append(
                {
                    "step": step_index,
                    "tool": "finish",
                    "args": {},
                    "result": record.observation,
                    "elapsed_ms": record.elapsed_ms,
                    "error": "",
                }
            )
            break

        try:
            result = tools.invoke(decision.action, decision.action_args, context)
            record.observation = result
            state.observations[decision.action] = result
            # 把工具结果映射为下游易用的键
            _absorb(state, decision.action, result)
        except Exception as exc:  # noqa: BLE001 - 工具失败写回 observation 而不是崩溃
            record.error = str(exc)
            record.observation = {"error": str(exc)}
            state.tool_history.append(
                {
                    "step": step_index,
                    "tool": decision.action,
                    "args": decision.action_args,
                    "result": record.observation,
                    "elapsed_ms": int((time.time() - started) * 1000),
                    "error": str(exc),
                }
            )
            record.elapsed_ms = int((time.time() - started) * 1000)
            state.steps.append(record)
            continue

        elapsed = int((time.time() - started) * 1000)
        record.elapsed_ms = elapsed
        state.steps.append(record)
        state.tool_history.append(
            {
                "step": step_index,
                "tool": decision.action,
                "args": decision.action_args,
                "result": result,
                "elapsed_ms": elapsed,
                "error": "",
            }
        )

        progress = _progress_key(decision, result)
        if progress == last_progress:
            state.stalled += 1
        else:
            state.stalled = 0
            last_progress = progress
        if state.stalled >= stall_limit:
            state.done_reason = f"连续 {stall_limit} 轮无进展，停止：{decision.action}"
            break

    if not state.done_reason:
        state.done_reason = f"达到循环上限 {max_steps}，未完成全部闸门"
    return state


def _absorb(state: ReactState, tool_name: str, result: dict[str, Any]) -> None:
    """把工具结果映射成状态里的关键键，供完成闸门消费。"""
    mapping = {
        "parse_job_requirements": "requirements",
        "search_fact_cards": "matches",
        "calculate_fit": "fit",
        "save_resume_draft": "draft",
        "verify_claim": "claim_checks",
        "render_resume_pdf": "pdf",
        "inspect_pdf_layout": "pdf_check",
    }
    key = mapping.get(tool_name)
    if key:
        if tool_name == "verify_claim":
            # 多次核验要累积，不能互相覆盖
            prior = state.observations.get("claim_checks")
            if isinstance(prior, list):
                prior.append(result)
            else:
                state.observations["claim_checks"] = [result]
        else:
            state.observations[key] = result
    if tool_name == "select_resume_template":
        state.selected_template = {
            "template_id": result["template_id"],
            "version": result["version"],
            "source": result["source"],
        }
