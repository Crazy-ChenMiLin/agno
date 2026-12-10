"""
Preflight fact interview (spec §8.5)
====================================

先问后写：在 ReAct 生成简历之前检测关键事实是否缺失，缺则暂停请用户补充真实
事实（不自动补全），把补充内容并入事实库后再让 ReAct 生成。

- 预检只用已有工具和确定性逻辑，不生成 PDF、不写产物。
- HITL 用 agno 的 @pause(requires_user_input=True) 真正暂停 run（状态 PAUSED），
  用户回答后 workflow 才继续。
- 用户补充的事实存进一个新的事实库 JSON，并把它的路径传给 ReAct 的 profile_path。
"""

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from agno.workflow.decorators import pause
from agno.workflow.step import Step
from agno.workflow.types import StepInput, StepOutput, UserInputField

from agents.resume import jd_agent
from workflows import evidence as ev

_MAX_QUESTIONS = 6


def _as_dict(content: Any) -> dict[str, Any]:
    if hasattr(content, "model_dump"):
        return content.model_dump(exclude_none=True)
    if isinstance(content, dict):
        return content
    return {}


def _request(step_input: StepInput) -> dict[str, Any]:
    raw = step_input.input
    if hasattr(raw, "model_dump"):
        return raw.model_dump(exclude_none=True)
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError, TypeError:
            return {"jd_text": raw}
        return parsed if isinstance(parsed, dict) else {"jd_text": raw}
    return {}


def _load_facts(profile_path: str, step_input: StepInput) -> list[dict[str, Any]]:
    """载入事实库：内联 profile 优先，其次显式路径，再示例，最后附件文本。

    用户显式传入的数据比内置示例权威；否则传了事实库却仍会被示例覆盖。
    """
    facts: list[dict[str, Any]] = []
    req = _request(step_input)
    inline = req.get("profile") or {}
    facts.extend(f for f in (inline.get("facts") or []) if isinstance(f, dict))
    if facts:
        return facts

    candidates: list[Path] = []
    if profile_path:
        path = Path(profile_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / profile_path
        candidates.append(path)
    candidates.append(Path(__file__).resolve().parents[1] / "data" / "facts" / "candidate_demo.json")

    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                file_facts = data.get("facts") or data.get("fact_cards") or []
                if isinstance(file_facts, list):
                    return [f for f in file_facts if isinstance(f, dict)]
            except Exception:  # noqa: BLE001
                continue

    for file in step_input.files or []:
        content = getattr(file, "content", None)
        if isinstance(content, (bytes, bytearray)):
            try:
                text = bytes(content).decode("utf-8")
            except UnicodeDecodeError:
                continue
            facts.append({"fact_id": f"ATT-{len(facts) + 1}", "claim": text[:300], "category": "other"})
    return facts


def _must_requirement_ids(jd_text: str) -> list[dict[str, Any]]:
    """用 JD 拆解 Agent 找必须项；失败时退回文本关键词判定。"""
    try:
        result = jd_agent.run(f"拆解以下 JD，列出必须满足的要求（must_have=true）：\n\n{jd_text}")
        data = _as_dict(result.content)
        items = [item for item in (data.get("items") or []) if isinstance(item, dict) and item.get("must_have")]
        if items:
            return items
    except Exception:  # noqa: BLE001
        pass
    # 兜底：文本里含"必须/年以上/精通/强制"的短句
    fallback = []
    for line in (jd_text or "").splitlines():
        text = line.strip(" -•\t")
        if not text:
            continue
        if any(word in text for word in ("必须", "至少", "年以上", "精通", "必备", "需有")):
            fallback.append({"id": f"JD-{len(fallback) + 1:02d}", "requirement": text, "must_have": True})
    return fallback


def _terms(text: str) -> list[str]:
    """从要求描述里取有区分度的检索词。

    中文连续书写没有空格，整句当词会漏掉"本科及以上" vs "本科毕业"这种情况；
    所以对中文词做 2-4 字滑窗，英文/数字保持整词。
    """
    import re

    tokens = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z][A-Za-z0-9.+#-]{2,}|\d+\+?", text or "")
    terms: list[str] = []
    for token in tokens:
        if re.fullmatch(r"[A-Za-z0-9.+#\-]+", token):
            terms.append(token)
            continue
        for width in (4, 3, 2):
            for index in range(len(token) - width + 1):
                terms.append(token[index : index + width])
    return list(dict.fromkeys(terms))


def _missing_musts(jd_text: str, facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    corpus = "\n".join(str(f.get("claim") or f.get("raw_text") or "") for f in facts)
    squashed = ev.squash(corpus)
    requirements = _must_requirement_ids(jd_text)
    missing = []
    for req in requirements:
        desc = str(req.get("requirement") or "")
        # 保守判断：要求里任一关键词在事实库出现，就认为有相关线索，不问。
        terms = _terms(desc)
        hit = ev.quote_found(desc, corpus) or any(ev.squash(term) in squashed for term in terms)
        if hit:
            continue
        missing.append(req)
    return missing[:_MAX_QUESTIONS]


_BASE_USER_INPUT_MESSAGE = (
    "关键事实缺失，请先补充真实事实（不会自动补全，也不会先写简历）。可逐条写“JD-XX: 事实描述”，没有就写“无”。"
)
_BASE_FIELD_DESCRIPTION = "补充的事实；每行形如 JD-03: 2022.7-2023.9 主导 Python 服务重构，P99 从 900ms 降到 120ms"

# Agno 的 AgentOS HTTP 路径每次请求都会 workflow.deep_copy()，它用 Step(**kwargs)
# 重建 Step，只保留白名单属性（human_review 在其中，且是按引用共享的）。因此把
# 「补充关键事实」Step 的 human_review 注册到这里，预检时原地更新它的提示文本，
# 既能被 deep_copy 后的副本读到，也不依赖会被 deep_copy 丢弃的实例方法覆盖。
_fact_step_human_review: Any = None


def register_fact_step(step: Step) -> None:
    """注册「补充关键事实」Step，供预检时把缺失事实写进暂停提示。"""
    global _fact_step_human_review
    _fact_step_human_review = step.human_review


def _refresh_pause_prompt(questions: list[str]) -> None:
    """把本次预检发现的缺失事实写进共享的 human_review，供暂停表单显示。"""
    hr = _fact_step_human_review
    if hr is None:
        return
    if questions:
        listed = "\n".join(f"- {q}" for q in questions)
        hr.user_input_message = (
            "以下关键事实在事实库中缺失，请逐条补充真实经历/证据（不会自动补全，也不会先写简历）。"
            "确实没有的请回复“无”：\n" + listed
        )
        for field in hr.user_input_schema or []:
            field.description = (
                "对照上面列出的缺失事实补充；每行形如 JD-03: 2022.7-2023.9 主导 Python 服务重构，"
                "P99 从 900ms 降到 120ms。没有就写“无”。"
            )
    else:
        hr.user_input_message = _BASE_USER_INPUT_MESSAGE
        for field in hr.user_input_schema or []:
            field.description = _BASE_FIELD_DESCRIPTION


def preflight_interview(step_input: StepInput) -> StepOutput:
    """预检：无缺失则透传输入；有缺失则把问题写进输出，交由下一步 HITL 暂停。"""
    req = _request(step_input)
    jd_text = str(req.get("jd_text") or "").strip()
    profile_path = str(req.get("profile_path") or "")
    if not jd_text:
        _refresh_pause_prompt([])
        return StepOutput(content=req if req else step_input.input)

    facts = _load_facts(profile_path, step_input)
    missing = _missing_musts(jd_text, facts)

    questions = [
        f"【{item.get('id', '?')}】{item.get('requirement', '')}：请在事实库中补一条真实经历/证据；确实没有请回复“无”。"
        for item in missing
    ]
    _refresh_pause_prompt(questions)
    if not missing:
        return StepOutput(content=req if req else step_input.input)
    return StepOutput(content={**req, "_preflight_questions": questions})


@pause(
    name="补充关键事实",
    requires_user_input=True,
    user_input_message=_BASE_USER_INPUT_MESSAGE,
    user_input_schema=[
        UserInputField(
            name="supplement",
            field_type="str",
            description=_BASE_FIELD_DESCRIPTION,
            required=True,
        )
    ],
)
def collect_facts(step_input: StepInput) -> StepOutput:
    """HITL：把用户补充写成新的事实库文件，并合并原事实，传给 ReAct。"""
    req = _as_dict(step_input.previous_step_content)
    questions = req.pop("_preflight_questions", [])
    user_input = (step_input.additional_data or {}).get("user_input") or {}
    supplement = str(user_input.get("supplement") or "").strip()

    profile_path = str(req.get("profile_path") or "")
    facts = _load_facts(profile_path, step_input)
    next_id = len(facts) + 1
    added: list[dict[str, Any]] = []
    if supplement and supplement.lower() not in ("无", "none", "没有"):
        for line in supplement.splitlines():
            text = line.strip(" -\t")
            if not text:
                continue
            if ":" in text:
                prefix, claim = text.split(":", 1)
                claim = claim.strip()
                if claim and prefix.strip().upper().startswith("JD"):
                    text = claim
            if text.lower() in ("无", "none", "没有"):
                continue
            added.append(
                {
                    "fact_id": f"SUP-{next_id:02d}",
                    "claim": text[:500],
                    "category": "other",
                    "evidence_level": "medium",
                    "status": "active",
                    "raw_text": text[:500],
                }
            )
            next_id += 1

    merged = facts + added
    digest = hashlib.sha256(json.dumps(merged, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    tmp = Path(tempfile.gettempdir()) / f"jobfit_supplemented_{digest}.json"
    tmp.write_text(
        json.dumps({"name": "supplemented", "facts": merged}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    req["profile_path"] = str(tmp)
    req["_hitl_questions"] = questions
    req["_hitl_supplement_count"] = len(added)
    return StepOutput(content=req)


def build_collect_facts_step() -> Step:
    """构造「补充关键事实」Step，并注册其 human_review 供预检时动态更新提示。"""
    step = Step(name="补充关键事实", executor=collect_facts)
    register_fact_step(step)
    return step
