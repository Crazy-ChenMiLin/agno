"""
Evidence Auditing
=================

确定性证据核验层：不依赖 agno、不调用模型，只做可复现的字符串与算术判断。

流水线里所有"是否可信"的关键结论都由这里给出，而不是由 LLM 自述：

- ``quote_found``      引用的证据必须真的出现在简历原文里（防编造引文）
- ``audit_cards``      逐条核验结果按 JD 条目补全 + 降级不可信证据
- ``coverage``         覆盖率按代码统计，不采信模型自述的 summary
- ``compute_overall``  综合分按 must_have 加权复算，不采信模型自报的 overall_score
- ``draft_warnings``   草稿里的数字必须能在已核验证据中找到（防编造数字）

本模块只用 pydantic + 标准库，因此可以脱离框架单独跑测试。
"""

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["verified", "uncertain", "contradicted", "missing"]

# 核验结论的优先级：一个 JD 条目有多张卡时取最需要被看到的那个。
_VERDICT_RANK = {"contradicted": 3, "verified": 2, "uncertain": 1, "missing": 0}

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[\s\u3000,.;:!?、。，；：！？\"'“”‘’()\[\]（）【】<>《》\-—_/\\|+*#·…~]+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize(text: str) -> str:
    """NFKC 归一 + 去空白 + 小写；用于宽松比对中英文引文。"""
    if not text:
        return ""
    return _WS_RE.sub("", unicodedata.normalize("NFKC", text)).lower()


def squash(text: str) -> str:
    """在 normalize 基础上再去掉标点，容忍简历里的换行/标点差异。"""
    if not text:
        return ""
    return _PUNCT_RE.sub("", unicodedata.normalize("NFKC", text)).lower()


def quote_found(quote: str, corpus: str) -> bool:
    """引文是否真实存在于语料中。

    先用"去空白"精确比对，失败后退到"去标点"比对，避免因简历换行、
    中英文标点差异误判为编造。
    """
    if not quote or not corpus:
        return False
    quoted = normalize(quote)
    if quoted and quoted in normalize(corpus):
        return True
    loose = squash(quote)
    return bool(loose) and loose in squash(corpus)


class JdRequirement(BaseModel):
    """审计层需要的最小 JD 条目视图。"""

    id: str
    requirement: str = ""
    must_have: bool = False


class RawCard(BaseModel):
    """待审计的核验卡（来自 LLM 或上游步骤）。"""

    requirement_id: str
    fact_id: str = ""
    claim: str = ""
    evidence: str = ""
    verdict: Verdict = "uncertain"
    confidence: float = 0.0
    note: str = ""


class AuditedCard(BaseModel):
    """审计后的核验卡：多出 evidence_verbatim / llm_verdict / downgraded。"""

    requirement_id: str
    fact_id: str = ""
    claim: str = ""
    evidence: str = ""
    verdict: Verdict
    confidence: float = Field(default=0.0, ge=0, le=1)
    evidence_verbatim: bool = False
    downgraded: bool = False
    llm_verdict: Verdict | None = None
    note: str = ""


class Coverage(BaseModel):
    """按 JD 条目统计的覆盖率（代码统计，非模型自述）。"""

    total: int = 0
    verified: int = 0
    uncertain: int = 0
    contradicted: int = 0
    missing: int = 0
    downgraded: int = 0
    verified_ids: list[str] = Field(default_factory=list)
    uncertain_ids: list[str] = Field(default_factory=list)
    contradicted_ids: list[str] = Field(default_factory=list)
    missing_ids: list[str] = Field(default_factory=list)
    # uncertain + missing：需要用户补强的条目。两者含义不同，输出时必须分开说。
    unmatched_ids: list[str] = Field(default_factory=list)

    @property
    def supported_ratio(self) -> float:
        """verified 条目占比。"""
        return 0.0 if self.total == 0 else round(self.verified / self.total, 4)

    def summary(self) -> str:
        return (
            f"JD 条目 {self.total} 条：verified {self.verified} / uncertain {self.uncertain} / "
            f"contradicted {self.contradicted} / missing {self.missing}"
            f"（证据未在原文找到而降级 {self.downgraded} 条，支撑率 {self.supported_ratio:.0%}）"
        )


def audit_cards(
    cards: Sequence[RawCard],
    requirements: Sequence[JdRequirement],
    corpus: str,
) -> list[AuditedCard]:
    """审计 LLM 给出的核验卡，并补全缺失的 JD 条目。

    规则：
    - evidence 不在简历原文中 -> 不算逐字证据；若原结论是 verified，降级为 uncertain。
    - 每个 JD 条目至少要有一张卡；没有对应卡的补一张 verdict=missing。
    - 输出顺序跟随 JD 条目顺序，同一条目内保持原有先后。
    """
    audited: list[AuditedCard] = []
    for card in cards:
        verbatim = quote_found(card.evidence, corpus)
        verdict: Verdict = card.verdict
        downgraded = False
        note = card.note
        if verdict == "verified" and not verbatim:
            verdict = "uncertain"
            downgraded = True
            note = _append_note(note, "证据未在简历原文中找到，已降级为 uncertain")
        audited.append(
            AuditedCard(
                requirement_id=card.requirement_id,
                fact_id=card.fact_id,
                claim=card.claim,
                evidence=card.evidence,
                verdict=verdict,
                confidence=card.confidence,
                evidence_verbatim=verbatim,
                downgraded=downgraded,
                llm_verdict=card.verdict,
                note=note,
            )
        )

    covered = {card.requirement_id for card in audited}
    for req in requirements:
        if req.id in covered:
            continue
        audited.append(
            AuditedCard(
                requirement_id=req.id,
                verdict="missing",
                confidence=0.0,
                evidence_verbatim=False,
                llm_verdict=None,
                note=f"简历中没有任何事实支撑该要求：{req.requirement}"[:300],
            )
        )

    order = {req.id: index for index, req in enumerate(requirements)}
    audited.sort(key=lambda card: order.get(card.requirement_id, len(order)))
    return audited


def _append_note(note: str, extra: str) -> str:
    existing = (note or "").strip()
    return f"{existing} | {extra}" if existing else extra


def coverage(cards: Sequence[AuditedCard], requirements: Sequence[JdRequirement]) -> Coverage:
    """按 JD 条目统计覆盖情况。同一目多张卡时取优先级最高的结论。"""
    best: dict[str, str] = {}
    for card in cards:
        current = best.get(card.requirement_id)
        if current is None or _VERDICT_RANK[card.verdict] > _VERDICT_RANK[current]:
            best[card.requirement_id] = card.verdict

    result = Coverage(total=len(requirements))
    for req in requirements:
        verdict = best.get(req.id, "missing")
        if verdict not in _VERDICT_RANK:
            verdict = "missing"
        setattr(result, verdict, getattr(result, verdict) + 1)
        getattr(result, f"{verdict}_ids").append(req.id)
        if verdict in ("missing", "uncertain"):
            result.unmatched_ids.append(req.id)
    result.downgraded = sum(1 for card in cards if card.downgraded)
    return result


def compute_overall(
    rows: Sequence[tuple[str, int]],
    requirements: Sequence[JdRequirement],
) -> int:
    """按 must_have 双权重复算综合分。

    rows 是 (requirement_id, score) 列表；JD 中存在但未被打分的条目按 0 分计入，
    以免漏答反而抬高总分。
    """
    weights = {req.id: (2 if req.must_have else 1) for req in requirements}
    scores = {requirement_id: score for requirement_id, score in rows}
    if not weights:
        return 0
    total_weight = 0
    weighted_sum = 0
    for req_id, weight in weights.items():
        score = max(0, min(100, scores.get(req_id, 0)))
        weighted_sum += score * weight
        total_weight += weight
    return 0 if total_weight == 0 else round(weighted_sum / total_weight)


def normalize_requirements(items: Sequence[dict]) -> tuple[list[dict], list[str]]:
    """规整 JD 条目：按顺序重编号 + 确定性去重。

    模型每次拆解的条目数和 id 都可能漂移（同一份 JD 三次跑出 10/12/12 条）。
    这里把能由代码决定的部分固定下来：

    - id 一律重编为 JD-01..JD-N（跟随输入顺序），下游引用不再依赖模型起名；
    - 归一化文本相同（或互为包含）的条目只保留第一条，重复项记录原因。

    返回 (规整后的条目列表, 被去掉的重复条目描述列表)。
    """
    normalized: list[dict] = []
    dropped: list[str] = []
    seen: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        requirement = str(item.get("requirement") or "").strip()
        if not requirement:
            dropped.append(f"空 requirement（原 {item.get('id')}）")
            continue
        key = squash(requirement)
        # 只丢弃被已保留条目包含（或等值）的新条目：更具体的条目在前者之后出现时保留。
        duplicate_of = next((index for index, prior in enumerate(seen) if key and (key == prior or key in prior)), None)
        if duplicate_of is not None:
            dropped.append(f"{requirement}（与「{normalized[duplicate_of]['requirement']}」重复）")
            continue
        seen.append(key)
        cleaned = dict(item)
        cleaned["id"] = f"JD-{len(normalized) + 1:02d}"
        cleaned["requirement"] = requirement
        normalized.append(cleaned)
    return normalized, dropped


class ScoreAudit(BaseModel):
    """评分审计：综合分由代码复算，并与模型自报值对比。"""

    computed_overall: int = 0
    llm_overall: int | None = None
    mismatch: bool = False
    missing_scored_ids: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        text = f"综合分（代码复算）{self.computed_overall}"
        if self.llm_overall is not None:
            text += f"，模型自报 {self.llm_overall}"
            if self.mismatch:
                text += "（不一致，以代码复算为准）"
        if self.missing_scored_ids:
            text += f"，未评分的 JD 条目：{', '.join(self.missing_scored_ids)}"
        return text


def audit_score(
    rows: Sequence[tuple[str, int]],
    requirements: Sequence[JdRequirement],
    llm_overall: int | None = None,
) -> ScoreAudit:
    """复算综合分，并列出模型漏评的 JD 条目。"""
    known = {req.id for req in requirements}
    scored = [(req_id, score) for req_id, score in rows if req_id in known]
    computed = compute_overall(scored, requirements)
    return ScoreAudit(
        computed_overall=computed,
        llm_overall=llm_overall,
        mismatch=llm_overall is not None and llm_overall != computed,
        missing_scored_ids=sorted(known - {req_id for req_id, _ in scored}),
    )


def numbers_in(text: str) -> set[str]:
    """抽出文本中的数字（含小数），用于防编造数字。"""
    return {token for token in _NUMBER_RE.findall(text or "") if len(token) >= 2 or "." in token}


def draft_warnings(
    draft: BaseModel | dict,
    cards: Sequence[AuditedCard],
    requirements: Sequence[JdRequirement],
    corpus: str,
) -> list[str]:
    """检查草稿是否可以追溯到简历与已核验证据。

    - 引用了不存在或未通过核验的 JD 条目
    - 草稿里出现简历原文中根本没有的数字（防编造数字）

    数字白名单用简历全文而不是被引用的片段：简历里真实存在但没被某条证据
    引用的数字不算编造，只有原文中压根没有的数字才是。
    """
    if isinstance(draft, BaseModel):
        data = draft.model_dump(exclude_none=True)
    elif isinstance(draft, dict):
        data = draft
    else:
        return []

    verified = [card for card in cards if card.verdict == "verified"]
    verified_ids = {card.requirement_id for card in verified}
    known_ids = {req.id for req in requirements}
    warnings: list[str] = []

    referenced: list[str] = []
    bullets: list[str] = []
    for key in ("experience", "projects"):
        for item in data.get(key) or []:
            if not isinstance(item, dict):
                continue
            referenced.extend(str(x) for x in item.get("matched_requirements") or [])
            bullets.extend(str(point) for point in item.get("points") or [])
    bullets.extend(str(skill) for skill in data.get("skills") or [])
    if data.get("summary"):
        bullets.append(str(data["summary"]))
    if data.get("headline"):
        bullets.append(str(data["headline"]))

    for req_id in dict.fromkeys(referenced):
        if req_id not in known_ids:
            warnings.append(f"草稿引用了不存在的 JD 条目 {req_id}")
        elif req_id not in verified_ids:
            warnings.append(f"草稿引用了未通过核验的 JD 条目 {req_id}")

    allowed = numbers_in(corpus) | numbers_in(" ".join(f"{c.claim} {c.evidence}" for c in verified))
    drafted: set[str] = set()
    for bullet in bullets:
        drafted |= numbers_in(bullet)
    fabricated = sorted(drafted - allowed)
    if fabricated:
        warnings.append(f"草稿中的数字在简历原文中找不到：{', '.join(fabricated)}")

    if not verified and bullets:
        warnings.append("没有任何 verified 证据，但草稿仍包含内容")
    return warnings
