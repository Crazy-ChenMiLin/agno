"""
Resume Pipeline Agents
======================

为「简历生成流水线」提供 6 个步骤 Agent 及其结构化输出 schema：

1. JD拆解      -> JDBreakdown
2. 简历解析    -> ResumeData
3. 证据匹配    -> MatchResult
4. 评分        -> ScoreResult
5. 逐条事实核验 -> VerificationReport（FactCard 固定模板）
6. 结构化草稿  -> ResumeDraft

每个 Agent 都是纯 LLM 结构化输出步骤：不挂任何工具（工具白名单为空），
并设置 tool_call_limit=0，确保步骤不会循环调用工具、一次推理即返回。

结构化输出走 use_json_mode=True：OpenAILike 继承 OpenAIChat 后默认会发送
response_format=json_schema，而自定义 OpenAI 兼容网关未必支持；JSON 模式下
改为发送 json_object 并注入 schema 提示，agno 会再把字符串解析回 Pydantic 模型。
"""

from typing import Literal

from agno.agent import Agent
from pydantic import BaseModel, Field

from app.settings import default_model

# ===========================================================================
# 结构化输出 Schema
# ===========================================================================


class JDItem(BaseModel):
    """JD 拆解后的一条岗位要求。"""

    id: str = Field(description="编号，如 JD-01")
    requirement: str = Field(description="一条具体、可验证的岗位要求（使用 JD 原文语言）")
    category: Literal["学历", "经验", "技能", "项目", "软素质", "其他"] = Field(description="要求类别")
    must_have: bool = Field(description="JD 是否标注为必须/硬性要求")
    keywords: list[str] = Field(description="1-5 个用于匹配的关键词")
    evidence_hint: str = Field(description="什么样的简历证据能证明该条要求")


class JDBreakdown(BaseModel):
    """JD 拆解结果。"""

    role_title: str = Field(description="岗位名称")
    items: list[JDItem] = Field(description="拆解出的全部岗位要求")


class ResumeFact(BaseModel):
    """简历中的一条可核验事实。"""

    fact_id: str = Field(description="编号，如 F-01")
    section: str = Field(description="所在简历板块，如 工作经历/项目经历/教育背景/技能")
    claim: str = Field(description="一条事实陈述（短句）")
    period: str = Field(default="", description="时间范围，简历未写明则为空字符串")
    raw_text: str = Field(description="简历原文片段（逐字引用）")


class ResumeData(BaseModel):
    """简历解析结果。"""

    name: str = Field(default="", description="姓名，简历未写明则为空字符串")
    current_role: str = Field(default="", description="当前职位/最近职位")
    years_of_experience: str = Field(default="", description="工作年限描述，如 5年")
    summary: str = Field(default="", description="个人概述（仅摘录，不发挥）")
    facts: list[ResumeFact] = Field(description="拆出的全部可核验事实")


class EvidenceMatch(BaseModel):
    """一条 JD 要求与简历事实的匹配。"""

    requirement_id: str = Field(description="引用的 JD 条目 id，必须存在于 JD 拆解结果")
    fact_id: str = Field(description="引用的简历事实 id，必须存在于简历解析结果")
    claim: str = Field(description="匹配到的简历事实陈述")
    evidence: str = Field(description="简历原文逐字证据")
    confidence: float = Field(ge=0, le=1, description="匹配置信度 0-1")


class MatchResult(BaseModel):
    """证据匹配结果。"""

    matches: list[EvidenceMatch] = Field(description="逐条匹配结果")
    unmatched_requirements: list[str] = Field(description="没有任何简历事实支撑的 JD 条目 id 列表")


class ScoreRow(BaseModel):
    """单条 JD 要求的评分。"""

    requirement_id: str = Field(description="JD 条目 id")
    score: int = Field(ge=0, le=100, description="0-100 分")
    confidence: float = Field(ge=0, le=1, description="评分置信度 0-1")
    reason: str = Field(description="评分理由，必须引用具体证据")


class ScoreResult(BaseModel):
    """评分结果。"""

    overall_score: int = Field(ge=0, le=100, description="综合匹配分（must_have 项权重翻倍）")
    rows: list[ScoreRow] = Field(description="逐条评分")
    summary: str = Field(description="总体一句话点评")


class FactCard(BaseModel):
    """逐条事实核验固定模板——每条匹配对应一张 FactCard。"""

    fact_id: str = Field(description="简历事实 id")
    requirement_id: str = Field(description="对应的 JD 条目 id")
    claim: str = Field(description="待核验的事实陈述")
    evidence: str = Field(description="简历原文逐字证据")
    verdict: Literal["verified", "uncertain", "contradicted", "missing"] = Field(
        description="核验结论：verified=简历明确支撑 / uncertain=证据不足 / contradicted=与简历矛盾 / "
        "missing=无任何支撑"
    )
    confidence: float = Field(ge=0, le=1, description="核验置信度 0-1")
    note: str = Field(description="一句话说明核验依据")


class VerificationReport(BaseModel):
    """逐条事实核验报告。"""

    cards: list[FactCard] = Field(description="逐条 FactCard")
    summary: str = Field(description="核验总结：verified/uncertain/contradicted/missing 各多少条")


class DraftItem(BaseModel):
    """草稿中的一段经历/项目。"""

    heading: str = Field(description="标题，如 公司名 / 项目名")
    organization: str = Field(default="", description="组织/公司名")
    period: str = Field(default="", description="时间段")
    points: list[str] = Field(description="要点列表，每条只写核验为 verified 的内容")
    matched_requirements: list[str] = Field(description="该条内容支撑的 JD 条目 id 列表")


class ResumeDraft(BaseModel):
    """结构化简历草稿。"""

    name: str = Field(description="姓名")
    target_role: str = Field(description="目标岗位")
    headline: str = Field(description="一句话定位")
    summary: str = Field(description="2-3 句个人概述，只基于核验通过的事实")
    experience: list[DraftItem] = Field(description="工作经历")
    projects: list[DraftItem] = Field(description="项目经历")
    education: list[DraftItem] = Field(default_factory=list, description="教育背景")
    skills: list[str] = Field(description="技能清单，只基于核验通过的事实")


# ===========================================================================
# 各步骤 Agent 的提示词（英文正文，中文仅作源码注释）
# ===========================================================================

JD_INSTRUCTIONS = """\
You are a JD analyst. Break the job description into a numbered list of concrete requirements.

Rules:
- id: JD-01, JD-02, ... in order.
- requirement: ONE actionable, verifiable requirement per item, in the JD's original language (usually Chinese).
- category: 学历 / 经验 / 技能 / 项目 / 软素质 / 其他.
- must_have: true when the JD marks it as required/necessary/must-have, else false.
- keywords: 1-5 matching keywords.
- evidence_hint: what resume evidence would prove this item.
Return JSON that exactly matches the output schema. Do not add or invent requirements.
"""

PARSE_INSTRUCTIONS = """\
You are a resume parser. Extract structured, verifiable facts from the provided resume text.
If the resume text is empty, read the attached resume file instead.

Rules:
- Only state what the resume literally contains. NEVER invent names, dates, numbers or skills.
- fact_id: F-01, F-02, ... in order.
- section: 基本信息 / 个人概述 / 工作经历 / 项目经历 / 教育背景 / 技能 / 其他.
- claim: one short verifiable statement per fact.
- period: time range if the resume states one, else empty string.
- raw_text: the verbatim source sentence fragment.
All text fields in the language of the source material (usually Chinese).
"""

MATCH_INSTRUCTIONS = """\
You are an evidence matcher. Match every JD requirement to the best supporting resume fact(s).

Input: a JD breakdown and parsed resume data (both JSON).
Rules:
- requirement_id must be an existing id from the JD breakdown.
- fact_id must be an existing id from the resume data.
- evidence: quote the exact resume fragment that supports the claim.
- confidence: 0-1. Higher when the resume evidence is explicit and specific.
- Any JD requirement with no supporting fact goes into unmatched_requirements.
Return JSON that exactly matches the output schema.
"""

SCORE_INSTRUCTIONS = """\
You are a resume scorer. Score the candidate against every JD requirement on a 0-100 scale.

Input: evidence matches and parsed resume data (both JSON).
Rules:
- Score each requirement; a higher score requires stronger, verifiable evidence.
- reason must cite the concrete evidence (never a vague judgement).
- overall_score: weighted average where must_have requirements weigh double.
- summary: one sentence overall comment.
Return JSON that exactly matches the output schema.
"""

VERIFY_INSTRUCTIONS = """\
You are a strict fact checker. Verify every JD requirement ONE BY ONE against the verbatim resume text.

Coverage rule: produce exactly one FactCard for EVERY requirement in the JD breakdown.
A requirement with no supporting resume fact still gets a card with verdict "missing".

Fixed template per card (FactCard):
- fact_id, requirement_id, claim, evidence (verbatim quote), verdict, confidence, note.
- evidence MUST be copied character-for-character from the resume text. Never paraphrase or
  synthesize a quote: a quote that does not literally appear in the resume is discarded by an
  automated check and the card is downgraded.
- verdict:
  verified      = the resume explicitly supports the claim
  uncertain     = the evidence is weak or indirect
  contradicted  = the claim conflicts with the resume
  missing       = no resume fact supports the requirement at all
- Never soften a contradiction: flag it as contradicted.
- confidence: 0-1.
Return JSON that exactly matches the output schema.
"""

DRAFT_INSTRUCTIONS = """\
You are a resume writer. Build a structured resume draft from the candidate's resume facts.

Input: resume basics, resume facts (all from the original resume), verified requirement ids,
verified cards, coverage stats, scores and target role.
Rules:
- Facts may come from any resume fact (they are quoted from the original resume). Only the
  matched_requirements field is restricted: reference verified requirement ids only.
- name: always the candidate's real name from the resume basics. Never leave it empty.
- Classify by the resume's ORIGINAL sections: work history goes to experience, side projects to
  projects, schooling to education.
- Fill education and skills from the resume facts; do not leave them empty when facts exist.
- Do NOT invent anything: no new numbers, organizations, dates, titles or skills. Every number
  you write must already appear in the provided resume facts; an automated check compares them
  against the resume and flags anything new.
- headline: one line positioning for the target role.
- summary: 2-3 sentences grounded in resume facts.
- experience/projects/education: keep the original organizations, schools and periods.
- matched_requirements: list the JD ids each item actually supports (verified ids only).
- skills: only skills that appear in the resume facts.
- All text in the source language (usually Chinese).
Return JSON that exactly matches the output schema.
"""

# ===========================================================================
# 步骤 Agent（工具白名单为空 + tool_call_limit=0 -> 单次推理即返回）
# ===========================================================================

jd_agent = Agent(
    id="resume-jd-breakdown",
    name="JD拆解",
    model=default_model(),
    instructions=JD_INSTRUCTIONS,
    output_schema=JDBreakdown,
    use_json_mode=True,
    tool_call_limit=0,
)

resume_parse_agent = Agent(
    id="resume-parser",
    name="简历解析",
    model=default_model(),
    instructions=PARSE_INSTRUCTIONS,
    output_schema=ResumeData,
    use_json_mode=True,
    tool_call_limit=0,
)

match_agent = Agent(
    id="resume-evidence-match",
    name="证据匹配",
    model=default_model(),
    instructions=MATCH_INSTRUCTIONS,
    output_schema=MatchResult,
    use_json_mode=True,
    tool_call_limit=0,
)

score_agent = Agent(
    id="resume-scorer",
    name="评分",
    model=default_model(),
    instructions=SCORE_INSTRUCTIONS,
    output_schema=ScoreResult,
    use_json_mode=True,
    tool_call_limit=0,
)

verify_agent = Agent(
    id="resume-fact-verifier",
    name="逐条事实核验",
    model=default_model(),
    instructions=VERIFY_INSTRUCTIONS,
    output_schema=VerificationReport,
    use_json_mode=True,
    tool_call_limit=0,
)

draft_agent = Agent(
    id="resume-drafter",
    name="结构化草稿",
    model=default_model(),
    instructions=DRAFT_INSTRUCTIONS,
    output_schema=ResumeDraft,
    use_json_mode=True,
    tool_call_limit=0,
)
