"""
JobFit Domain Models
====================

领域对象严格对应需求文档 §9。所有模型都是纯 pydantic，不依赖 agno。
每个 FactCard 都有 evidence_level 和 status；任何 claim 都必须能追溯到 fact_id。
"""

from typing import Any, Literal

from pydantic import BaseModel, Field

EvidenceLevel = Literal["strong", "medium", "weak", "none"]
FactStatus = Literal["active", "conflict", "needs_review"]
RequirementKind = Literal["must", "nice", "responsibility", "negative_signal"]
Decision = Literal["supported", "partial", "missing", "conflict"]


class FactCard(BaseModel):
    """候选人事实库中的一条可追溯事实（文档 §9）。"""

    fact_id: str
    claim: str
    category: Literal["education", "project", "internship", "skill", "preference", "other"]
    evidence_level: EvidenceLevel = "medium"
    status: FactStatus = "active"
    raw_text: str = ""
    period: str = ""
    tags: list[str] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    """候选人偏好、联系方式与事实集合（文档 §9）。"""

    name: str = ""
    contact: dict[str, str] = Field(default_factory=dict)
    preferences: dict[str, Any] = Field(default_factory=dict)
    facts: list[FactCard] = Field(default_factory=list)

    def fact_map(self) -> dict[str, FactCard]:
        return {card.fact_id: card for card in self.facts}


class JobDescription(BaseModel):
    """岗位标题、岗位原文和来源信息（文档 §9）。"""

    title: str = ""
    raw_text: str = ""
    source: str = ""

    @classmethod
    def from_input(cls, text: str, title: str = "", source: str = "") -> JobDescription:
        return cls(title=title, raw_text=text, source=source)


class JobRequirement(BaseModel):
    """结构化岗位要求（文档 §9）。"""

    requirement_id: str
    kind: RequirementKind
    description: str
    weight: float = 1.0
    keywords: list[str] = Field(default_factory=list)
    must_have: bool = False  # 兼容旧审计层的字段


class EvidenceMatch(BaseModel):
    """要求与事实的匹配结果（文档 §9）。"""

    requirement_id: str
    fact_ids: list[str] = Field(default_factory=list)
    decision: Decision = "missing"
    reason: str = ""
    evidence_level: EvidenceLevel = "none"
    conflicts: list[str] = Field(default_factory=list)


class ResumeDraft(BaseModel):
    """带事实引用的简历草稿（文档 §9）。"""

    template_id: str = ""
    selected_facts: list[str] = Field(default_factory=list)
    claims: dict[str, Any] = Field(default_factory=dict)
    sections: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class TemplateSpec(BaseModel):
    """固定模板规格（文档 §7/§9）：版式、字体、章节、条目样式全部固定。"""

    template_id: str
    version: str
    description: str = ""
    page_size: Literal["A4", "Letter"] = "A4"
    margin_mm: int = 18
    max_pages: int = 1
    font: str = "STSong-Light"
    font_size: int = 11
    title_size: int = 18
    line_spacing: int = 17
    color: str = "#000000"
    section_order: list[str] = Field(
        default_factory=lambda: ["summary", "experience", "projects", "education", "skills"]
    )
    item_style: Literal["bullet", "compact"] = "bullet"
    section_titles: dict[str, str] = Field(default_factory=dict)

    def title_for(self, section: str) -> str:
        labels = {
            "summary": "【个人概述】",
            "experience": "【工作经历】",
            "projects": "【项目经历】",
            "education": "【教育背景】",
            "skills": "【技能】",
        }
        labels.update(self.section_titles)
        return labels.get(section, f"【{section}】")


class ReactStep(BaseModel):
    """ReAct 一步：reason、action、observation、step 序号（文档 §9）。"""

    step: int
    goal: str
    reason: str
    action: str
    action_args: dict[str, Any] = Field(default_factory=dict)
    observation: dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: int = 0
    error: str = ""

    def to_trace(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class PdfCheck(BaseModel):
    """PDF 检查结果（文档 §9）：页数、字体、溢出、空白页、关键字段。"""

    template_id: str = ""
    template_version: str = ""
    ok: bool = False
    pages: int = 0
    max_pages: int = 1
    font: str = ""
    missing_fonts: list[str] = Field(default_factory=list)
    overflow: bool = False
    blank_pages: list[int] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    bad_glyphs: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
