"""
Resume PDF Rendering and Layout Check
=====================================

纯 reportlab + pypdf 实现，不依赖 agno：

- ``TemplateConfig``     把 templates/registry.yaml 的模板 dict 解析成渲染参数
- ``render_resume_pdf``  按模板配置渲染中文 PDF（页面、边距、字体、字号、页数
                         上限都来自模板；无需外部字体文件）
- ``draft_to_text``      按模板的 section_order 和 bullet 生成段落文本
- ``check_layout``       渲染后回读 PDF，验证每一段文字确实落在页面上，并核对
                         字体、页数上限与模板一致性

布局检查解决的是"生成了 PDF 但内容丢了/中文变方块"这类问题：它逐段比对
预期文本与实际抽取文本，并把字体缺字、段落丢失、内容缩水都判为不通过。
"""

import re
import unicodedata
from io import BytesIO
from typing import Any

from pydantic import BaseModel, Field, field_validator

# 缺字/替换字符的典型表现
_BAD_GLYPHS = ("\ufffd", "\u25a1", "\u25a0")
_CJK_FONT_CANDIDATES = ("STSong-Light", "STSongStd-Light", "MSung-Light")
_DEFAULT_SECTION_ORDER = ("基本信息", "教育背景", "工作与项目经历", "技能")
_font_cache: str | None = None
_registered_fonts: set[str] = set()


class TemplateConfig(BaseModel):
    """PDF 渲染实际使用的模板参数，由 templates/registry.yaml 填充。

    ``max_pages=0`` 表示不限制页数；未传模板时保持旧版纯文本版式行为。
    """

    template_id: str = "default"
    version: str = ""
    page_size: str = "A4"
    margin_cm: float = 2.0
    font_name: str = "STSong-Light"
    font_size: float = 10.0
    max_pages: int = 0
    section_order: list[str] = Field(default_factory=lambda: list(_DEFAULT_SECTION_ORDER))
    title_bold: bool = True
    bullet: str = "-"
    date_right_align: bool = True
    body_leading: float | None = None
    heading_size: float | None = None
    space_after: float | None = None

    @field_validator("margin_cm", "font_size")
    @classmethod
    def _positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("margin_cm / font_size 必须大于 0")
        return value

    @field_validator("max_pages")
    @classmethod
    def _non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("max_pages 不能为负数")
        return value

    @field_validator("bullet")
    @classmethod
    def _bullet(cls, value: str) -> str:
        return value or "-"

    @classmethod
    def from_template(cls, template: BaseModel | dict[str, Any] | None) -> TemplateConfig:
        """展平 item_style 并忽略注册表里的描述性字段。"""
        if template is None:
            return cls()
        data = template.model_dump(exclude_none=True) if isinstance(template, BaseModel) else dict(template)
        item_style = data.get("item_style") or {}
        if not isinstance(item_style, dict):
            item_style = {}
        merged = {key: value for key, value in data.items() if key != "item_style"}
        merged.setdefault("title_bold", item_style.get("title_bold", True))
        merged.setdefault("bullet", item_style.get("bullet", "-"))
        merged.setdefault("date_right_align", item_style.get("date_right_align", True))
        return cls(**merged)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))


def register_cjk_font(preferred: str | None = None) -> str | None:
    """注册中文 CID 字体；preferred 优先，不可用时按候选列表兜底。"""
    global _font_cache
    try:
        from reportlab.pdfbase import pdfmetrics  # type: ignore[import-untyped]
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont  # type: ignore[import-untyped]
    except Exception:  # noqa: BLE001 - reportlab 未安装
        return None

    candidates = list(_CJK_FONT_CANDIDATES)
    if preferred:
        candidates.insert(0, preferred)
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if candidate in _registered_fonts:
            _font_cache = candidate
            return candidate
        try:
            pdfmetrics.registerFont(UnicodeCIDFont(candidate))
        except Exception:  # noqa: BLE001 - 模板指定的字体不可用，换下一个候选
            continue
        _registered_fonts.add(candidate)
        _font_cache = candidate
        return candidate
    return None


def render_resume_pdf(
    text: str,
    title: str,
    template: BaseModel | dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> bytes:
    """按模板配置渲染简历 PDF。中文字体不可用时抛 RuntimeError。

    ``meta`` 可选，用于回传实际采用的字号/页数等渲染结果，供布局检查核对。
    """
    from xml.sax.saxutils import escape

    from reportlab.lib import pagesizes  # type: ignore[import-untyped]
    from reportlab.lib.pagesizes import A4  # type: ignore[import-untyped]
    from reportlab.lib.styles import ParagraphStyle  # type: ignore[import-untyped]
    from reportlab.lib.units import cm  # type: ignore[import-untyped]
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer  # type: ignore[import-untyped]

    cfg = TemplateConfig.from_template(template)
    font = register_cjk_font(cfg.font_name)
    if font is None:
        raise RuntimeError(f"没有可用的中文字体（模板要求 {cfg.font_name}），无法渲染中文简历 PDF")

    page_size = getattr(pagesizes, cfg.page_size.strip().upper(), A4)
    if not isinstance(page_size, tuple):
        page_size = A4
    margin = cfg.margin_cm * cm

    body_size = cfg.font_size
    body_leading = cfg.body_leading or round(body_size * 1.6, 1)
    space_after = cfg.space_after if cfg.space_after is not None else round(body_size * 0.6, 1)
    heading_size = cfg.heading_size or round(body_size * 1.7, 1)

    def build(size: float, leading: float, spacing: float, heading: float) -> tuple[bytes, int]:
        buffer = BytesIO()
        body_style = ParagraphStyle("ResumeBody", fontName=font, fontSize=size, leading=leading, spaceAfter=spacing)
        heading_style = ParagraphStyle(
            "ResumeTitle",
            fontName=font,
            fontSize=heading,
            leading=round(heading * 1.35, 1),
            spaceAfter=spacing * 2,
        )
        doc = SimpleDocTemplate(
            buffer,
            pagesize=page_size,
            leftMargin=margin,
            rightMargin=margin,
            topMargin=margin,
            bottomMargin=margin,
            title=title,
        )
        story: list[object] = [Paragraph(escape(title), heading_style), Spacer(1, spacing)]
        for block in text.split("\n\n"):
            cleaned = block.strip()
            if cleaned:
                story.append(Paragraph(escape(cleaned), body_style))
        doc.build(story)
        data = buffer.getvalue()
        buffer.close()
        return data, doc.page

    data, pages = build(body_size, body_leading, space_after, heading_size)
    min_size = max(6.5, round(cfg.font_size * 0.7, 1))
    shrunk = False
    while cfg.max_pages and pages > cfg.max_pages and body_size > min_size:
        shrunk = True
        body_size = round(body_size - 0.5, 1)
        body_leading = round(body_size * 1.6, 1)
        space_after = round(body_size * 0.6, 1)
        heading_size = round(body_size * 1.7, 1)
        data, pages = build(body_size, body_leading, space_after, heading_size)

    if meta is not None:
        meta.update(
            {
                "template_id": cfg.template_id,
                "font": font,
                "font_size": body_size,
                "heading_size": heading_size,
                "page_size": cfg.page_size,
                "margin_cm": cfg.margin_cm,
                "max_pages": cfg.max_pages,
                "pages": pages,
                "shrunk_for_pages": shrunk,
            }
        )
    return data


def _dedupe_parts(*values: object) -> list[str]:
    """合并标题片段，去掉重复内容。

    模型常把公司/学校名同时写进 heading 和 organization，直接拼接会出现
    "某科技有限公司 / 后端工程师 · 某科技有限公司"。这里丢弃已经出现在前面片段
    里的值（相等或作为子串）。
    """
    parts: list[str] = []
    for value in values:
        text = "" if value is None else str(value).strip()
        if not text:
            continue
        if any(text == existing or text in existing for existing in parts):
            continue
        parts.append(text)
    return parts


def draft_to_text(
    draft: BaseModel | dict[str, Any] | str,
    template: BaseModel | dict[str, Any] | None = None,
) -> str:
    """把结构化草稿转成 PDF 段落文本（空行分隔）。

    节顺序与项目符号来自模板配置；模板未列出的内容仍会追加到末尾，避免静默
    丢失事实。同一 section 的内容只渲染一次（engineer-01 的工作与项目经历是
    experience + projects 的合并节）。
    """
    if isinstance(draft, BaseModel):
        data = draft.model_dump(exclude_none=True)
    elif isinstance(draft, dict):
        data = draft
    else:
        return str(draft or "")

    cfg = TemplateConfig.from_template(template)

    def as_text(value: object) -> str:
        return "" if value is None else str(value).strip()

    def item_lines(item: object) -> list[str]:
        if not isinstance(item, dict):
            return []
        lines: list[str] = []
        heading = " · ".join(_dedupe_parts(item.get("heading"), item.get("organization"), item.get("period")))
        if heading:
            lines.append(heading)
        for point in item.get("points") or []:
            text = as_text(point)
            if text:
                lines.append(f"{cfg.bullet} {text}")
        return lines

    def item_block(items: object) -> list[str]:
        if not isinstance(items, list):
            return []
        result: list[str] = []
        for item in items:
            result.extend(item_lines(item))
        return result

    # 姓名由 PDF 标题承载（title = "姓名 · 岗位"），正文不再重复
    basic: list[str] = []
    headline = as_text(data.get("headline"))
    if headline:
        basic.append(headline)
    summary = as_text(data.get("summary"))
    if summary:
        basic.extend(["【个人概述】", summary])

    education = item_block(data.get("education"))
    experience = item_block(data.get("experience"))
    projects = item_block(data.get("projects"))
    skills = "、".join(text for text in (as_text(s) for s in (data.get("skills") or [])) if text)

    groups: dict[str, list[str]] = {
        "基本信息": basic,
        "教育背景": (["【教育背景】"] + education) if education else [],
        "工作与项目经历": (["【工作与项目经历】"] + experience + projects) if (experience or projects) else [],
        "实习经历": (["【实习经历】"] + experience) if experience else [],
        "项目经历": (["【项目经历】"] + projects) if projects else [],
        "技能": (["【技能】", skills]) if skills else [],
        "技能与证书": (["【技能与证书】", skills]) if skills else [],
    }
    source_keys: dict[str, set[str]] = {
        "基本信息": {"basic"},
        "教育背景": {"education"},
        "工作与项目经历": {"experience", "projects"},
        "实习经历": {"experience"},
        "项目经历": {"projects"},
        "技能": {"skills"},
        "技能与证书": {"skills"},
    }

    paragraphs: list[str] = []
    used_sources: set[str] = set()
    for label in cfg.section_order:
        keys = source_keys.get(label, set())
        block = groups.get(label) or []
        if not block or keys & used_sources:
            continue
        paragraphs.extend(block)
        used_sources |= keys
    for label, block in groups.items():
        if block and not (source_keys.get(label, set()) & used_sources):
            paragraphs.extend(block)
            used_sources |= source_keys.get(label, set())
    return "\n\n".join(paragraphs)


class LayoutReport(BaseModel):
    """PDF 布局检查结果。"""

    ok: bool = False
    pages: int = 0
    expected_blocks: int = 0
    missing_blocks: list[str] = Field(default_factory=list)
    expected_chars: int = 0
    extracted_chars: int = 0
    char_coverage: float = 0.0
    font: str | None = None
    template_id: str = ""
    max_pages: int = 0
    font_size: float | None = None
    bad_glyphs: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        status = "通过" if self.ok else "未通过"
        parts = [
            f"布局检查{status}：{self.pages} 页，段落 {self.expected_blocks - len(self.missing_blocks)}"
            f"/{self.expected_blocks} 落在页面上",
            f"字符覆盖 {self.char_coverage:.1%}",
        ]
        if self.max_pages and self.pages > self.max_pages:
            parts.append(f"超过模板上限 {self.max_pages} 页")
        if self.missing_blocks:
            parts.append(f"缺失段落 {len(self.missing_blocks)}")
        if self.bad_glyphs:
            parts.append(f"缺字 {len(self.bad_glyphs)} 处")
        return "，".join(parts)


def check_layout(
    pdf_bytes: bytes,
    expected_text: str,
    template: BaseModel | dict[str, Any] | None = None,
    render_meta: dict[str, Any] | None = None,
) -> LayoutReport:
    """回读 PDF 并逐段校验文本是否真的渲染出来了，同时核对模板约束。"""
    cfg = TemplateConfig.from_template(template)
    meta = render_meta or {}
    reported_size = meta.get("font_size")
    report = LayoutReport(
        font=register_cjk_font(cfg.font_name),
        template_id=cfg.template_id,
        max_pages=cfg.max_pages,
        font_size=reported_size if isinstance(reported_size, (int, float)) else None,
    )
    try:
        from pypdf import PdfReader
    except Exception as exc:  # noqa: BLE001 - pypdf 未安装
        report.notes.append(f"pypdf 不可用，无法做布局检查：{exc}")
        return report

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        pages = list(reader.pages)
    except Exception as exc:  # noqa: BLE001 - PDF 损坏
        report.notes.append(f"PDF 无法解析：{exc}")
        return report

    report.pages = len(pages)
    extracted = "\n".join((page.extract_text() or "") for page in pages)
    report.extracted_chars = len(_normalize(extracted))

    normalized_extracted = _normalize(extracted)
    blocks = [block.strip() for block in (expected_text or "").split("\n\n") if block.strip()]
    report.expected_blocks = len(blocks)
    for block in blocks:
        if _normalize(block) not in normalized_extracted:
            report.missing_blocks.append(block[:60])

    expected_chars = len(_normalize(expected_text))
    report.expected_chars = expected_chars
    report.char_coverage = (
        1.0 if expected_chars == 0 else round(min(1.0, len(normalized_extracted) / expected_chars), 4)
    )

    for glyph in _BAD_GLYPHS:
        if glyph in extracted:
            report.bad_glyphs.append(glyph)
    if report.bad_glyphs:
        report.notes.append("PDF 中存在缺字/替换字符，可能是中文字体未正确嵌入")
    if not pages:
        report.notes.append("PDF 没有任何页面")
    if report.char_coverage < 0.9 and not report.missing_blocks:
        report.notes.append("抽取字符数明显少于预期，可能有内容溢出页面未渲染")
    if cfg.max_pages and report.pages > cfg.max_pages:
        report.notes.append(f"模板 {cfg.template_id} 上限 {cfg.max_pages} 页，实际 {report.pages} 页")
    if meta.get("shrunk_for_pages"):
        report.notes.append(f"为满足 max_pages 已将正文字号收缩到 {report.font_size}pt")
    if cfg.title_bold:
        report.notes.append("模板 title_bold 已记录：CID 字体无可靠粗体，标题仅以字号区分（降级实现）")
    if cfg.date_right_align:
        report.notes.append("模板 date_right_align 已记录：纯文本段落未做日期右对齐（降级实现）")

    pages_ok = not cfg.max_pages or report.pages <= cfg.max_pages
    report.ok = (
        bool(pages) and pages_ok and not report.missing_blocks and not report.bad_glyphs and report.char_coverage >= 0.9
    )
    return report
