"""
Resume PDF Rendering and Layout Check
=====================================

纯 reportlab + pypdf 实现，不依赖 agno：

- ``render_resume_pdf``  用 A4 纯文本版式渲染中文 PDF（注册 reportlab 自带的
                         Adobe CID 字体 STSong-Light，无需外部字体文件）
- ``check_layout``       渲染后回读 PDF，验证每一段文字确实落在页面上

布局检查解决的是"生成了 PDF 但内容丢了/中文变方块"这类问题：它逐段比对
预期文本与实际抽取文本，并把字体缺字、段落丢失、内容缩水都判为不通过。
"""

import re
import unicodedata
from io import BytesIO

from pydantic import BaseModel, Field

# 缺字/替换字符的典型表现
_BAD_GLYPHS = ("\ufffd", "\u25a1", "\u25a0")
_CJK_FONT_CANDIDATES = ("STSong-Light", "STSongStd-Light", "MSung-Light")
_font_cache: str | None = None
_font_resolved = False


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))


def register_cjk_font() -> str | None:
    """注册 reportlab 自带的中文 CID 字体；不可用时返回 None。"""
    global _font_cache, _font_resolved
    if _font_resolved:
        return _font_cache
    _font_resolved = True
    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    except Exception:  # noqa: BLE001 - reportlab 未安装
        return None
    for candidate in _CJK_FONT_CANDIDATES:
        try:
            pdfmetrics.registerFont(UnicodeCIDFont(candidate))
        except Exception:  # noqa: BLE001 - 换下一个候选字体
            continue
        _font_cache = candidate
        return candidate
    return None


def render_resume_pdf(text: str, title: str) -> bytes:
    """渲染 A4 纯文本简历 PDF。中文字体不可用时抛 RuntimeError。"""
    from xml.sax.saxutils import escape

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    font = register_cjk_font()
    if font is None:
        raise RuntimeError("没有可用的中文字体，无法渲染中文简历 PDF")

    body = ParagraphStyle("ResumeBody", fontName=font, fontSize=10.5, leading=17, spaceAfter=6)
    heading = ParagraphStyle("ResumeTitle", fontName=font, fontSize=18, leading=24, spaceAfter=12)

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
    )
    story: list[object] = [Paragraph(escape(title), heading), Spacer(1, 6)]
    for block in text.split("\n\n"):
        cleaned = block.strip()
        if cleaned:
            story.append(Paragraph(escape(cleaned), body))
    doc.build(story)
    data = buffer.getvalue()
    buffer.close()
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


def draft_to_text(draft: BaseModel | dict | str) -> str:
    """把结构化草稿转成 PDF 段落文本（空行分隔）。"""
    if isinstance(draft, BaseModel):
        data = draft.model_dump(exclude_none=True)
    elif isinstance(draft, dict):
        data = draft
    else:
        return str(draft or "")

    paragraphs: list[str] = []

    def para(value: object) -> None:
        text = "" if value is None else str(value).strip()
        if text:
            paragraphs.append(text)

    # 姓名由 PDF 标题承载（title = "姓名 · 岗位"），正文不再重复
    para(data.get("headline"))
    if data.get("summary"):
        paragraphs.append("【个人概述】")
        para(data["summary"])
    sections = (
        ("experience", "【工作经历】"),
        ("projects", "【项目经历】"),
        ("education", "【教育背景】"),
    )
    for key, section_title in sections:
        items = data.get(key) or []
        if not items:
            continue
        paragraphs.append(section_title)
        for item in items:
            if not isinstance(item, dict):
                continue
            para(" · ".join(_dedupe_parts(item.get("heading"), item.get("organization"), item.get("period"))))
            for point in item.get("points") or []:
                para(f"- {point}")
    if data.get("skills"):
        paragraphs.append("【技能】")
        para("、".join(str(skill) for skill in data["skills"]))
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
    bad_glyphs: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        status = "通过" if self.ok else "未通过"
        parts = [
            f"布局检查{status}：{self.pages} 页，段落 {self.expected_blocks - len(self.missing_blocks)}"
            f"/{self.expected_blocks} 落在页面上",
            f"字符覆盖 {self.char_coverage:.1%}",
        ]
        if self.missing_blocks:
            parts.append(f"缺失段落 {len(self.missing_blocks)}")
        if self.bad_glyphs:
            parts.append(f"缺字 {len(self.bad_glyphs)} 处")
        return "，".join(parts)


def check_layout(pdf_bytes: bytes, expected_text: str) -> LayoutReport:
    """回读 PDF 并逐段校验文本是否真的渲染出来了。"""
    report = LayoutReport(font=_font_cache)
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

    report.ok = bool(pages) and not report.missing_blocks and not report.bad_glyphs and report.char_coverage >= 0.9
    return report
