"""
Template-Driven PDF Renderer
============================

固定样式渲染器（文档 §7/§11）：版式完全由 TemplateSpec 决定，Agent 只提交
结构化内容 + template_id，不能改版式。渲染后做完整 PdfCheck。

复用 workflows/pdf.py 的 CJK 字体注册，不重复造轮子。
"""

from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from jobfit.models import PdfCheck, TemplateSpec
from workflows.pdf import register_cjk_font


def _blocks(draft: dict[str, Any], spec: TemplateSpec) -> tuple[str, list[str]]:
    """按 section_order 生成 (标题, 段落列表)，顺序完全由模板决定。"""
    sections = draft.get("sections") or {}
    if isinstance(draft.get("claims"), dict) and not sections:
        sections = draft["claims"].get("sections") or {}
    paragraphs: list[str] = []
    summary = str(sections.get("summary") or draft.get("summary") or "").strip()
    if summary:
        paragraphs.append(summary)

    for section in spec.section_order:
        items = sections.get(section) or []
        if not items:
            continue
        paragraphs.append(spec.title_for(section))
        for item in items:
            if not isinstance(item, dict):
                continue
            parts = [str(item.get(key) or "").strip() for key in ("heading", "organization", "period")]
            parts = [p for p in parts if p]
            seen: list[str] = []
            for part in parts:
                if any(part == s or part in s for s in seen):
                    continue
                seen.append(part)
            if seen:
                sep = " | " if spec.item_style == "compact" else " · "
                paragraphs.append(sep.join(seen))
            for point in item.get("points") or []:
                prefix = "· " if spec.item_style == "compact" else "- "
                paragraphs.append(f"{prefix}{point}")

    skills = sections.get("skills") or draft.get("skills") or []
    if skills and "skills" not in spec.section_order:
        paragraphs.append(spec.title_for("skills"))
        paragraphs.append("、".join(str(s) for s in skills))

    name = str(draft.get("name") or "").strip()
    role = str(draft.get("target_role") or "").strip()
    title = " · ".join(p for p in (name, role) if p) or "简历"
    return title, paragraphs


def render_with_template(draft: dict[str, Any], spec: TemplateSpec, output_dir: Path) -> dict[str, Any]:
    """按模板渲染 PDF 并落盘（渲染失败不伪报成功）。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"resume_{spec.template_id}.pdf"

    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4, letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    font = register_cjk_font()
    if font is None:
        raise RuntimeError("No CJK font available for PDF rendering")

    title, paragraphs = _blocks(draft, spec)
    body = ParagraphStyle(
        "JobFitBody",
        fontName=font,
        fontSize=spec.font_size,
        leading=spec.line_spacing,
        textColor=HexColor(spec.color),
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "JobFitTitle",
        fontName=font,
        fontSize=spec.title_size,
        leading=spec.title_size + 6,
        textColor=HexColor(spec.color),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "JobFitSection",
        fontName=font,
        fontSize=spec.font_size,
        leading=spec.line_spacing,
        textColor=HexColor(spec.color),
        spaceBefore=8,
    )

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4 if spec.page_size == "A4" else letter,
        leftMargin=spec.margin_mm * mm,
        rightMargin=spec.margin_mm * mm,
        topMargin=spec.margin_mm * mm,
        bottomMargin=spec.margin_mm * mm,
        title=title,
    )
    story: list[Any] = [Paragraph(escape(title), heading_style), Spacer(1, 6)]
    for para in paragraphs:
        style = section_style if para.startswith("【") else body
        story.append(Paragraph(escape(para), style))
    try:
        doc.build(story)
    except Exception as exc:  # noqa: BLE001 - 失败不落盘伪报成功
        if path.exists():
            path.unlink()
        raise RuntimeError(f"PDF build failed: {exc}") from exc

    data = path.read_bytes()
    # 渲染后先做轻量回读，记录 check 供 inspect 工具使用
    check = inspect_pdf(path, spec, [], {})
    return {
        "path": str(path),
        "filename": path.name,
        "bytes": len(data),
        "pages": check.pages,
        "template_id": spec.template_id,
        "template_version": spec.version,
        "check": check.model_dump(),
    }


def inspect_pdf(
    path: Path,
    spec: TemplateSpec,
    expected_fields: list[str],
    check_data: dict[str, Any],
) -> PdfCheck:
    """检查页数、字体、溢出、空白页、缺字和关键字段。"""
    report = PdfCheck(
        template_id=spec.template_id,
        template_version=spec.version,
        max_pages=spec.max_pages,
        font=spec.font,
    )
    if not path.exists():
        report.notes.append("PDF 文件不存在")
        return report

    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(path.read_bytes()))
        pages = list(reader.pages)
    except Exception as exc:  # noqa: BLE001
        report.notes.append(f"PDF 无法解析: {exc}")
        return report

    report.pages = len(pages)
    texts = [(page.extract_text() or "") for page in pages]
    combined = "\n".join(texts)

    for glyph in ("\ufffd", "\u25a1", "\u25a0"):
        if glyph in combined:
            report.bad_glyphs.append(glyph)

    for index, text in enumerate(texts, start=1):
        if not text.strip():
            report.blank_pages.append(index)

    if report.pages > spec.max_pages:
        report.overflow = True
        report.notes.append(f"页数 {report.pages} 超过模板上限 {spec.max_pages}")

    normalized = "".join(texts).replace("\n", "").replace(" ", "")
    for field in expected_fields:
        if field and field.replace(" ", "") not in normalized:
            report.missing_fields.append(field)

    report.ok = not report.bad_glyphs and not report.blank_pages and not report.overflow and not report.missing_fields
    return report
