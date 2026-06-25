from io import BytesIO
from pathlib import Path
from dataclasses import dataclass
import re
import shutil
import subprocess
import tempfile

from docx import Document
from docx.shared import Inches, Pt

from app.services.latex_compiler import (
    LatexCompilerError,
    compile_latex_to_pdf,
    count_pdf_pages,
)
from app.services.resume_final_text_quality import enforce_final_text_quality
from app.services.latex_resume_renderer import render_resume_latex
from app.services.resume_fit import StrictResumeFitError, enforce_rendered_page_limit
from app.services.resume_fit import FitCandidatePool, strict_one_page_pdf_needs_fitting
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_section_boundaries import apply_section_evidence_boundaries
from app.services.resume_export_text_validator import (
    extract_docx_text,
    extract_pdf_text,
    validate_export_text,
)
from app.schemas.generated_resume import (
    DocxTemplateStyleProfile,
    GeneratedResumeVersion,
    LatexTemplateId,
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeGenerationOptions,
)


MARKDOWN_MEDIA_TYPE = "text/markdown; charset=utf-8"
DOCX_MEDIA_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
PDF_MEDIA_TYPE = "application/pdf"


class ResumeExportError(RuntimeError):
    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


class PdfExportResult:
    def __init__(self, content: bytes, warnings: list[str] | None = None) -> None:
        self.content = content
        self.warnings = warnings or []


@dataclass
class FinalLatexExportBundle:
    version: GeneratedResumeVersion
    tex: str
    pdf_content: bytes
    warnings: list[str]


def export_resume_tex(
    version: GeneratedResumeVersion,
    template_id: LatexTemplateId = "jake_latex",
    compact: bool = False,
) -> tuple[bytes, list[str]]:
    if not version.structured_resume:
        raise ResumeExportError(
            "LaTeX source export requires a structured resume version.",
            status_code=400,
        )
    try:
        bundle = _final_latex_export_bundle(
            version,
            template_id=template_id,
            compact=compact,
            underfill_solver_stage="tex_export",
        )
    except StrictResumeFitError as exc:
        raise ResumeExportError(str(exc), status_code=422) from exc
    _ensure_export_text_safe(
        _latex_source_to_visible_text(bundle.tex),
        bundle.version,
        "LaTeX source text",
    )
    return bundle.tex.encode("utf-8"), bundle.warnings


def export_resume_pdf_latex(
    version: GeneratedResumeVersion,
    template_id: LatexTemplateId = "jake_latex",
) -> PdfExportResult:
    if not version.structured_resume:
        return PdfExportResult(content=_export_resume_pdf_docx_fallback(version))

    try:
        bundle = _final_latex_export_bundle(
            version,
            template_id=template_id,
            underfill_solver_stage="export",
        )
        _ensure_export_text_safe(
            extract_pdf_text(bundle.pdf_content)
            or _latex_source_to_visible_text(bundle.tex),
            bundle.version,
            "PDF export text",
        )
        return PdfExportResult(content=bundle.pdf_content, warnings=bundle.warnings)
    except LatexCompilerError as exc:
        raise ResumeExportError(str(exc), status_code=exc.status_code) from exc
    except StrictResumeFitError as exc:
        raise ResumeExportError(str(exc), status_code=422) from exc


def _final_latex_export_bundle(
    version: GeneratedResumeVersion,
    template_id: LatexTemplateId,
    *,
    compact: bool = False,
    underfill_solver_stage: str,
) -> FinalLatexExportBundle:
    if not version.structured_resume:
        raise ResumeExportError(
            "LaTeX export requires a structured resume version.",
            status_code=400,
        )
    version = _version_with_final_text_quality(version)
    options = _generation_options(version)
    warnings: list[str] = []
    rendered = render_resume_latex(
        version.structured_resume,
        template_id=template_id,
        options=options,
        compact=compact,
        pdf_metadata=_export_metadata(version),
    )
    warnings.extend(rendered.warnings)
    pdf = compile_latex_to_pdf(rendered.tex)
    _ensure_export_text_safe(
        extract_pdf_text(pdf) or _latex_source_to_visible_text(rendered.tex),
        version,
        "PDF export text",
    )
    page_count = count_pdf_pages(pdf)
    if strict_one_page_pdf_needs_fitting(pdf, page_count, options):
        try:
            fit_result = enforce_rendered_page_limit(
                version.structured_resume,
                options,
                template_id,
                candidate_pool=_candidate_pool_from_version_diagnostics(version),
                underfill_solver_stage=underfill_solver_stage,
            )
        except StrictResumeFitError:
            if page_count <= options.target_page_count:
                warnings.append(
                    "Strict one-page export detected underfill, but safe "
                    "underfill fitting could not complete; downloaded the "
                    "saved export with diagnostics for review."
                )
                return FinalLatexExportBundle(
                    version=version,
                    tex=rendered.tex,
                    pdf_content=pdf,
                    warnings=list(dict.fromkeys(warnings)),
                )
            compact_rendered = render_resume_latex(
                version.structured_resume,
                template_id=template_id,
                options=options,
                compact=True,
                pdf_metadata=_export_metadata(version),
            )
            compact_pdf = compile_latex_to_pdf(compact_rendered.tex)
            warnings.extend(compact_rendered.warnings)
            warnings.append(
                "Strict one-page export could not prune enough content; "
                "downloaded the compact PDF for review."
            )
            return FinalLatexExportBundle(
                version=version,
                tex=compact_rendered.tex,
                pdf_content=compact_pdf,
                warnings=list(dict.fromkeys(warnings)),
            )
        warnings.extend(fit_result.warnings)
        warnings.extend(fit_result.fit_decisions)
        if fit_result.pdf_content:
            fitted_version = version.model_copy(
                update={"structured_resume": fit_result.structured_resume}
            )
            fitted_options = options.model_copy(
                update={
                    "layout_density": fit_result.layout_diagnostics.get(
                        "layout_density_used", options.layout_density
                    )
                }
            )
            fitted_rendered = render_resume_latex(
                fit_result.structured_resume,
                template_id=template_id,
                options=fitted_options,
                pdf_metadata=_export_metadata(fitted_version),
            )
            fitted_pdf = compile_latex_to_pdf(fitted_rendered.tex)
            fitted_page_count = count_pdf_pages(fitted_pdf)
            if fitted_page_count > options.target_page_count:
                raise StrictResumeFitError(
                    "Strict one-page export failed after rendering final fitted TeX."
                )
            warnings.extend(fitted_rendered.warnings)
            return FinalLatexExportBundle(
                version=fitted_version,
                tex=fitted_rendered.tex,
                pdf_content=fitted_pdf,
                warnings=list(dict.fromkeys(warnings)),
            )
        warnings.append(
            "Strict one-page export could not verify page count; downloaded "
            "the original export for review."
        )
    return FinalLatexExportBundle(
        version=version,
        tex=rendered.tex,
        pdf_content=pdf,
        warnings=list(dict.fromkeys(warnings)),
    )


def export_resume_markdown(version: GeneratedResumeVersion) -> bytes:
    version = _version_with_final_text_quality(version)
    markdown = (
        render_resume_markdown(version.structured_resume)
        if version.structured_resume
        else version.generated_resume_markdown
    )
    _ensure_export_text_safe(markdown, version, "Markdown export text")
    return markdown.strip().encode("utf-8")


def export_resume_docx(
    version: GeneratedResumeVersion,
    style_profile: DocxTemplateStyleProfile | None = None,
) -> bytes:
    version = _version_with_final_text_quality(version)
    document = Document()
    _apply_docx_metadata(document, version)
    section = document.sections[0]
    margins = style_profile.page_margins_inches if style_profile else {}
    section.top_margin = Inches(margins.get("top") or 0.7)
    section.bottom_margin = Inches(margins.get("bottom") or 0.7)
    section.left_margin = Inches(margins.get("left") or 0.75)
    section.right_margin = Inches(margins.get("right") or 0.75)

    styles = document.styles
    default_font = (
        style_profile.default_font_name if style_profile else None
    ) or "Calibri"
    default_size = (style_profile.default_font_size_pt if style_profile else None) or 11
    styles["Normal"].font.name = default_font
    styles["Normal"].font.size = Pt(default_size)
    for style_name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11)):
        heading_profile = (
            style_profile.heading_styles.get(style_name, {}) if style_profile else {}
        )
        styles[style_name].font.name = str(
            heading_profile.get("font_name") or default_font
        )
        styles[style_name].font.size = Pt(
            float(heading_profile.get("font_size_pt") or size)
        )

    markdown = (
        render_resume_markdown(version.structured_resume)
        if version.structured_resume
        else version.generated_resume_markdown
    )
    for line in markdown.splitlines():
        _add_markdown_line(document, line)

    buffer = BytesIO()
    document.save(buffer)
    content = buffer.getvalue()
    _ensure_export_text_safe(extract_docx_text(content), version, "DOCX export text")
    return content


def export_resume_pdf(
    version: GeneratedResumeVersion,
    style_profile: DocxTemplateStyleProfile | None = None,
) -> PdfExportResult:
    if version.structured_resume:
        return export_resume_pdf_latex(version, version.latex_template_id)
    return PdfExportResult(
        content=_export_resume_pdf_docx_fallback(version, style_profile)
    )


def _export_resume_pdf_docx_fallback(
    version: GeneratedResumeVersion,
    style_profile: DocxTemplateStyleProfile | None = None,
) -> bytes:
    converter = shutil.which("libreoffice") or shutil.which("soffice")
    if converter is None:
        raise ResumeExportError(
            "PDF export requires LibreOffice. Download DOCX instead or install LibreOffice."
        )

    docx_bytes = export_resume_docx(version, style_profile)
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        docx_path = temp_path / "resume.docx"
        docx_path.write_bytes(docx_bytes)
        command = [
            converter,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(temp_path),
            str(docx_path),
        ]
        try:
            subprocess.run(
                command,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise ResumeExportError("PDF export failed during conversion.") from exc

        pdf_path = temp_path / "resume.pdf"
        if not pdf_path.exists():
            raise ResumeExportError("PDF export did not produce a file.")
        pdf = pdf_path.read_bytes()
        text = extract_pdf_text(pdf) or extract_docx_text(docx_bytes)
        _ensure_export_text_safe(text, version, "PDF export text")
        return pdf


def _validated_pdf_or_repaired(
    pdf: bytes,
    version: GeneratedResumeVersion,
    template_id: LatexTemplateId,
    options: ResumeGenerationOptions,
    *,
    compact: bool,
) -> tuple[bytes, list[str]]:
    text = extract_pdf_text(pdf)
    source_label = "PDF extracted text" if text else "LaTeX source text"
    if not text and version.structured_resume:
        rendered = render_resume_latex(
            version.structured_resume,
            template_id=template_id,
            options=options,
            compact=compact,
            pdf_metadata=_export_metadata(version),
        )
        text = _latex_source_to_visible_text(rendered.tex)
    report = validate_export_text(
        text,
        resume=version.structured_resume,
        source_label=source_label,
    )
    if report.export_text_safe:
        warnings = (
            ["PDF text extraction unavailable; validated LaTeX source text."]
            if source_label != "PDF extracted text"
            else []
        )
        return pdf, warnings
    repaired = _version_with_final_text_quality(version)
    if not repaired.structured_resume:
        _raise_export_validation_error(report, source_label)
    rendered = render_resume_latex(
        repaired.structured_resume,
        template_id=template_id,
        options=options,
        compact=compact,
        pdf_metadata=_export_metadata(repaired),
    )
    repaired_pdf = compile_latex_to_pdf(rendered.tex)
    repaired_text = extract_pdf_text(repaired_pdf) or _latex_source_to_visible_text(
        rendered.tex
    )
    repaired_report = validate_export_text(
        repaired_text,
        resume=repaired.structured_resume,
        source_label=source_label,
    )
    if not repaired_report.export_text_safe:
        _raise_export_validation_error(repaired_report, source_label)
    return repaired_pdf, ["Export text issue repaired before PDF download."]


def _ensure_export_text_safe(
    text: str,
    version: GeneratedResumeVersion,
    source_label: str,
) -> None:
    report = validate_export_text(
        text,
        resume=version.structured_resume,
        source_label=source_label,
    )
    if report.export_text_safe:
        return
    _raise_export_validation_error(report, source_label)


def _raise_export_validation_error(report, source_label: str) -> None:
    issues = [
        *report.corrupted_symbols,
        *report.broken_metrics,
        *report.malformed_fragments,
        *report.jd_copy_leakage,
        *report.empty_sections,
    ]
    detail = "Export text issue: final resume needs review before export."
    if issues:
        detail = f"{detail} First issue: {issues[0]}"
    raise ResumeExportError(detail, status_code=422)


def _latex_source_to_visible_text(tex: str) -> str:
    text = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", tex)
    text = re.sub(
        r"\\(?:textbf|textit|section|small|Huge|LARGE|normalsize|scshape)\{([^}]*)\}",
        r"\1",
        text,
    )
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", text)
    text = text.replace("$|$", "|").replace(r"\&", "&").replace(r"\%", "%")
    text = text.replace(r"\_", "_").replace(r"\#", "#")
    return re.sub(r"\s+", " ", text)


def _generation_options(version: GeneratedResumeVersion) -> ResumeGenerationOptions:
    return ResumeGenerationOptions(
        target_page_count=version.target_page_count,
        page_limit_mode=version.page_limit_mode,
        content_density=version.content_density,
        layout_density=version.layout_density,
        rewrite_strategy=version.rewrite_strategy,
        target_role=version.target_role,
        job_description=version.job_description,
    )


def _candidate_pool_from_version_diagnostics(
    version: GeneratedResumeVersion,
) -> FitCandidatePool:
    pool = FitCandidatePool()
    for item in version.missing_evidence_candidates:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        source_ids = [
            str(source_id)
            for source_id in item.get("source_ids", [])
            if isinstance(source_id, str)
        ]
        source_id = source_ids[0] if source_ids else str(item.get("id") or "candidate")
        section = str(item.get("section") or "")
        if section == "certifications" and isinstance(item.get("certification"), dict):
            try:
                pool.certifications.append(
                    (
                        source_id,
                        ResumeCertificationItem.model_validate(item["certification"]),
                    )
                )
            except ValueError:
                continue
            continue
        bullet = ResumeBulletItem(
            text=text,
            source_evidence=[str(item.get("evidence_source") or text)],
            source_ids=source_ids or [source_id],
            confidence=1.0,
        )
        if section == "projects":
            pool.project_bullets.append((source_id, bullet))
        elif section == "experience":
            pool.experience_bullets.append((source_id, bullet))
    return pool


def _version_with_final_text_quality(
    version: GeneratedResumeVersion,
) -> GeneratedResumeVersion:
    if not version.structured_resume:
        return version
    quality = enforce_final_text_quality(version.structured_resume)
    boundary = apply_section_evidence_boundaries(quality.resume)
    return version.model_copy(update={"structured_resume": boundary.resume})


def build_export_filename(version: GeneratedResumeVersion, extension: str) -> str:
    candidate = _candidate_name(version)
    role = version.target_role or version.title
    provider = provider_model_slug(version.provider, version.model)
    base = "_".join(part for part in [_slug(candidate), _slug(role), provider] if part)
    safe_base = re.sub(r"_+", "_", base).strip("_") or "resume"
    max_base_length = max(24, 120 - len(extension) - 1)
    return f"{safe_base[:max_base_length].rstrip('_')}.{extension}"


def provider_model_slug(provider: str | None, model: str | None) -> str:
    provider_slug = _slug(provider or "")
    model_slug = _slug(model or "")
    if provider_slug == "deepseek":
        if model_slug in {"deepseek_v4_flash", "v4_flash"}:
            return "deepseek_v4_flash"
        if model_slug in {"deepseek_v4_pro", "v4_pro"}:
            return "deepseek_v4_pro"
    if provider_slug:
        return provider_slug
    return model_slug or "unknown_provider"


def provider_model_label(provider: str | None, model: str | None) -> str:
    slug = provider_model_slug(provider, model)
    if slug == "deepseek_v4_flash":
        return "DeepSeek V4 Flash"
    if slug == "deepseek_v4_pro":
        return "DeepSeek V4 Pro"
    if slug == "gemini":
        return "Gemini"
    if slug == "mock":
        return "Mock"
    if provider:
        return provider.strip()
    return "Unknown Provider"


def _candidate_name(version: GeneratedResumeVersion) -> str:
    if version.structured_resume:
        name = version.structured_resume.contact.name
        if name and name != "[Your Name]":
            return name
    match = re.search(r"^\s*#\s+(.+?)\s*$", version.generated_resume_markdown, re.M)
    if match:
        return match.group(1)
    return version.title or "resume"


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return slug


def _export_metadata(version: GeneratedResumeVersion) -> dict[str, str]:
    candidate = _candidate_name(version)
    role = version.target_role or version.title
    provider_label = provider_model_label(version.provider, version.model)
    keywords = [f"Provider: {provider_label}"]
    if version.model:
        keywords.append(f"Model: {version.model}")
    return {
        "title": " ".join(part for part in [candidate, role] if part),
        "author": candidate,
        "subject": "generated resume",
        "creator": "Resume Maker",
        "producer": "Resume Maker",
        "keywords": "; ".join(keywords),
    }


def _apply_docx_metadata(document: Document, version: GeneratedResumeVersion) -> None:
    metadata = _export_metadata(version)
    properties = document.core_properties
    properties.title = metadata["title"]
    properties.subject = metadata["subject"]
    properties.author = metadata["author"]
    properties.keywords = metadata["keywords"]
    properties.comments = f"Creator: {metadata['creator']}"


def _add_markdown_line(document: Document, line: str) -> None:
    stripped = line.strip()
    if not stripped:
        return

    if stripped.startswith("# "):
        document.add_heading(_clean_inline(stripped[2:]), level=1)
        return
    if stripped.startswith("## "):
        document.add_heading(_clean_inline(stripped[3:]), level=2)
        return
    if stripped.startswith("### "):
        document.add_heading(_clean_inline(stripped[4:]), level=3)
        return
    if stripped.startswith(("- ", "* ")):
        document.add_paragraph(_clean_inline(stripped[2:]), style="List Bullet")
        return
    if re.match(r"^\d+\.\s+", stripped):
        document.add_paragraph(
            _clean_inline(re.sub(r"^\d+\.\s+", "", stripped)),
            style="List Number",
        )
        return
    if stripped.startswith("> "):
        document.add_paragraph(_clean_inline(stripped[2:]))
        return

    document.add_paragraph(_clean_inline(stripped))


def _clean_inline(text: str) -> str:
    cleaned = re.sub(r"`([^`]+)`", r"\1", text)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    return cleaned.strip()
