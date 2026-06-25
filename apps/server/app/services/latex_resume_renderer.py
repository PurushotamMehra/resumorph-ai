from dataclasses import dataclass

from app.schemas.generated_resume import (
    LatexTemplateId,
    LayoutDensity,
    ResumeGenerationOptions,
    StructuredResume,
)
from app.services.resume_date_normalization import normalize_date_range
from app.services.resume_links import normalized_link_texts

CUSTOM_TEX_TEMPLATE_PLACEHOLDERS = (
    "{{CONTACT}}",
    "{{SUMMARY}}",
    "{{SKILLS}}",
    "{{EXPERIENCE}}",
    "{{PROJECTS}}",
    "{{EDUCATION}}",
    "{{CERTIFICATIONS}}",
)


@dataclass(frozen=True)
class JakeLayoutProfile:
    density: LayoutDensity
    document_size: str
    margin_delta: str
    text_height_delta: str
    contact_name_size: str
    contact_vspace: str
    section_before: str
    section_after: str
    section_size: str
    bullet_itemsep: str
    bullet_topsep: str
    bullet_parsep: str
    bullet_partopsep: str
    bullet_leftmargin: str
    header_vspace: str
    skills_itemsep: str
    certification_itemsep: str
    line_spread: str | None = None


JAKE_LAYOUT_PROFILES: dict[LayoutDensity, JakeLayoutProfile] = {
    "comfortable": JakeLayoutProfile(
        density="comfortable",
        document_size="11pt",
        margin_delta="-.45in",
        text_height_delta="0.95in",
        contact_name_size="\\Huge",
        contact_vspace="2pt",
        section_before="-2pt",
        section_after="-4pt",
        section_size="\\large",
        bullet_itemsep="2.5pt",
        bullet_topsep="3pt",
        bullet_parsep="1pt",
        bullet_partopsep="0pt",
        bullet_leftmargin="0.2in",
        header_vspace="3pt",
        skills_itemsep="2pt",
        certification_itemsep="2pt",
    ),
    "balanced": JakeLayoutProfile(
        density="balanced",
        document_size="10pt",
        margin_delta="-.55in",
        text_height_delta="1.1in",
        contact_name_size="\\Huge",
        contact_vspace="1pt",
        section_before="-4pt",
        section_after="-5pt",
        section_size="\\large",
        bullet_itemsep="2pt",
        bullet_topsep="2pt",
        bullet_parsep="0pt",
        bullet_partopsep="0pt",
        bullet_leftmargin="0.18in",
        header_vspace="2pt",
        skills_itemsep="1pt",
        certification_itemsep="1pt",
    ),
    "dense": JakeLayoutProfile(
        density="dense",
        document_size="10pt",
        margin_delta="-.6in",
        text_height_delta="1.2in",
        contact_name_size="\\LARGE",
        contact_vspace="0pt",
        section_before="-5pt",
        section_after="-7pt",
        section_size="\\normalsize",
        bullet_itemsep="1pt",
        bullet_topsep="1pt",
        bullet_parsep="0pt",
        bullet_partopsep="0pt",
        bullet_leftmargin="0.16in",
        header_vspace="1pt",
        skills_itemsep="0pt",
        certification_itemsep="0pt",
        line_spread="0.99",
    ),
    "compact": JakeLayoutProfile(
        density="compact",
        document_size="10pt",
        margin_delta="-.64in",
        text_height_delta="1.28in",
        contact_name_size="\\LARGE",
        contact_vspace="0pt",
        section_before="-6pt",
        section_after="-8pt",
        section_size="\\normalsize",
        bullet_itemsep="0pt",
        bullet_topsep="1pt",
        bullet_parsep="0pt",
        bullet_partopsep="0pt",
        bullet_leftmargin="0.15in",
        header_vspace="0pt",
        skills_itemsep="0pt",
        certification_itemsep="0pt",
        line_spread="0.98",
    ),
}


class LatexRenderResult:
    def __init__(self, tex: str, warnings: list[str] | None = None) -> None:
        self.tex = tex
        self.warnings = warnings or []


def render_resume_latex(
    structured_resume: StructuredResume,
    template_id: LatexTemplateId = "jake_latex",
    options: ResumeGenerationOptions | None = None,
    compact: bool = False,
    pdf_metadata: dict[str, str] | None = None,
) -> LatexRenderResult:
    options = options or ResumeGenerationOptions()
    layout_density = "compact" if compact else options.layout_density
    if template_id == "plain_latex":
        tex = _render_plain(structured_resume, layout_density, pdf_metadata)
    else:
        tex = _render_jake(structured_resume, layout_density, pdf_metadata)
    warnings = []
    if options.target_page_count == 1 and options.page_limit_mode == "strict":
        warnings.append(f"Rendered with {layout_density} layout density.")
    return LatexRenderResult(tex=tex, warnings=warnings)


def escape_latex(value: str | None) -> str:
    if not value:
        return ""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def _render_jake(
    resume: StructuredResume,
    layout_density: LayoutDensity,
    pdf_metadata: dict[str, str] | None,
) -> str:
    profile = JAKE_LAYOUT_PROFILES[layout_density]
    line_spread = (
        f"\\linespread{{{profile.line_spread}}}\\selectfont\n"
        if profile.line_spread
        else ""
    )
    return rf"""\documentclass[letterpaper,{profile.document_size}]{{article}}
\usepackage[empty]{{fullpage}}
\usepackage{{titlesec}}
\usepackage{{enumitem}}
\usepackage[hidelinks]{{hyperref}}
{_pdf_metadata_block(pdf_metadata)}
\usepackage{{fancyhdr}}
\usepackage[english]{{babel}}
\input{{glyphtounicode}}
\pdfgentounicode=1
\pagestyle{{fancy}}
\fancyhf{{}}
\renewcommand{{\headrulewidth}}{{0pt}}
\renewcommand{{\footrulewidth}}{{0pt}}
\addtolength{{\oddsidemargin}}{{-0.5in}}
\addtolength{{\evensidemargin}}{{-0.5in}}
\addtolength{{\textwidth}}{{1in}}
\addtolength{{\topmargin}}{{{profile.margin_delta}}}
\addtolength{{\textheight}}{{{profile.text_height_delta}}}
\urlstyle{{same}}
\raggedbottom
\raggedright
\setlength{{\tabcolsep}}{{0in}}
{line_spread}\titleformat{{\section}}{{\vspace{{{profile.section_before}}}\scshape\raggedright{profile.section_size}}}{{}}{{0em}}{{}}[\titlerule \vspace{{{profile.section_after}}}]
\setlist[itemize]{{label={{-}},leftmargin={profile.bullet_leftmargin},itemsep={profile.bullet_itemsep},topsep={profile.bullet_topsep},parsep={profile.bullet_parsep},partopsep={profile.bullet_partopsep}}}
\begin{{document}}
{_contact_slot(resume, profile)}
{_summary_slot(resume, profile)}
{_skills_slot(resume, profile)}
{_experience_slot(resume, profile)}
{_projects_slot(resume, profile)}
{_education_slot(resume, profile)}
{_certifications_slot(resume, profile)}
{_extra_sections_slot(resume, profile)}
\end{{document}}
"""


def _render_plain(
    resume: StructuredResume,
    layout_density: LayoutDensity,
    pdf_metadata: dict[str, str] | None,
) -> str:
    size = "10pt" if layout_density in {"dense", "compact"} else "11pt"
    return rf"""\documentclass[letterpaper,{size}]{{article}}
\usepackage[margin=0.7in]{{geometry}}
\usepackage{{enumitem}}
\usepackage[hidelinks]{{hyperref}}
{_pdf_metadata_block(pdf_metadata)}
\setlist[itemize]{{label={{-}},leftmargin=0.2in,itemsep=1pt,topsep=2pt}}
\begin{{document}}
{_contact_slot(resume, JAKE_LAYOUT_PROFILES[layout_density])}
{_summary_slot(resume, JAKE_LAYOUT_PROFILES[layout_density])}
{_skills_slot(resume, JAKE_LAYOUT_PROFILES[layout_density])}
{_experience_slot(resume, JAKE_LAYOUT_PROFILES[layout_density])}
{_projects_slot(resume, JAKE_LAYOUT_PROFILES[layout_density])}
{_education_slot(resume, JAKE_LAYOUT_PROFILES[layout_density])}
{_certifications_slot(resume, JAKE_LAYOUT_PROFILES[layout_density])}
{_extra_sections_slot(resume, JAKE_LAYOUT_PROFILES[layout_density])}
\end{{document}}
"""


def _pdf_metadata_block(metadata: dict[str, str] | None) -> str:
    if not metadata:
        return ""
    key_map = {
        "title": "pdftitle",
        "author": "pdfauthor",
        "subject": "pdfsubject",
        "keywords": "pdfkeywords",
        "creator": "pdfcreator",
        "producer": "pdfproducer",
    }
    entries = []
    for key, value in metadata.items():
        pdf_key = key_map.get(key)
        if pdf_key and value.strip():
            entries.append(f"  {pdf_key}={{{escape_latex(value)}}}")
    if not entries:
        return ""
    return "\\hypersetup{\n" + ",\n".join(entries) + "\n}"


def _contact_slot(resume: StructuredResume, profile: JakeLayoutProfile) -> str:
    contact = resume.contact
    parts = [
        contact.email,
        contact.phone,
        contact.location,
        *normalized_link_texts(contact.links),
    ]
    detail = " $|$ ".join(escape_latex(part) for part in parts if part)
    return (
        "\\begin{center}\n"
        f"    \\textbf{{{profile.contact_name_size} \\scshape {escape_latex(contact.name)}}} \\\\ \\vspace{{{profile.contact_vspace}}}\n"
        f"    \\small {detail}\n"
        "\\end{center}\n"
    )


def _summary_slot(resume: StructuredResume, profile: JakeLayoutProfile) -> str:
    if not resume.summary:
        return ""
    return f"\\section{{Summary}}\n{escape_latex(resume.summary)}\n"


def _skills_slot(resume: StructuredResume, profile: JakeLayoutProfile) -> str:
    if not resume.skills:
        return ""
    lines = [
        "\\section{Skills}",
        rf"\begin{{itemize}}[itemsep={profile.skills_itemsep}]",
    ]
    for group in resume.skills:
        skills = ", ".join(escape_latex(skill) for skill in group.skills)
        lines.append(f"  \\item \\textbf{{{escape_latex(group.label)}}}: {skills}")
    lines.append("\\end{itemize}")
    return "\n".join(lines) + "\n"


def _experience_slot(resume: StructuredResume, profile: JakeLayoutProfile) -> str:
    if not resume.experience:
        return ""
    lines = ["\\section{Experience}"]
    for item in resume.experience:
        org = f" $|$ {escape_latex(item.company)}" if item.company else ""
        dates = _date_range(item.start_date, item.end_date)
        loc = f" $|$ {escape_latex(item.location)}" if item.location else ""
        lines.append(
            f"\\textbf{{{escape_latex(item.title)}}}{org}{loc}"
            + (f" \\hfill {escape_latex(dates)}" if dates else "")
        )
        lines.append(f"\\vspace{{{profile.header_vspace}}}")
        lines.extend(_bullet_lines([bullet.text for bullet in item.bullets]))
    return "\n".join(lines) + "\n"


def _projects_slot(resume: StructuredResume, profile: JakeLayoutProfile) -> str:
    if not resume.projects:
        return ""
    lines = ["\\section{Projects}"]
    for item in resume.projects:
        link_labels = normalized_link_texts(item.links)
        tech = (
            f" $|$ {escape_latex(', '.join(item.technologies))}"
            if item.technologies
            else ""
        )
        links = f" $|$ {escape_latex(', '.join(link_labels))}" if link_labels else ""
        dates = _date_range(item.start_date, item.end_date)
        lines.append(
            f"\\textbf{{{escape_latex(item.name)}}}{tech}{links}"
            + (f" \\hfill {escape_latex(dates)}" if dates else "")
        )
        lines.append(f"\\vspace{{{profile.header_vspace}}}")
        lines.extend(_bullet_lines([bullet.text for bullet in item.bullets]))
    return "\n".join(lines) + "\n"


def _education_slot(resume: StructuredResume, profile: JakeLayoutProfile) -> str:
    if not resume.education:
        return ""
    lines = ["\\section{Education}"]
    for item in resume.education:
        degree = f" $|$ {escape_latex(item.degree)}" if item.degree else ""
        loc = f" $|$ {escape_latex(item.location)}" if item.location else ""
        date = (
            f" \\hfill {escape_latex(item.graduation_date)}"
            if item.graduation_date
            else ""
        )
        lines.append(f"\\textbf{{{escape_latex(item.institution)}}}{degree}{loc}{date}")
        lines.extend(_bullet_lines(item.details))
    return "\n".join(lines) + "\n"


def _certifications_slot(resume: StructuredResume, profile: JakeLayoutProfile) -> str:
    if not resume.certifications:
        return ""
    lines = [
        "\\section{Certifications}",
        rf"\begin{{itemize}}[itemsep={profile.certification_itemsep}]",
    ]
    lines.extend(
        f"  \\item {_certification_text(cert)}" for cert in resume.certifications
    )
    lines.append("\\end{itemize}")
    return "\n".join(lines) + "\n"


def _certification_text(certification) -> str:
    name = escape_latex(certification.name)
    if certification.credential_url:
        name = rf"\href{{{escape_latex(certification.credential_url)}}}{{{name}}}"
    parts = [name]
    if certification.issuer:
        parts.append(escape_latex(certification.issuer))
    if certification.date:
        parts.append(escape_latex(certification.date))
    if certification.expiry:
        parts.append(f"Expires {escape_latex(certification.expiry)}")
    if certification.skills:
        parts.append(escape_latex(", ".join(certification.skills)))
    return " $|$ ".join(parts)


def _extra_sections_slot(resume: StructuredResume, profile: JakeLayoutProfile) -> str:
    lines: list[str] = []
    for section in resume.extra_sections:
        if not section.items:
            continue
        lines.append(f"\\section{{{escape_latex(section.title)}}}")
        lines.extend(_bullet_lines(section.items))
    return "\n".join(lines) + "\n" if lines else ""


def _bullet_lines(items: list[str]) -> list[str]:
    if not items:
        return []
    lines = ["\\begin{itemize}"]
    lines.extend(f"  \\item {escape_latex(item)}" for item in items)
    lines.append("\\end{itemize}")
    return lines


def _date_range(start: str | None, end: str | None) -> str:
    return normalize_date_range(start, end, "--")
