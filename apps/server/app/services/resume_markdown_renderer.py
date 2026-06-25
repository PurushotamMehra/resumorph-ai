from app.schemas.generated_resume import (
    ResumeCertificationItem,
    ResumeContact,
    StructuredResume,
)
from app.services.resume_date_normalization import normalize_date_range
from app.services.resume_links import normalized_link_texts


def render_resume_markdown(resume: StructuredResume) -> str:
    sections: list[str] = [_contact_block(resume.contact)]
    if resume.summary:
        sections.append(f"## Professional Summary\n\n{resume.summary.strip()}")
    if resume.experience:
        sections.append(_experience_block(resume))
    if resume.projects:
        sections.append(_projects_block(resume))
    if resume.education:
        sections.append(_education_block(resume))
    if resume.skills:
        sections.append(_skills_block(resume))
    if resume.certifications:
        sections.append(_certifications_block(resume))
    sections.extend(_extra_section_blocks(resume))
    return "\n\n".join(section for section in sections if section.strip()).strip()


def _contact_block(contact: ResumeContact) -> str:
    details = [
        contact.email,
        contact.phone,
        contact.location,
        *normalized_link_texts(contact.links, markdown=True),
    ]
    detail_line = " | ".join(str(item) for item in details if item)
    if detail_line:
        return f"# {contact.name}\n\n{detail_line}"
    return f"# {contact.name}"


def _skills_block(resume: StructuredResume) -> str:
    lines = ["## Skills"]
    for group in resume.skills:
        if group.skills:
            lines.append(f"- **{group.label}:** {', '.join(group.skills)}")
    return "\n".join(lines)


def _experience_block(resume: StructuredResume) -> str:
    lines = ["## Work Experience"]
    for item in resume.experience:
        heading = _heading(
            [item.title, item.company, item.location],
            _date_range(item.start_date, item.end_date),
        )
        lines.append(f"\n### {heading}")
        lines.extend(_bullet_lines([bullet.text for bullet in item.bullets]))
    return "\n".join(lines).strip()


def _projects_block(resume: StructuredResume) -> str:
    lines = ["## Projects"]
    for item in resume.projects:
        labels = normalized_link_texts(item.links, markdown=True)
        details = [
            item.project_type,
            ", ".join(item.technologies) if item.technologies else None,
            *labels,
        ]
        heading = _heading(
            [item.name, *details],
            _date_range(item.start_date, item.end_date),
        )
        lines.append(f"\n### {heading}")
        lines.extend(_bullet_lines([bullet.text for bullet in item.bullets]))
    return "\n".join(lines).strip()


def _education_block(resume: StructuredResume) -> str:
    lines = ["## Education"]
    for item in resume.education:
        heading = _heading(
            [item.institution, item.degree, item.location],
            item.graduation_date,
        )
        lines.append(f"\n### {heading}")
        lines.extend(_bullet_lines(item.details))
    return "\n".join(lines).strip()


def _certifications_block(resume: StructuredResume) -> str:
    lines = ["## Certifications"]
    for certification in resume.certifications:
        lines.append(f"- {_certification_text(certification)}")
    return "\n".join(lines)


def _extra_section_blocks(resume: StructuredResume) -> list[str]:
    sections: list[str] = []
    for section in resume.extra_sections:
        if section.items:
            lines = [f"## {section.title}", *_bullet_lines(section.items)]
            sections.append("\n".join(lines))
    return sections


def _bullet_lines(items: list[str]) -> list[str]:
    return [f"- {item}" for item in items if item.strip()]


def _heading(parts: list[str | None], date_range: str | None = None) -> str:
    heading = " | ".join(part for part in parts if part)
    if date_range:
        heading = f"{heading} | {date_range}" if heading else date_range
    return heading


def _date_range(start: str | None, end: str | None) -> str:
    return normalize_date_range(start, end, "-")


def _certification_text(certification: ResumeCertificationItem) -> str:
    name = certification.name
    if certification.credential_url:
        name = f"[{name}]({certification.credential_url})"
    parts = [name]
    if certification.issuer:
        parts.append(certification.issuer)
    if certification.date:
        parts.append(certification.date)
    if certification.expiry:
        parts.append(f"Expires {certification.expiry}")
    if certification.skills:
        parts.append(", ".join(certification.skills))
    return " | ".join(parts)
