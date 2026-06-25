import re

from app.schemas.generated_resume import (
    GeneratedResumeResult,
    ResumeBulletItem,
    ResumeGenerationOptions,
    StructuredResume,
)

GENERIC_BULLET_PATTERNS = (
    r"\bresponsible for\b",
    r"\bworked on\b",
    r"\bhelped with\b",
    r"\binvolved in\b",
    r"\bpassionate about\b",
    r"\bfamiliar with\b",
    r"\bvarious tasks\b",
    r"\bvarious\b",
    r"\brelevant delivery\b",
    r"\btarget job\b",
    r"\bsource-supported tools\b",
)

METRIC_PATTERN = re.compile(r"(\d+|%|\$|users|requests|latency|revenue|tickets)", re.I)
PLACEHOLDER_PATTERN = re.compile(r"\[[^\]]+\]")


def validate_generated_resume(
    generated: GeneratedResumeResult,
    source_resume: str,
    options: ResumeGenerationOptions | None = None,
) -> GeneratedResumeResult:
    options = options or ResumeGenerationOptions()
    warnings = list(dict.fromkeys(generated.warnings))
    if generated.structured_resume is None:
        warnings.append("Generated resume is missing structured_resume.")
        generated.warnings = warnings
        return generated

    resume = generated.structured_resume
    _remove_empty_sections(resume)
    structured_warnings = list(dict.fromkeys(resume.warnings))
    warnings.extend(structured_warnings)
    warnings.extend(_unsupported_entity_warnings(resume, source_resume))
    warnings.extend(_bullet_warnings(resume, source_resume))
    if options.target_page_count == 1 and options.page_limit_mode == "strict":
        warnings.extend(_strict_compression_warnings(resume, source_resume))

    warnings = list(dict.fromkeys(warnings))
    resume.warnings = list(dict.fromkeys([*structured_warnings, *warnings]))
    generated.warnings = warnings
    generated.structured_resume = resume
    return generated


def _unsupported_entity_warnings(
    resume: StructuredResume, source_resume: str
) -> list[str]:
    source = _normalize(source_resume)
    warnings: list[str] = []
    for group in resume.skills:
        for skill in group.skills:
            if _needs_source_check(skill) and _normalize(skill) not in source:
                warnings.append(f"Possible unsupported skill/tool: {skill}.")
    for item in resume.experience:
        warnings.extend(
            _unsupported_fields(
                "experience",
                {
                    "title": item.title,
                    "company": item.company,
                    "start_date": item.start_date,
                    "end_date": item.end_date,
                },
                source,
            )
        )
    for item in resume.projects:
        warnings.extend(
            _unsupported_fields(
                "project",
                {
                    "name": item.name,
                    "start_date": item.start_date,
                    "end_date": item.end_date,
                },
                source,
            )
        )
        for technology in item.technologies:
            if _needs_source_check(technology) and _normalize(technology) not in source:
                warnings.append(
                    f"Possible unsupported project technology: {technology}."
                )
    for item in resume.education:
        warnings.extend(
            _unsupported_fields(
                "education",
                {
                    "institution": item.institution,
                    "degree": item.degree,
                    "graduation_date": item.graduation_date,
                },
                source,
            )
        )
    for certification in resume.certifications:
        if (
            _needs_source_check(certification.name)
            and _normalize(certification.name) not in source
        ):
            warnings.append(
                f"Possible unsupported certification: {certification.name}."
            )
    return warnings


def _unsupported_fields(
    section: str, fields: dict[str, str | None], source: str
) -> list[str]:
    warnings = []
    for label, value in fields.items():
        if not value or not _needs_source_check(value):
            continue
        if _normalize(value) not in source and not _is_supported_composed_value(
            value, source
        ):
            warnings.append(f"Possible unsupported {section} {label}: {value}.")
    return warnings


def _is_supported_composed_value(value: str, source: str) -> bool:
    normalized = _normalize(value)
    for separator in (" in ", " - ", " / ", ", "):
        if separator not in normalized:
            continue
        parts = [part.strip() for part in normalized.split(separator) if part.strip()]
        if len(parts) > 1 and all(part in source for part in parts):
            return True
    return False


def _bullet_warnings(resume: StructuredResume, source_resume: str) -> list[str]:
    source = _normalize(source_resume)
    warnings: list[str] = []
    for bullet in _all_bullets(resume):
        evidence = [_normalize(item) for item in bullet.source_evidence if item.strip()]
        has_matching_evidence = any(item and item in source for item in evidence)
        if not has_matching_evidence:
            warnings.append(f"Missing source evidence for bullet: {bullet.text}")
        if any(
            re.search(pattern, bullet.text, re.I) for pattern in GENERIC_BULLET_PATTERNS
        ):
            warnings.append(
                f"Generic bullet needs stronger source detail: {bullet.text}"
            )
        if bullet.needs_user_metric and "[add metric]" in bullet.text.lower():
            bullet.text = _remove_metric_placeholder(bullet.text)
            warnings.append(
                f"Removed unsupported metric placeholder from bullet: {bullet.text}"
            )
        if _has_new_metric_claim(bullet.text, source_resume):
            warnings.append(f"Possible unsupported metric in bullet: {bullet.text}")
    return warnings


def _strict_compression_warnings(
    resume: StructuredResume, source_resume: str
) -> list[str]:
    source_bullets = [
        line.strip(" -*\t")
        for line in source_resume.splitlines()
        if line.strip().startswith(("-", "*", "•"))
    ]
    generated_bullets = _all_bullets(resume)
    warnings = []
    if len(source_bullets) > len(generated_bullets):
        warnings.append(
            "Strict one-page mode reduced lower-priority bullets before weakening retained bullets."
        )
    return warnings


def _all_bullets(resume: StructuredResume) -> list[ResumeBulletItem]:
    bullets: list[ResumeBulletItem] = []
    for item in resume.experience:
        bullets.extend(item.bullets)
    for item in resume.projects:
        bullets.extend(item.bullets)
    return bullets


def _remove_empty_sections(resume: StructuredResume) -> None:
    resume.skills = [
        group for group in resume.skills if group.label.strip() and group.skills
    ]
    resume.experience = [
        item for item in resume.experience if item.title.strip() and item.bullets
    ]
    resume.projects = [
        item
        for item in resume.projects
        if item.name.strip() and (item.bullets or item.technologies or item.links)
    ]
    resume.education = [
        item
        for item in resume.education
        if item.institution.strip()
        and (item.degree or item.graduation_date or item.details)
    ]
    resume.certifications = [
        item for item in resume.certifications if item.name.strip()
    ]
    resume.extra_sections = [
        section
        for section in resume.extra_sections
        if section.title.strip() and section.items
    ]


def _remove_metric_placeholder(text: str) -> str:
    cleaned = re.sub(
        r"\s*(?:as measured by|by|with)?\s*\[add metric\]\s*", " ", text, flags=re.I
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return f"{cleaned}."


def _has_new_metric_claim(generated_text: str, source_resume: str) -> bool:
    generated_metrics = {
        match.group(0).lower() for match in METRIC_PATTERN.finditer(generated_text)
    }
    generated_metrics.discard("add metric")
    if not generated_metrics:
        return False
    source = _normalize(source_resume)
    return any(metric not in source for metric in generated_metrics)


def _needs_source_check(value: str) -> bool:
    stripped = value.strip()
    if not stripped or PLACEHOLDER_PATTERN.fullmatch(stripped):
        return False
    return len(stripped) > 2


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()
