from dataclasses import asdict, dataclass, field
from io import BytesIO
import re

from docx import Document
from pypdf import PdfReader

from app.schemas.generated_resume import StructuredResume
from app.services.resume_date_normalization import has_machine_date
from app.services.resume_final_text_quality import (
    BROKEN_METRIC_PATTERN,
    CORRUPTED_SYMBOL_PATTERN,
    JD_COPY_PATTERN,
    MALFORMED_TEXT_PATTERN,
    enforce_final_text_quality,
)
from app.services.resume_markdown_renderer import render_resume_markdown

Severity = str

EMPTY_SECTION_PATTERN = re.compile(
    r"(?im)^(?:[-*]\s*)?(?:skills\s*[-:]\s*)?(?P<label>[A-Za-z &/+]+):\s*$"
)
JAMMED_EDUCATION_PATTERN = re.compile(
    r"\b(?:Bachelor|Master|B\.?Tech|M\.?Tech|University|College)\b.+\b(?:Bachelor|Master|B\.?Tech|M\.?Tech|University|College)\b",
    re.I,
)
PROJECT_HEADING_PATTERN = re.compile(r"(?m)^#{2,3}\s+(.+)$")
GENERIC_REPEAT_PHRASES = (
    "to improve answer traceability and reduce unsupported responses",
    "to make AI suggestions easier to review before use",
    "for better user experience",
    "to drive business value",
    "to improve efficiency",
    "to ensure reliability",
)


@dataclass(frozen=True)
class ExportTextValidationReport:
    export_text_safe: bool
    severity: Severity
    corrupted_symbols: list[str] = field(default_factory=list)
    malformed_fragments: list[str] = field(default_factory=list)
    broken_metrics: list[str] = field(default_factory=list)
    date_issues: list[str] = field(default_factory=list)
    jd_copy_leakage: list[str] = field(default_factory=list)
    empty_sections: list[str] = field(default_factory=list)
    repeated_phrases: list[str] = field(default_factory=list)
    duplicate_bullets: list[str] = field(default_factory=list)
    parseability_warnings: list[str] = field(default_factory=list)
    repair_actions: list[str] = field(default_factory=list)
    suggested_user_actions: list[str] = field(default_factory=list)

    def model_dump(self) -> dict[str, object]:
        return asdict(self)


def validate_export_text(
    text: str,
    *,
    resume: StructuredResume | None = None,
    source_label: str = "export text",
) -> ExportTextValidationReport:
    lines = _logical_lines([line.strip() for line in text.splitlines() if line.strip()])
    bullets = [_strip_bullet(line) for line in lines if _looks_like_bullet(line)]
    corrupted = _dedupe(_match_lines(lines, CORRUPTED_SYMBOL_PATTERN))
    malformed = _dedupe(_match_lines(lines, MALFORMED_TEXT_PATTERN))
    broken_metrics = _dedupe(_match_lines(lines, BROKEN_METRIC_PATTERN))
    jd_leaks = _dedupe(_match_lines(lines, JD_COPY_PATTERN))
    date_issues = _date_issues(text, resume)
    empty_sections = _empty_sections(text, resume)
    repeated = _repeated_phrases(text)
    duplicates = _duplicate_bullets(bullets)
    parseability = _parseability_warnings(text, resume)

    block_reasons = [
        *corrupted,
        *malformed,
        *broken_metrics,
        *jd_leaks,
        *empty_sections,
    ]
    warning_reasons = [*date_issues, *repeated, *duplicates, *parseability]
    severity = "pass"
    if warning_reasons:
        severity = "warning"
    if block_reasons:
        severity = "block"
    safe = severity != "block"
    actions: list[str] = []
    if resume and not safe:
        quality = enforce_final_text_quality(resume)
        actions.extend(quality.repaired_bullets)
        actions.extend(quality.removed_bullets)
        actions.extend(quality.removed_empty_sections)
    suggestions: list[str] = []
    if corrupted or broken_metrics:
        suggestions.append("Review metric rendering issue before export.")
    if malformed:
        suggestions.append("Review malformed final text before export.")
    if jd_leaks:
        suggestions.append("Remove JD-only wording from the final resume.")
    if date_issues:
        suggestions.append("Review date formatting issue.")
    if empty_sections:
        suggestions.append("Remove empty visible sections before export.")
    if not safe:
        suggestions.append(f"{source_label} needs review before applying.")
    return ExportTextValidationReport(
        export_text_safe=safe,
        severity=severity,
        corrupted_symbols=corrupted,
        malformed_fragments=malformed,
        broken_metrics=broken_metrics,
        date_issues=_dedupe(date_issues),
        jd_copy_leakage=jd_leaks,
        empty_sections=_dedupe(empty_sections),
        repeated_phrases=_dedupe(repeated),
        duplicate_bullets=_dedupe(duplicates),
        parseability_warnings=_dedupe(parseability),
        repair_actions=_dedupe(actions),
        suggested_user_actions=_dedupe(suggestions),
    )


def _logical_lines(lines: list[str]) -> list[str]:
    logical: list[str] = []
    for line in lines:
        if (
            logical
            and re.search(r"\b(?:by|from|to|with|using|through)\s*$", logical[-1], re.I)
            and _looks_like_wrapped_continuation(line)
        ):
            logical[-1] = f"{logical[-1]} {line}"
            continue
        logical.append(line)
    return logical


def _looks_like_wrapped_continuation(line: str) -> bool:
    if _looks_like_bullet(line) or EMPTY_SECTION_PATTERN.match(line):
        return False
    return bool(re.match(r"^(?:[a-z]|\d|[%$])", line.strip()))


def validate_resume_export_object(
    resume: StructuredResume,
) -> ExportTextValidationReport:
    return validate_export_text(
        render_resume_markdown(resume),
        resume=resume,
        source_label="canonical resume text",
    )


def extract_pdf_text(content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        return ""


def extract_docx_text(content: bytes) -> str:
    try:
        document = Document(BytesIO(content))
    except Exception:
        return ""
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def export_score_cap(
    report: ExportTextValidationReport,
) -> tuple[float | None, str | None]:
    if report.corrupted_symbols or report.broken_metrics:
        return 75.0, "Metric rendering issue found in final export text."
    if report.malformed_fragments:
        return 72.0, "Malformed final text found in final export text."
    if report.empty_sections:
        return 70.0, "Empty visible section found in final export text."
    if report.jd_copy_leakage:
        return 85.0, "JD-only wording found in final export text."
    if any("Present" in issue for issue in report.date_issues):
        return 88.0, "Date formatting issue found in final export text."
    if report.date_issues:
        return 85.0, "Machine date found in final export text."
    if not report.export_text_safe:
        return 70.0, "Final export text needs review."
    return None, None


def _date_issues(text: str, resume: StructuredResume | None) -> list[str]:
    issues: list[str] = []
    if has_machine_date(text):
        issues.append("Date formatting issue: machine date appears in final text.")
    if resume:
        for index, item in enumerate(resume.experience):
            if index == 0 and item.start_date and not item.end_date:
                issues.append(
                    f"Date formatting issue: current role missing Present for {item.title}."
                )
            if (item.end_date or "").casefold() == "present" and item.start_date:
                expected_dash = f"{item.start_date} - Present"
                expected_en = f"{item.start_date} – Present"
                expected_tex = f"{item.start_date} -- Present"
                if all(
                    item not in text
                    for item in (expected_dash, expected_en, expected_tex)
                ):
                    issues.append(
                        f"Date formatting issue: current role missing Present for {item.title}."
                    )
    return issues


def _empty_sections(text: str, resume: StructuredResume | None) -> list[str]:
    issues = [match.group(0).strip() for match in EMPTY_SECTION_PATTERN.finditer(text)]
    if resume:
        for project in resume.projects:
            if project.name and not project.bullets:
                issues.append(f"Project has no bullet: {project.name}")
        for group in resume.skills:
            if group.label and not any(skill.strip() for skill in group.skills):
                issues.append(f"Skill group has no items: {group.label}")
    return issues


def _parseability_warnings(text: str, resume: StructuredResume | None) -> list[str]:
    warnings: list[str] = []
    for line in text.splitlines():
        if JAMMED_EDUCATION_PATTERN.search(line):
            warnings.append("Education line may contain jammed entries.")
    if resume and len(resume.education) > 1:
        education_names = [
            item.institution for item in resume.education if item.institution.strip()
        ]
        for line in text.splitlines():
            if sum(1 for name in education_names if name in line) > 1:
                warnings.append("Education entries appear jammed together.")
    return warnings


def _repeated_phrases(text: str) -> list[str]:
    repeated: list[str] = []
    lowered = text.casefold()
    for phrase in GENERIC_REPEAT_PHRASES:
        if lowered.count(phrase.casefold()) > 1:
            repeated.append(phrase)
        elif phrase.casefold() in lowered and phrase.casefold() != (
            "to improve answer traceability and reduce unsupported responses"
        ):
            repeated.append(phrase)
    repeated.extend(_repeated_word_ngrams(_strip_proper_nouns(text)))
    return repeated


def _duplicate_bullets(bullets: list[str]) -> list[str]:
    duplicates: list[str] = []
    seen: list[tuple[str, set[str]]] = []
    for bullet in bullets:
        tokens = _claim_tokens(bullet)
        normalized = " ".join(sorted(tokens))
        for existing_text, existing_tokens in seen:
            if not tokens or not existing_tokens:
                continue
            if tokens <= existing_tokens or existing_tokens <= tokens:
                duplicates.append(min((bullet, existing_text), key=len))
                break
            overlap = len(tokens & existing_tokens) / len(tokens | existing_tokens)
            if overlap >= 0.78:
                duplicates.append(min((bullet, existing_text), key=len))
                break
        else:
            seen.append((normalized, tokens))
    return duplicates


def _match_lines(lines: list[str], pattern: re.Pattern[str]) -> list[str]:
    return [line for line in lines if pattern.search(line)]


def _looks_like_bullet(line: str) -> bool:
    return bool(re.match(r"^[-*•]\s+", line.strip()))


def _strip_bullet(line: str) -> str:
    return re.sub(r"^[-*•]\s+", "", line.strip())


def _strip_proper_nouns(text: str) -> str:
    return re.sub(r"\b[A-Z][A-Za-z0-9+#.-]*(?:\s+[A-Z][A-Za-z0-9+#.-]*)*\b", "", text)


def _repeated_word_ngrams(text: str) -> list[str]:
    words = re.findall(r"[a-z][a-z0-9'-]+", text.casefold())
    counts: dict[str, int] = {}
    for index in range(0, max(len(words) - 4, 0)):
        phrase = " ".join(words[index : index + 5])
        if _generic_ngram(phrase):
            counts[phrase] = counts.get(phrase, 0) + 1
    return [phrase for phrase, count in counts.items() if count > 1]


def _generic_ngram(phrase: str) -> bool:
    return any(
        phrase.startswith(prefix)
        for prefix in ("to improve", "to make", "to ensure", "for better", "to drive")
    )


def _claim_tokens(text: str) -> set[str]:
    stopwords = {
        "and",
        "the",
        "for",
        "with",
        "into",
        "from",
        "that",
        "using",
        "through",
        "after",
        "built",
        "created",
        "developed",
        "designed",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9@+#.-]+", text.casefold())
        if len(token) > 2 and token not in stopwords
    }


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.casefold().strip()
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result
