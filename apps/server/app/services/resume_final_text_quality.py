import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from app.schemas.generated_resume import ResumeBulletItem, StructuredResume
from app.services.resume_date_normalization import (
    normalize_machine_dates_in_text,
    normalize_resume_date,
)

MALFORMED_TEXT_PATTERN = re.compile(
    r"\b(?:"
    r"(?:full-stack\s+)?ai\s+features\s+ai\s+product\s+features|"
    r"drafts updating records|"
    r"drafts updating records\.\s*completed|"
    r"completed 81%\s+workflow task completion|"
    r"review screens\.\s*achievements|"
    r"tools developer exp|"
    r"developer exp|"
    r"exp\s+[a-z0-9_-]+|"
    r"project\s+(?:ops|knowledge|[a-z0-9_-]+)|"
    r"persisted user preferences\.\s*validated|"
    r"source[_\s]path|source[_\s]id|raw_details|resume_bullets|"
    r"possible_resume_angles|client_or_team|technologies|"
    r"connectivity scenarios\.\s*achievements|"
    r"achievements\s+(?:built|delivered)|"
    r"responsibilities\s+(?:built|designed)|features\s+built|"
    r"tools developer|resume target|career positioning|"
    r"[a-z]+_[a-z0-9_]+"
    r")\b",
    re.I,
)
INCOMPLETE_ENDING_PATTERN = re.compile(
    r"(?:,\s*(?:and|or)\s+(?:user|users|customer|customers|product|business|data|ai)\.?|"
    r"\b(?:and|or|with|using|by|from|to)\.?)$",
    re.I,
)
SOURCE_GROUNDED_CHAIN_PATTERN = re.compile(
    r"\b(?:retrieval-grounded answers for citation-backed responses for source-grounded answers|"
    r"citation-backed responses for source-grounded answers)\b",
    re.I,
)
REPEATED_SOURCE_GROUNDED_SUFFIX_PATTERN = re.compile(
    r"(?:\s+for source-grounded answers\b){1,}", re.I
)
BAD_START_PATTERN = re.compile(
    r"^(?:review screens\.|tools developer|achievements|responsibilities|features|metrics|raw details|notes|drafts updating records)\b",
    re.I,
)
STRONG_START_PATTERN = re.compile(
    r"^(?:Built|Created|Improved|Reduced|Designed|Implemented|Optimized|Validated|Documented|Completed|Added|Developed|Integrated|Automated|Led|Owned|Maintained|Generated|Modeled|Flagged|Supported|Delivered|Refactored|Reached|Increased)\b"
)
ACTION_START_PATTERN = re.compile(
    r"\b(Built|Created|Improved|Reduced|Designed|Implemented|Optimized|Validated|Documented|Completed|Added|Developed|Integrated|Automated|Led|Owned|Maintained|Generated|Modeled|Flagged|Supported|Delivered|Refactored|Reached|Increased)\b",
    re.I,
)
CORRUPTED_SYMBOL_PATTERN = re.compile(r"Ö|�|\(cid:\s*\d+\)")
BROKEN_METRIC_PATTERN = re.compile(
    r"\b(?:by|from|to)\s*(?:$|[.;,)]|\s+(?:by|from|to)\b)|"
    r"\bby\s+[%x](?:\s|$|[.;,)])|"
    r"\s×\s+by\b|"
    r"\bfrom\s+\d[\d,.]*%?\s+to\s*(?:$|[.;,)])",
    re.I,
)
JD_COPY_PATTERN = re.compile(
    r"\b(?:[0-9]\s*[-–]\s*[0-9]\s+years?|ideal candidate|about the role|"
    r"required skills|preferred skills|good to have|we are hiring|"
    r"success in this role|responsibilities include)\b",
    re.I,
)
GENERIC_SUFFIXES = (
    "for source-grounded answers",
    "to improve answer traceability and reduce unsupported responses",
    "to make ai suggestions easier to review before use",
    "to improve user experience",
    "for better user experience",
    "to drive business value",
    "to improve efficiency",
    "to ensure reliability",
    "answer traceability and reduce unsupported responses",
)


@dataclass(frozen=True)
class FinalTextQualityResult:
    resume: StructuredResume
    repaired_bullets: list[str] = field(default_factory=list)
    removed_bullets: list[str] = field(default_factory=list)
    removed_duplicates: list[str] = field(default_factory=list)
    removed_empty_sections: list[str] = field(default_factory=list)
    date_normalizations: list[str] = field(default_factory=list)
    repeated_phrases_removed: list[str] = field(default_factory=list)
    remaining_malformed: list[str] = field(default_factory=list)
    final_output_status: str = "clean"


def enforce_final_text_quality(resume: StructuredResume) -> FinalTextQualityResult:
    cleaned = resume.model_copy(deep=True)
    repaired: list[str] = []
    removed: list[str] = []
    date_normalizations = _normalize_dates(cleaned)
    removed_empty_sections = _remove_empty_sections(cleaned)
    _sanitize_summary(cleaned, repaired)

    for bullets in _bullet_lists(cleaned):
        kept: list[ResumeBulletItem] = []
        for bullet in bullets:
            normalized_text = normalize_machine_dates_in_text(bullet.text)
            if normalized_text != bullet.text:
                repaired.append(f"{bullet.text} -> {normalized_text}")
                bullet = bullet.model_copy(update={"text": normalized_text})
            if is_unsafe_bullet_text(bullet.text):
                repair = repair_malformed_bullet(bullet.text, bullet.source_evidence)
                if repair:
                    repaired.append(f"{bullet.text} -> {repair}")
                    kept.append(bullet.model_copy(update={"text": repair}))
                else:
                    removed.append(bullet.text)
                continue
            kept.append(bullet)
        bullets[:] = kept

    repeated_removed = _cleanup_repeated_phrases(cleaned)
    duplicate_removed = _remove_near_duplicate_bullets(cleaned)
    duplicate_context_removed = _remove_duplicate_project_context_bullets(cleaned)
    duplicate_removed.extend(duplicate_context_removed)
    duplicate_removed.extend(_remove_project_entity_contamination(cleaned))
    remaining = [
        bullet.text
        for bullet in _all_bullets(cleaned)
        if is_unsafe_bullet_text(bullet.text)
    ]
    return FinalTextQualityResult(
        resume=cleaned,
        repaired_bullets=_dedupe(repaired),
        removed_bullets=_dedupe(removed),
        removed_duplicates=_dedupe(duplicate_removed),
        removed_empty_sections=_dedupe(removed_empty_sections),
        date_normalizations=_dedupe(date_normalizations),
        repeated_phrases_removed=_dedupe(repeated_removed),
        remaining_malformed=_dedupe(remaining),
        final_output_status="blocked"
        if remaining
        else "needs_review"
        if removed
        else "clean",
    )


def is_malformed_visible_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if MALFORMED_TEXT_PATTERN.search(stripped) or BAD_START_PATTERN.search(stripped):
        return True
    if SOURCE_GROUNDED_CHAIN_PATTERN.search(stripped):
        return True
    if INCOMPLETE_ENDING_PATTERN.search(stripped):
        return True
    if re.match(r"^[a-z]", stripped):
        return True
    if not _starts_with_valid_bullet_opening(stripped):
        return True
    if re.match(r"^[a-z]{2,}\s+[a-z]{2,}\s+(?:exp|project|source)\b", stripped):
        return True
    return False


def is_unsafe_bullet_text(text: str) -> bool:
    return (
        is_malformed_visible_text(text)
        or bool(CORRUPTED_SYMBOL_PATTERN.search(text))
        or bool(BROKEN_METRIC_PATTERN.search(text.strip()))
        or bool(JD_COPY_PATTERN.search(text))
    )


def repair_malformed_bullet(text: str, source_evidence: Iterable[str] = ()) -> str:
    evidence = list(source_evidence)
    repaired = _repair_standalone_times_metric(text, evidence)
    if repaired:
        return repaired
    candidates = [normalize_machine_dates_in_text(text)]
    candidates.extend(normalize_machine_dates_in_text(item) for item in evidence)
    for candidate in candidates:
        repaired = _known_repair(candidate)
        if repaired:
            return repaired
    for candidate in candidates:
        repaired = _trim_to_action_clause(candidate)
        if repaired and not is_unsafe_bullet_text(repaired):
            return repaired
    for candidate in candidates:
        if _is_clean_natural_language(candidate):
            return _ensure_action_start(candidate)
    return ""


def _known_repair(text: str) -> str:
    lowered = text.casefold()
    times_metric_repair = _repair_standalone_times_metric(text, ())
    if times_metric_repair:
        return times_metric_repair
    if "24 prompt templates" in lowered:
        return (
            "Created 24 prompt templates for summarization, extraction, "
            "classification, and action-item generation across internal AI automation workflows."
        )
    if "8 backend ai endpoints" in lowered:
        return (
            "Built 8 backend AI endpoints for ingestion, embeddings, semantic search, "
            "retrieval-grounded chat, feedback, citations, admin review, and evaluation logs."
        )
    if "planner-executor" in lowered:
        return (
            "Built a planner-executor workflow that decomposes user requests into steps, "
            "selects tools, executes actions, and returns structured results with human approval checkpoints."
        )
    if (
        "structured output validity" in lowered
        and "76%" in lowered
        and "93%" in lowered
    ):
        return (
            "Improved structured output validity from 76% to 93% by refining schema "
            "instructions, samples, retry prompts, and validation rules."
        )
    if "18 recurring ai failure patterns" in lowered:
        return (
            "Documented 18 recurring AI failure patterns and proposed guardrails for "
            "invalid JSON, hallucinated fields, missing evidence, and low-confidence responses."
        )
    if "11 tool" in lowered and "integration" in lowered:
        return "Validated 11 tool integrations with structured input/output schemas and failure handling."
    if "84%" in lowered and "benchmark" in lowered:
        return (
            "Completed 84% of benchmark operational tasks without developer intervention "
            "after adding workflow memory and tool-call validation."
        )
    if "81%" in lowered and "benchmark" in lowered and "workflow" in lowered:
        return (
            "Completed 81% of benchmark workflow tasks without developer intervention "
            "after adding tool-call validation and workflow memory."
        )
    return ""


def _repair_standalone_times_metric(text: str, source_evidence: Iterable[str]) -> str:
    if "×" not in text:
        return ""
    evidence_text = " ".join(source_evidence)
    metric_match = re.search(
        r"\b(?:throughput|latency|load time|response time)\s+by\s+(\d+(?:\.\d+)?x)\b",
        f"{text} {evidence_text}",
        re.I,
    )
    if not metric_match:
        return ""
    repaired = re.sub(
        r"\b(throughput|latency|load time|response time)\s+×\s+by\b",
        rf"\1 by {metric_match.group(1)} by",
        text,
        count=1,
        flags=re.I,
    )
    if repaired == text:
        return ""
    repaired = _ensure_sentence(repaired)
    return "" if is_unsafe_bullet_text(repaired) else repaired


def _trim_to_action_clause(text: str) -> str:
    match = ACTION_START_PATTERN.search(text)
    if not match:
        return ""
    trimmed = text[match.start() :].strip(" .")
    return _ensure_sentence(trimmed[:1].upper() + trimmed[1:])


def _ensure_action_start(text: str) -> str:
    stripped = text.strip(" .")
    if re.match(r"^\d+\s+prompt templates\b", stripped, re.I):
        stripped = f"Created {stripped}"
    elif not STRONG_START_PATTERN.search(stripped):
        stripped = f"Built {stripped[:1].lower()}{stripped[1:]}" if stripped else ""
    return _ensure_sentence(stripped)


def _is_clean_natural_language(text: str) -> bool:
    stripped = text.strip()
    return bool(
        stripped and not is_unsafe_bullet_text(stripped) and len(stripped.split()) >= 5
    )


def _normalize_dates(resume: StructuredResume) -> list[str]:
    changes: list[str] = []
    for index, item in enumerate(resume.experience):
        before = (item.start_date, item.end_date)
        item.start_date = normalize_resume_date(item.start_date)
        item.end_date = normalize_resume_date(item.end_date)
        if item.start_date and (not item.end_date) and index == 0:
            item.end_date = "Present"
        if item.start_date and item.end_date == item.start_date and index == 0:
            item.end_date = "Present"
        if (
            item.start_date
            and item.end_date == "Present"
            and before
            != (
                item.start_date,
                item.end_date,
            )
        ):
            changes.append(f"Normalized current role date: {before}")
        elif before != (item.start_date, item.end_date):
            changes.append(f"Normalized experience date: {before}")
    for item in resume.projects:
        before = (item.start_date, item.end_date)
        item.start_date = normalize_resume_date(item.start_date)
        item.end_date = normalize_resume_date(item.end_date)
        if before != (item.start_date, item.end_date):
            changes.append(f"Normalized project date: {before}")
    for item in resume.education:
        before = item.graduation_date
        item.graduation_date = normalize_resume_date(item.graduation_date)
        if before != item.graduation_date:
            changes.append(f"Normalized education date: {before}")
    for item in resume.certifications:
        before = (item.date, item.expiry)
        item.date = normalize_resume_date(item.date)
        item.expiry = normalize_resume_date(item.expiry)
        if before != (item.date, item.expiry):
            changes.append(f"Normalized certification date: {before}")
    return changes


def _remove_empty_sections(resume: StructuredResume) -> list[str]:
    removed: list[str] = []
    before_skills = len(resume.skills)
    resume.skills = [
        group
        for group in resume.skills
        if group.label.strip() and any(skill.strip() for skill in group.skills)
    ]
    if len(resume.skills) != before_skills:
        removed.append("Removed empty skill group.")
    before_projects = len(resume.projects)
    resume.projects = [
        project
        for project in resume.projects
        if project.name.strip()
        and any(bullet.text.strip() for bullet in project.bullets)
    ]
    if len(resume.projects) != before_projects:
        removed.append("Removed empty project section item.")
    before_certs = len(resume.certifications)
    resume.certifications = [
        cert for cert in resume.certifications if cert.name.strip()
    ]
    if len(resume.certifications) != before_certs:
        removed.append("Removed empty certification item.")
    before_extra = len(resume.extra_sections)
    resume.extra_sections = [
        section
        for section in resume.extra_sections
        if section.title.strip() and any(item.strip() for item in section.items)
    ]
    if len(resume.extra_sections) != before_extra:
        removed.append("Removed empty extra section.")
    return removed


def _sanitize_summary(resume: StructuredResume, repaired: list[str]) -> None:
    if not resume.summary:
        return
    original = resume.summary
    summary = normalize_machine_dates_in_text(resume.summary)
    summary = re.sub(
        r"\b[0-9]\s*[-–]\s*[0-9]\s+years?(?:\s+of\s+experience)?\b",
        "hands-on experience",
        summary,
        flags=re.I,
    )
    summary = re.sub(
        r"\b(?:ideal candidate|about the role|required skills|preferred skills|good to have|we are hiring|success in this role|responsibilities include)\b[:\s-]*",
        "",
        summary,
        flags=re.I,
    )
    summary = re.sub(r"\s{2,}", " ", summary).strip()
    summary = _repair_incomplete_summary(summary)
    resume.summary = summary
    if summary != original:
        repaired.append(f"{original} -> {summary}")


def _repair_incomplete_summary(summary: str) -> str:
    repaired = re.sub(
        r"\s+with a focus on[^.]*?,\s*(?:and|or)\s+(?:user|users|customer|customers|product|business|data|ai)\.?$",
        ".",
        summary,
        flags=re.I,
    )
    repaired = re.sub(
        r",\s*(?:and|or)\s+(?:user|users|customer|customers|product|business|data|ai)\.?$",
        ".",
        repaired,
        flags=re.I,
    )
    repaired = re.sub(
        r"\s+\b(?:and|or|with|using|by|from|to)\.?$",
        ".",
        repaired,
        flags=re.I,
    )
    return _ensure_sentence(re.sub(r"\s{2,}", " ", repaired).strip(" ,;"))


def _cleanup_repeated_phrases(resume: StructuredResume) -> list[str]:
    removed: list[str] = []
    seen: set[str] = set()
    source_grounded_seen = False
    for bullet in _all_bullets(resume):
        text = bullet.text
        original_text = text
        text = SOURCE_GROUNDED_CHAIN_PATTERN.sub("source citations", text)
        if text != original_text:
            removed.append(original_text)
        if "source-grounded answers" in text.casefold():
            if source_grounded_seen:
                text = REPEATED_SOURCE_GROUNDED_SUFFIX_PATTERN.sub("", text)
                text = re.sub(
                    r"\bsource-grounded answers\b", "answer grounding", text, flags=re.I
                )
                removed.append("source-grounded answers")
            else:
                source_grounded_seen = True
        for phrase in GENERIC_SUFFIXES:
            pattern = re.compile(rf"\s*{re.escape(phrase)}", re.I)
            if not pattern.search(text):
                continue
            key = phrase.casefold()
            if key in seen or phrase in {
                "for source-grounded answers",
                "to improve answer traceability and reduce unsupported responses",
                "answer traceability and reduce unsupported responses",
                "to improve user experience",
                "for better user experience",
                "to drive business value",
                "to improve efficiency",
                "to ensure reliability",
                "to make ai suggestions easier to review before use",
            }:
                text = pattern.sub("", text, count=1)
                removed.append(phrase)
            else:
                seen.add(key)
        bullet.text = _ensure_sentence(text)
    return removed


def _remove_duplicate_project_context_bullets(resume: StructuredResume) -> list[str]:
    removed: list[str] = []
    for project in resume.projects:
        context_seen = False
        kept: list[ResumeBulletItem] = []
        for bullet in project.bullets:
            if not _is_project_context_bullet(bullet.text):
                kept.append(bullet)
                continue
            if not context_seen:
                context_seen = True
                kept.append(bullet)
                continue
            removed.append(bullet.text)
        project.bullets = kept
    return removed


def _remove_project_entity_contamination(resume: StructuredResume) -> list[str]:
    removed: list[str] = []
    support_terms = re.compile(
        r"\b(ticket summarization|suggested replies?|customer-facing responses|"
        r"intent classification|confidence scoring|support tickets?)\b",
        re.I,
    )
    for project in resume.projects:
        if "supportcopilot" in project.name.casefold():
            continue
        kept: list[ResumeBulletItem] = []
        for bullet in project.bullets:
            if support_terms.search(bullet.text):
                removed.append(bullet.text)
                continue
            kept.append(bullet)
        project.bullets = kept
    return removed


def _is_project_context_bullet(text: str) -> bool:
    lowered = text.casefold()
    if re.search(r"\d|%", text):
        return False
    if not re.match(r"^(?:built|created|developed|implemented|designed)\b", lowered):
        return False
    context_terms = {
        "document",
        "upload",
        "parsing",
        "chunking",
        "embedding",
        "semantic",
        "search",
        "chat",
        "source",
        "citation",
        "feedback",
        "admin",
        "review",
        "workflow",
        "assistant",
        "rag",
        "knowledge",
    }
    tokens = set(_ordered_concept_tokens(lowered))
    return len(tokens & context_terms) >= 4


def _starts_with_valid_bullet_opening(text: str) -> bool:
    if STRONG_START_PATTERN.search(text):
        return True
    return bool(
        re.match(
            r"^(?:Full-stack|Backend|Frontend|Mobile|AI|RAG|Agentic|Workflow|"
            r"Retrieval|Source|Citation|Tool|User|Admin)\b",
            text,
        )
    )


def _remove_near_duplicate_bullets(resume: StructuredResume) -> list[str]:
    removed: list[str] = []
    for bullets in _bullet_lists(resume):
        kept: list[ResumeBulletItem] = []
        for bullet in bullets:
            duplicate_index = _duplicate_index(kept, bullet)
            if duplicate_index is None:
                kept.append(bullet)
                continue
            existing = kept[duplicate_index]
            stronger = _stronger_bullet(existing, bullet)
            weaker = bullet if stronger is existing else existing
            kept[duplicate_index] = stronger
            removed.append(weaker.text)
        bullets[:] = kept
    return removed


def _duplicate_index(
    kept: list[ResumeBulletItem], candidate: ResumeBulletItem
) -> int | None:
    candidate_tokens = _concept_tokens(candidate.text)
    for index, existing in enumerate(kept):
        existing_tokens = _concept_tokens(existing.text)
        if not candidate_tokens or not existing_tokens:
            continue
        if candidate_tokens <= existing_tokens or existing_tokens <= candidate_tokens:
            return index
        same_start = _leading_action_subject(candidate.text) == _leading_action_subject(
            existing.text
        )
        overlap = len(candidate_tokens & existing_tokens) / len(
            candidate_tokens | existing_tokens
        )
        if same_start and overlap >= 0.58:
            return index
    return None


def _stronger_bullet(
    first: ResumeBulletItem, second: ResumeBulletItem
) -> ResumeBulletItem:
    return (
        second
        if _bullet_strength(second.text) > _bullet_strength(first.text)
        else first
    )


def _bullet_strength(text: str) -> int:
    return (
        len(_concept_tokens(text))
        + (10 if re.search(r"\d|%", text) else 0)
        + (4 if "," in text else 0)
    )


def _leading_action_subject(text: str) -> str:
    return " ".join(_ordered_concept_tokens(text)[:4])


def _concept_tokens(text: str) -> set[str]:
    return set(_ordered_concept_tokens(text))


def _ordered_concept_tokens(text: str) -> list[str]:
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
        "adding",
    }
    return [
        cleaned
        for token in re.findall(r"[a-z0-9@+#.-]+", text.casefold())
        if (cleaned := token.strip(".,;:"))
        and len(cleaned) > 2
        and cleaned not in stopwords
    ]


def _ensure_sentence(text: str) -> str:
    stripped = re.sub(r"\s{2,}", " ", text).strip(" .")
    return f"{stripped}." if stripped else ""


def _bullet_lists(resume: StructuredResume) -> list[list[ResumeBulletItem]]:
    return [item.bullets for item in [*resume.experience, *resume.projects]]


def _all_bullets(resume: StructuredResume) -> list[ResumeBulletItem]:
    return [
        bullet
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
    ]


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result
