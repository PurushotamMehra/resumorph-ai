import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from app.schemas.generated_resume import StructuredResume
from app.services.resume_evidence_cards import (
    EvidenceCard,
    extract_evidence_cards,
    validate_metric_usage,
)
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_source_normalization import (
    expand_supported_terms,
    normalize_term,
)
from app.services.resume_writing_policy import (
    cleanup_repeated_outcome_phrases,
    find_inflated_phrases,
    sanitize_resume_style,
)


@dataclass(frozen=True)
class ResumeTextValidationReport:
    inflated_phrases: list[str] = field(default_factory=list)
    style_rewrites: list[str] = field(default_factory=list)
    unsupported_skills: list[str] = field(default_factory=list)
    unsupported_tools: list[str] = field(default_factory=list)
    unsupported_metrics: list[str] = field(default_factory=list)
    metric_label_drifts: list[str] = field(default_factory=list)
    repeated_phrases: list[str] = field(default_factory=list)
    repeated_bullets: list[str] = field(default_factory=list)
    source_supported_claims: list[str] = field(default_factory=list)
    possible_source_gaps: list[str] = field(default_factory=list)
    final_resume_issues: list[str] = field(default_factory=list)
    resolved_generation_issues: list[str] = field(default_factory=list)
    source_review_notes: list[str] = field(default_factory=list)


def validate_resume_text(
    resume: str | StructuredResume,
    evidence_cards: Iterable[EvidenceCard] | None = None,
    jd_analysis: Any | None = None,
    selected_profile_content: Any | None = None,
) -> ResumeTextValidationReport:
    del jd_analysis, selected_profile_content
    text = (
        render_resume_markdown(resume)
        if isinstance(resume, StructuredResume)
        else resume
    )
    cards = list(evidence_cards or [])
    source_text = "\n".join(card.fact_text for card in cards)
    style = sanitize_resume_style(text, source_text)
    metric_report = validate_metric_usage(text, cards)
    repeated_phrases = [
        phrase
        for result in cleanup_repeated_outcome_phrases(_resume_lines(text))
        for phrase in result.repeated_phrases_removed
    ]
    repeated_bullets = _repeated_bullets(text)
    supported_terms = expand_supported_terms(
        term
        for card in cards
        for term in [*card.allowed_terms, *card.skills, *card.tools]
    )
    unsupported_terms = _unsupported_visible_terms(text, supported_terms)
    source_supported = [
        card.fact_text
        for card in cards
        if card.fact_text and card.fact_text.casefold() in text.casefold()
    ]

    final_issues = [
        *[f"Needs source review: {term}" for term in unsupported_terms],
        *[
            f"Unsupported by selected evidence: {metric.raw_text}"
            for metric in metric_report.unsupported_metrics
        ],
        *metric_report.metric_label_drifts,
    ]
    source_notes = []
    if style.inflated_phrases:
        source_notes.append("Style softened")
    if metric_report.metric_label_drifts:
        source_notes.append("Metric wording drift")
    if unsupported_terms or metric_report.unsupported_metrics:
        source_notes.append("Needs source review")

    return ResumeTextValidationReport(
        inflated_phrases=find_inflated_phrases(text),
        style_rewrites=style.style_rewrites,
        unsupported_skills=unsupported_terms,
        unsupported_tools=unsupported_terms,
        unsupported_metrics=[
            metric.raw_text for metric in metric_report.unsupported_metrics
        ],
        metric_label_drifts=metric_report.metric_label_drifts,
        repeated_phrases=_dedupe(repeated_phrases),
        repeated_bullets=repeated_bullets,
        source_supported_claims=source_supported,
        possible_source_gaps=unsupported_terms,
        final_resume_issues=_dedupe(final_issues),
        resolved_generation_issues=[*style.style_rewrites, *repeated_phrases],
        source_review_notes=_dedupe(source_notes),
    )


def validate_resume_text_against_profile(
    resume: str | StructuredResume, profile
) -> ResumeTextValidationReport:
    return validate_resume_text(resume, extract_evidence_cards(profile))


def _resume_lines(text: str) -> list[str]:
    return [
        re.sub(r"^\s*[-*]\s*", "", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]


def _repeated_bullets(text: str) -> list[str]:
    seen: set[str] = set()
    repeated: list[str] = []
    for line in _resume_lines(text):
        normalized = " ".join(sorted(set(re.findall(r"[a-z0-9+#.]+", line.casefold()))))
        if not normalized:
            continue
        if normalized in seen:
            repeated.append(line)
        seen.add(normalized)
    return repeated


def _unsupported_visible_terms(text: str, supported_terms: set[str]) -> list[str]:
    candidates = re.findall(
        r"\b(?:OpenAI|Gemini|Claude|DeepSeek|Kubernetes|Postgres|PostgreSQL|REST|Microservices?|Tool Calling|Tool use|Human approval)\b",
        text,
        re.I,
    )
    return _dedupe(
        candidate
        for candidate in candidates
        if normalize_term(candidate) not in supported_terms
    )


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if not item:
            continue
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result
