from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.ai.base import AIProviderError, BaseAIProvider
from app.schemas.generated_resume import (
    ResumeBulletItem,
    StructuredResume,
)
from app.schemas.job_target import (
    EvidenceRetrievalResult,
    JDAnalysis,
    JDResumeGenerationSettings,
    JDResumePlan,
    JDResumePlanItem,
    JDResumeScoringRubric,
)
from app.schemas.master_profile import MasterProfile
from app.schemas.resume_critic import (
    ResumeCriticIssue,
    ResumeCriticReport,
    ResumeEditSuggestion,
    ResumeScoreBreakdown,
)
from app.services.resume_evidence_cards import (
    EvidenceCard,
    extract_evidence_cards,
    validate_metric_usage,
)
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_source_normalization import normalize_term

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9+#./-]*", re.I)
METRIC_NUMBER_PATTERN = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:%|x|ms|s|sec|seconds|hours|days)?\b", re.I
)
ACTION_VERB_PATTERN = re.compile(
    r"^(?:built|created|delivered|developed|implemented|improved|increased|"
    r"reduced|optimized|validated|added|designed|automated|led|owned)\b",
    re.I,
)
WEAK_BULLET_PATTERN = re.compile(
    r"\b(?:worked on|responsible for|helped with|familiar with|exposure to)\b",
    re.I,
)
AWKWARD_SUMMARY_PATTERN = re.compile(
    r"\b(?:hands-on experience to|experience to deliver|experience to build|"
    r"experience to create|experience to improve)\b",
    re.I,
)
INCOMPLETE_CLAUSE_PATTERN = re.compile(
    r"(?:\b(?:using|with|through|by|for|to|and|or)\.?$|,\s*(?:and|or)\.?$)",
    re.I,
)
SUPPORTED_CLAIM_RISK_PATTERN = re.compile(
    r"\b(?:expert|enterprise-grade|production-grade|at scale|millions of users|"
    r"zero downtime|guaranteed|owned roadmap|revenue)\b",
    re.I,
)


def critique_resume_deterministic(
    *,
    resume: StructuredResume,
    profile: MasterProfile,
    jd_analysis: JDAnalysis,
    rubric: JDResumeScoringRubric | None,
    resume_plan: JDResumePlan | None,
    evidence_retrieval: EvidenceRetrievalResult | None = None,
    ai_generation_diagnostics: dict[str, Any] | None = None,
    layout_diagnostics: dict[str, Any] | None = None,
    settings: JDResumeGenerationSettings | None = None,
) -> ResumeCriticReport:
    """Role-agnostic deterministic critic for the final JD resume."""
    evidence_cards = extract_evidence_cards(profile)
    issues: list[ResumeCriticIssue] = []
    suggestions: list[ResumeEditSuggestion] = []
    visible_text = _visible_text(resume)
    normalized_visible = normalize_term(visible_text)
    required = _dedupe(
        [
            *(rubric.required_keywords if rubric else jd_analysis.required_skills),
            *jd_analysis.required_skills,
        ]
    )
    preferred = _dedupe(
        [
            *(rubric.preferred_keywords if rubric else jd_analysis.preferred_skills),
            *(rubric.high_value_keywords if rubric else []),
            *jd_analysis.preferred_skills,
        ]
    )

    missing_required = [
        keyword
        for keyword in required[:20]
        if keyword and normalize_term(keyword) not in normalized_visible
    ]
    for keyword in missing_required:
        supported = _supporting_evidence(keyword, evidence_cards)
        issue = ResumeCriticIssue(
            issue_type="missing_required_keyword",
            severity="high" if supported else "medium",
            section="resume",
            problem=f"Required JD keyword is missing from the visible resume: {keyword}.",
            suggested_fix=(
                "Add the keyword only where source evidence already supports it."
                if supported
                else "Keep it as a truthful gap until the Master Profile has evidence."
            ),
            evidence_ids=[card.id for card in supported[:3]],
            safe_to_auto_apply=bool(supported),
        )
        issues.append(issue)
        suggestions.append(
            ResumeEditSuggestion(
                action="add_supported_keyword" if supported else "manual_review",
                section="resume",
                suggested_text=keyword,
                reason=issue.problem,
                evidence_ids=issue.evidence_ids,
                safe_to_auto_apply=False,
            )
        )

    covered_preferred = [
        keyword
        for keyword in preferred[:24]
        if keyword and normalize_term(keyword) in normalized_visible
    ]
    if preferred and len(covered_preferred) / max(len(preferred[:24]), 1) < 0.35:
        issues.append(
            ResumeCriticIssue(
                issue_type="weak_preferred_keyword_coverage",
                severity="medium",
                section="resume",
                problem="Preferred/high-value JD keyword coverage is weak.",
                suggested_fix="Review supported preferred keywords and add only source-backed terms if space allows.",
                safe_to_auto_apply=False,
            )
        )

    _check_summary(
        resume=resume,
        rubric=rubric,
        jd_analysis=jd_analysis,
        evidence_cards=evidence_cards,
        issues=issues,
        suggestions=suggestions,
    )
    _check_bullets(
        resume=resume,
        evidence_cards=evidence_cards,
        issues=issues,
        suggestions=suggestions,
    )
    _check_plan_selection(
        resume=resume,
        jd_terms=_dedupe([*required, *preferred]),
        resume_plan=resume_plan,
        issues=issues,
        suggestions=suggestions,
    )
    _check_generation_and_layout_diagnostics(
        issues=issues,
        suggestions=suggestions,
        ai_generation_diagnostics=ai_generation_diagnostics,
        layout_diagnostics=layout_diagnostics,
        evidence_retrieval=evidence_retrieval,
        settings=settings,
    )
    _check_section_density(resume, issues)

    scores = _score_breakdown(
        issues=issues,
        required_count=len(required[:20]),
        missing_required_count=len(missing_required),
        preferred_count=len(preferred[:24]),
        preferred_covered_count=len(covered_preferred),
    )
    return ResumeCriticReport(
        mode="deterministic",
        scores=scores,
        issues=_dedupe_issues(issues),
        edit_suggestions=_dedupe_suggestions(suggestions),
        auto_edit_pass_ran=False,
        auto_edits_applied=[],
        summary=_summary(scores, issues),
    )


async def critique_resume(
    *,
    resume: StructuredResume,
    profile: MasterProfile,
    jd_analysis: JDAnalysis,
    rubric: JDResumeScoringRubric | None,
    resume_plan: JDResumePlan | None,
    evidence_retrieval: EvidenceRetrievalResult | None = None,
    ai_generation_diagnostics: dict[str, Any] | None = None,
    layout_diagnostics: dict[str, Any] | None = None,
    settings: JDResumeGenerationSettings | None = None,
    provider: BaseAIProvider | None = None,
) -> ResumeCriticReport:
    deterministic = critique_resume_deterministic(
        resume=resume,
        profile=profile,
        jd_analysis=jd_analysis,
        rubric=rubric,
        resume_plan=resume_plan,
        evidence_retrieval=evidence_retrieval,
        ai_generation_diagnostics=ai_generation_diagnostics,
        layout_diagnostics=layout_diagnostics,
        settings=settings,
    )
    fallback_reason = _preflight_fallback_reason(provider)
    if fallback_reason:
        return deterministic.model_copy(
            update={
                "critic_fallback_used": True,
                "critic_failed_reason": fallback_reason,
            }
        )
    try:
        assert provider is not None
        prompt = _build_ai_prompt(
            resume=resume,
            jd_analysis=jd_analysis,
            rubric=rubric,
            resume_plan=resume_plan,
            evidence_retrieval=evidence_retrieval,
            deterministic=deterministic,
            evidence_cards=extract_evidence_cards(profile),
            layout_diagnostics=layout_diagnostics,
        )
        response = await provider.generate(prompt, **_provider_json_kwargs(provider))
        ai_report = _parse_ai_report(response)
        return _merge_reports(deterministic, ai_report)
    except (AIProviderError, ValidationError, ValueError, TypeError) as exc:
        logger.warning("ai_resume_critic_fallback reason=%s", exc)
        return deterministic.model_copy(
            update={
                "critic_fallback_used": True,
                "critic_failed_reason": str(exc)[:240],
            }
        )


def compact_resume_critic_diagnostics(report: ResumeCriticReport) -> dict[str, Any]:
    return {
        "critic_version": report.critic_version,
        "mode": report.mode,
        "overall_score": report.scores.overall_score,
        "scores": report.scores.model_dump(mode="json"),
        "issue_count": len(report.issues),
        "blocking_issue_count": sum(
            1 for item in report.issues if item.severity == "blocking"
        ),
        "high_issue_count": sum(1 for item in report.issues if item.severity == "high"),
        "issue_types": sorted({item.issue_type for item in report.issues}),
        "safe_suggestion_count": sum(
            1 for item in report.edit_suggestions if item.safe_to_auto_apply
        ),
        "auto_edit_pass_ran": report.auto_edit_pass_ran,
        "auto_edits_applied": report.auto_edits_applied,
        "critic_fallback_used": report.critic_fallback_used,
        "critic_failed_reason": report.critic_failed_reason,
        "summary": report.summary,
    }


def _check_summary(
    *,
    resume: StructuredResume,
    rubric: JDResumeScoringRubric | None,
    jd_analysis: JDAnalysis,
    evidence_cards: list[EvidenceCard],
    issues: list[ResumeCriticIssue],
    suggestions: list[ResumeEditSuggestion],
) -> None:
    summary = resume.summary or ""
    summary_norm = normalize_term(summary)
    role_terms = _tokens(
        (rubric.target_role if rubric else "") or jd_analysis.role_category
    )
    high_value = (rubric.high_value_keywords if rubric else jd_analysis.keywords)[:8]
    missing_angle = [
        term
        for term in [*role_terms[:4], *high_value[:4]]
        if term and normalize_term(term) not in summary_norm
    ]
    if not summary.strip() or (missing_angle and len(summary.split()) < 12):
        issues.append(
            ResumeCriticIssue(
                issue_type="weak_summary",
                severity="medium",
                section="summary",
                problem="Summary does not clearly carry the JD role family or a high-value supported angle.",
                suggested_fix="Use a concise, source-backed summary aligned to the JD/rubric.",
                safe_to_auto_apply=False,
            )
        )
    if len(summary.split()) > 55:
        issues.append(
            ResumeCriticIssue(
                issue_type="weak_human_readability",
                severity="medium",
                section="summary",
                problem="Summary is long enough to reduce first-screen readability.",
                suggested_fix="Shorten the summary to one or two concise sentences.",
                safe_to_auto_apply=True,
            )
        )
        suggestions.append(
            ResumeEditSuggestion(
                action="shorten_summary",
                section="summary",
                current_text=summary,
                reason="Summary exceeds 55 words.",
                safe_to_auto_apply=False,
            )
        )
    if _awkward_text(summary):
        issues.append(
            ResumeCriticIssue(
                issue_type="weak_human_readability",
                severity="medium",
                section="summary",
                problem="Summary contains awkward, incomplete, or unnatural wording.",
                suggested_fix="Rewrite the summary as a concise grammatical sentence while preserving source-backed facts.",
                safe_to_auto_apply=False,
            )
        )
        suggestions.append(
            ResumeEditSuggestion(
                action="manual_review",
                section="summary",
                current_text=summary,
                reason="Summary needs a human-readable grammar pass.",
                safe_to_auto_apply=False,
            )
        )
    unsupported_terms = [
        term
        for term in high_value
        if normalize_term(term) in summary_norm
        and not _supporting_evidence(term, evidence_cards)
    ]
    if unsupported_terms:
        issues.append(
            ResumeCriticIssue(
                issue_type="unsupported_claim_risk",
                severity="high",
                section="summary",
                problem=f"Summary appears to use unsupported JD terms: {', '.join(unsupported_terms[:4])}.",
                suggested_fix="Remove unsupported terms or add truthful Master Profile evidence first.",
                safe_to_auto_apply=False,
            )
        )


def _check_bullets(
    *,
    resume: StructuredResume,
    evidence_cards: list[EvidenceCard],
    issues: list[ResumeCriticIssue],
    suggestions: list[ResumeEditSuggestion],
) -> None:
    cards_by_id = {card.id: card for card in evidence_cards}
    seen_by_section: dict[str, list[tuple[str, ResumeBulletItem]]] = {}
    for section, bullet in _iter_bullets(resume):
        text = bullet.text.strip()
        section_seen = seen_by_section.setdefault(section, [])
        for other_text, other_bullet in section_seen:
            if _duplicate_confidence(text, other_text) >= 0.82:
                source_backed_duplicate = bool(bullet.source_ids) and bool(
                    other_bullet.source_ids
                )
                issues.append(
                    ResumeCriticIssue(
                        issue_type="duplicate_bullet",
                        severity="medium",
                        section=section,
                        source_id=bullet.source_ids[0] if bullet.source_ids else None,
                        problem=f"Bullet is repetitive in the same section: {text}",
                        suggested_fix="Remove the weaker duplicate bullet or rewrite with distinct source-backed evidence.",
                        evidence_ids=list(bullet.source_ids),
                        safe_to_auto_apply=source_backed_duplicate,
                    )
                )
                suggestions.append(
                    ResumeEditSuggestion(
                        action="remove_duplicate_bullet",
                        section=section,
                        current_text=text,
                        reason="Near-duplicate bullet in the same section.",
                        evidence_ids=list(bullet.source_ids),
                        safe_to_auto_apply=False,
                    )
                )
                break
        section_seen.append((text, bullet))

        if (
            WEAK_BULLET_PATTERN.search(text)
            or len(_tokens(text)) < 8
            or _awkward_text(text)
        ):
            issues.append(
                ResumeCriticIssue(
                    issue_type="vague_bullet",
                    severity="medium",
                    section=section,
                    source_id=bullet.source_ids[0] if bullet.source_ids else None,
                    problem=f"Bullet is vague or too thin: {text}",
                    suggested_fix="Rewrite with action, technical scope, and source-backed outcome.",
                    evidence_ids=list(bullet.source_ids),
                    safe_to_auto_apply=False,
                )
            )

        scoped_cards = [
            cards_by_id[source_id]
            for source_id in bullet.source_ids
            if source_id in cards_by_id
        ]
        if not scoped_cards:
            scoped_cards = _cards_for_bullet_text(text, evidence_cards)
        metric_report = validate_metric_usage(text, scoped_cards)
        if metric_report.unsupported_metrics or metric_report.metric_label_drifts:
            problems = [
                *[
                    f"unsupported metric {item.number_text}"
                    for item in metric_report.unsupported_metrics
                ],
                *metric_report.metric_label_drifts,
            ]
            issues.append(
                ResumeCriticIssue(
                    issue_type="metric_wording_risk",
                    severity="high",
                    section=section,
                    source_id=bullet.source_ids[0] if bullet.source_ids else None,
                    problem="; ".join(problems[:3]),
                    suggested_fix="Normalize metric wording to the exact supported metric label/direction, or remove it.",
                    evidence_ids=list(bullet.source_ids),
                    safe_to_auto_apply=bool(metric_report.suggested_rewrites)
                    and not metric_report.unsupported_metrics,
                )
            )
            if metric_report.suggested_rewrites:
                suggestions.append(
                    ResumeEditSuggestion(
                        action="normalize_metric_wording",
                        section=section,
                        current_text=text,
                        suggested_text=metric_report.suggested_rewrites[0],
                        reason="Metric number appears attached to a different label or direction.",
                        evidence_ids=list(bullet.source_ids),
                        safe_to_auto_apply=False,
                    )
                )
        if _unsupported_claim_risk(text, scoped_cards):
            issues.append(
                ResumeCriticIssue(
                    issue_type="unsupported_claim_risk",
                    severity="high",
                    section=section,
                    source_id=bullet.source_ids[0] if bullet.source_ids else None,
                    problem=f"Bullet contains a suspicious claim that is not clearly source-backed: {text}",
                    suggested_fix="Remove or soften unsupported phrasing unless the Master Profile explicitly supports it.",
                    evidence_ids=list(bullet.source_ids),
                    safe_to_auto_apply=False,
                )
            )


def _check_plan_selection(
    *,
    resume: StructuredResume,
    jd_terms: list[str],
    resume_plan: JDResumePlan | None,
    issues: list[ResumeCriticIssue],
    suggestions: list[ResumeEditSuggestion],
) -> None:
    if resume_plan is not None:
        _check_priority_mismatch(
            visible={normalize_term(project.name) for project in resume.projects},
            plan_items=resume_plan.project_plan,
            section="projects",
            issue_type="weak_project_selection",
            replacement_action="replace_project",
            issues=issues,
            suggestions=suggestions,
        )
        _check_priority_mismatch(
            visible={normalize_term(cert.name) for cert in resume.certifications},
            plan_items=resume_plan.certification_plan,
            section="certifications",
            issue_type="weak_project_selection",
            replacement_action="replace_certification",
            issues=issues,
            suggestions=suggestions,
        )
        _check_low_value_extra_projects(
            resume=resume,
            jd_terms=jd_terms,
            resume_plan=resume_plan,
            issues=issues,
            suggestions=suggestions,
        )
        return
    _check_dense_low_coverage_project_tail(
        resume=resume,
        jd_terms=jd_terms,
        issues=issues,
        suggestions=suggestions,
    )


def _check_priority_mismatch(
    *,
    visible: set[str],
    plan_items: list[JDResumePlanItem],
    section: str,
    issue_type: str,
    replacement_action: str,
    issues: list[ResumeCriticIssue],
    suggestions: list[ResumeEditSuggestion],
) -> None:
    included = [item for item in plan_items if item.include]
    omitted_high = [
        item for item in included if normalize_term(item.source_label) not in visible
    ]
    visible_low = [
        item
        for item in plan_items
        if not item.include and normalize_term(item.source_label) in visible
    ]
    if not omitted_high or not visible_low:
        return
    high = sorted(omitted_high, key=lambda item: item.priority_score, reverse=True)[0]
    low = sorted(visible_low, key=lambda item: item.priority_score)[0]
    if high.priority_score <= low.priority_score:
        return
    problem = (
        f"Higher-priority planner item omitted ({high.source_label}) while lower-priority "
        f"item is included ({low.source_label})."
    )
    issues.append(
        ResumeCriticIssue(
            issue_type=issue_type,  # type: ignore[arg-type]
            severity="medium",
            section=section,
            source_id=high.source_id,
            problem=problem,
            suggested_fix="Prefer the higher-ranked planner item if source boundaries and page fit allow.",
            safe_to_auto_apply=False,
        )
    )
    suggestions.append(
        ResumeEditSuggestion(
            action=replacement_action,  # type: ignore[arg-type]
            section=section,
            source_id=high.source_id,
            current_text=low.source_label,
            suggested_text=high.source_label,
            reason=problem,
            safe_to_auto_apply=False,
        )
    )


def _check_low_value_extra_projects(
    *,
    resume: StructuredResume,
    jd_terms: list[str],
    resume_plan: JDResumePlan,
    issues: list[ResumeCriticIssue],
    suggestions: list[ResumeEditSuggestion],
) -> None:
    if len(resume.projects) <= 2:
        return
    planned_included = [item for item in resume_plan.project_plan if item.include]
    if not planned_included:
        return
    included_labels = {normalize_term(item.source_label) for item in planned_included}
    project_bullet_count = sum(len(project.bullets) for project in resume.projects)
    density_pressure = len(resume.projects) >= 3 and project_bullet_count > 5
    if not density_pressure:
        return
    prior_text = ""
    for project in resume.projects:
        project_text = _project_text(project)
        project_label = normalize_term(project.name)
        if any(_label_match(project_label, label) for label in included_labels):
            prior_text = f"{prior_text} {project_text}".strip()
            continue
        unique_terms = _unique_jd_terms(project_text, prior_text, jd_terms)
        if len(unique_terms) <= 1 and not _has_metric(project_text):
            problem = (
                f"Project '{project.name}' adds limited unique JD coverage while the "
                "project section is dense."
            )
            issues.append(
                ResumeCriticIssue(
                    issue_type="weak_project_selection",
                    severity="medium",
                    section="projects",
                    problem=problem,
                    suggested_fix="Review whether this lower-priority project should be pruned before adding more content.",
                    safe_to_auto_apply=False,
                )
            )
            suggestions.append(
                ResumeEditSuggestion(
                    action="manual_review",
                    section="projects",
                    current_text=project.name,
                    reason=problem,
                    safe_to_auto_apply=False,
                )
            )
            return
        prior_text = f"{prior_text} {project_text}".strip()


def _check_dense_low_coverage_project_tail(
    *,
    resume: StructuredResume,
    jd_terms: list[str],
    issues: list[ResumeCriticIssue],
    suggestions: list[ResumeEditSuggestion],
) -> None:
    if len(resume.projects) < 3:
        return
    project_bullet_count = sum(len(project.bullets) for project in resume.projects)
    if project_bullet_count <= 5:
        return
    prior_text = " ".join(_project_text(project) for project in resume.projects[:-1])
    tail = resume.projects[-1]
    tail_text = _project_text(tail)
    unique_terms = _unique_jd_terms(tail_text, prior_text, jd_terms)
    if len(unique_terms) > 1 or _has_metric(tail_text):
        return
    problem = (
        f"Project '{tail.name}' adds limited unique JD coverage after stronger "
        "project evidence, while the project section is dense."
    )
    issues.append(
        ResumeCriticIssue(
            issue_type="weak_project_selection",
            severity="medium",
            section="projects",
            problem=problem,
            suggested_fix="Review whether the final project should be pruned or replaced with higher-signal evidence.",
            safe_to_auto_apply=False,
        )
    )
    suggestions.append(
        ResumeEditSuggestion(
            action="manual_review",
            section="projects",
            current_text=tail.name,
            reason=problem,
            safe_to_auto_apply=False,
        )
    )


def _check_generation_and_layout_diagnostics(
    *,
    issues: list[ResumeCriticIssue],
    suggestions: list[ResumeEditSuggestion],
    ai_generation_diagnostics: dict[str, Any] | None,
    layout_diagnostics: dict[str, Any] | None,
    evidence_retrieval: EvidenceRetrievalResult | None,
    settings: JDResumeGenerationSettings | None,
) -> None:
    diagnostics = layout_diagnostics or {}
    removed = diagnostics.get("section_boundary_removed_bullets") or []
    rejected = diagnostics.get("section_boundary_rejected_bullets") or []
    if ai_generation_diagnostics:
        rejected = [
            *rejected,
            *ai_generation_diagnostics.get("rejected_bullet_keys", []),
        ]
    for item in removed[:8]:
        text = item.get("bullet_text") if isinstance(item, dict) else str(item)
        issues.append(
            ResumeCriticIssue(
                issue_type="source_boundary_risk",
                severity="high",
                section=str(item.get("section_type") or "")
                if isinstance(item, dict)
                else "",
                problem=f"Source-boundary validation removed content: {text}",
                suggested_fix="Keep the removal unless the source evidence is corrected in the Master Profile.",
                safe_to_auto_apply=False,
            )
        )
    if rejected:
        issues.append(
            ResumeCriticIssue(
                issue_type="source_boundary_risk",
                severity="high",
                section="generation",
                problem=f"AI-primary bullets were rejected by validation: {len(rejected)}.",
                suggested_fix="Use deterministic fallback bullets or revise source evidence.",
                safe_to_auto_apply=False,
            )
        )
    bottom_status = diagnostics.get("bottom_whitespace_status")
    underfill_available = bool(
        evidence_retrieval and evidence_retrieval.ranked_cards
    ) or bool(diagnostics.get("rejected_underfill_items"))
    if bottom_status in {"underfilled", "severely_underfilled"} and underfill_available:
        issues.append(
            ResumeCriticIssue(
                issue_type="underused_page_space",
                severity="medium",
                section="layout",
                problem="Resume appears underfilled while source-backed evidence is available.",
                suggested_fix="Consider adding the highest-priority source-backed evidence that passes section boundaries.",
                safe_to_auto_apply=False,
            )
        )
    if diagnostics.get("density_status") == "overcrowded" or (
        settings
        and settings.page_limit_mode == "strict"
        and diagnostics.get("page_count", 1) > settings.target_page_count
    ):
        issues.append(
            ResumeCriticIssue(
                issue_type="layout_risk",
                severity="blocking",
                section="layout",
                problem="Resume layout risks exceeding the target page count.",
                suggested_fix="Prune lower-priority bullets/certifications before export.",
                safe_to_auto_apply=False,
            )
        )


def _check_section_density(
    resume: StructuredResume, issues: list[ResumeCriticIssue]
) -> None:
    for label, count in {
        "experience": sum(len(item.bullets) for item in resume.experience),
        "projects": sum(len(item.bullets) for item in resume.projects),
        "certifications": len(resume.certifications),
    }.items():
        limit = 7 if label == "experience" else 5 if label == "projects" else 4
        if count > limit:
            issues.append(
                ResumeCriticIssue(
                    issue_type="overstuffed_section",
                    severity="medium",
                    section=label,
                    problem=f"{label.title()} section has {count} items/bullets, which may hurt one-page fit.",
                    suggested_fix="Prune lower-priority, repetitive, or weakly JD-aligned content.",
                    safe_to_auto_apply=False,
                )
            )


def _score_breakdown(
    *,
    issues: list[ResumeCriticIssue],
    required_count: int,
    missing_required_count: int,
    preferred_count: int,
    preferred_covered_count: int,
) -> ResumeScoreBreakdown:
    def issue_score(types: set[str], base: float = 100.0) -> float:
        penalty = 0.0
        weights = {"low": 3.0, "medium": 8.0, "high": 16.0, "blocking": 28.0}
        for issue in issues:
            if issue.issue_type in types:
                penalty += weights[issue.severity]
        return _clamp(base - penalty)

    required_score = (
        100.0
        if not required_count
        else 100.0 * (1 - missing_required_count / required_count)
    )
    preferred_score = (
        100.0
        if not preferred_count
        else 100.0 * (preferred_covered_count / preferred_count)
    )
    keyword_score = _clamp(required_score * 0.75 + preferred_score * 0.25)
    scores = ResumeScoreBreakdown(
        ats_match_score=issue_score(
            {"missing_required_keyword", "weak_preferred_keyword_coverage"},
            keyword_score,
        ),
        ai_parser_fit_score=issue_score(
            {"duplicate_bullet", "vague_bullet", "layout_risk"}
        ),
        human_hr_readability_score=issue_score(
            {"weak_summary", "weak_human_readability", "overstuffed_section"}
        ),
        technical_hiring_manager_score=issue_score(
            {"weak_technical_relevance", "weak_project_selection", "vague_bullet"}
        ),
        jd_keyword_coverage_score=keyword_score,
        project_selection_score=issue_score({"weak_project_selection"}),
        evidence_alignment_score=issue_score(
            {"unsupported_claim_risk", "source_boundary_risk"}
        ),
        metric_correctness_score=issue_score({"metric_wording_risk"}),
        bullet_quality_score=issue_score({"vague_bullet", "duplicate_bullet"}),
        duplicate_repetition_score=issue_score({"duplicate_bullet"}),
        layout_page_fit_score=issue_score(
            {"layout_risk", "underused_page_space", "overstuffed_section"}
        ),
        source_boundary_score=issue_score(
            {"source_boundary_risk", "unsupported_claim_risk"}
        ),
    )
    overall = (
        scores.ats_match_score * 0.18
        + scores.ai_parser_fit_score * 0.08
        + scores.human_hr_readability_score * 0.09
        + scores.technical_hiring_manager_score * 0.12
        + scores.jd_keyword_coverage_score * 0.13
        + scores.project_selection_score * 0.08
        + scores.evidence_alignment_score * 0.12
        + scores.metric_correctness_score * 0.07
        + scores.bullet_quality_score * 0.06
        + scores.duplicate_repetition_score * 0.03
        + scores.layout_page_fit_score * 0.02
        + scores.source_boundary_score * 0.02
    )
    return scores.model_copy(update={"overall_score": round(_clamp(overall), 1)})


def _build_ai_prompt(
    *,
    resume: StructuredResume,
    jd_analysis: JDAnalysis,
    rubric: JDResumeScoringRubric | None,
    resume_plan: JDResumePlan | None,
    evidence_retrieval: EvidenceRetrievalResult | None,
    deterministic: ResumeCriticReport,
    evidence_cards: list[EvidenceCard],
    layout_diagnostics: dict[str, Any] | None,
) -> str:
    template = Path(__file__).resolve().parents[1] / "prompts" / "resume_critic.md"
    prompt = template.read_text(encoding="utf-8")
    payload = {
        "visible_resume_markdown": render_resume_markdown(resume),
        "jd_analysis": jd_analysis.model_dump(mode="json"),
        "jd_scoring_rubric": rubric.model_dump(mode="json") if rubric else None,
        "resume_plan": resume_plan.model_dump(mode="json") if resume_plan else None,
        "evidence_trace": [
            {
                "id": card.id,
                "source_type": card.source_type,
                "source_id": card.source_id,
                "source_label": card.source_label,
                "source_path": card.source_path,
                "fact_text": card.fact_text,
                "metrics": [
                    {
                        "number_text": metric.number_text,
                        "unit": metric.unit,
                        "metric_label": metric.metric_label,
                        "direction": metric.direction,
                        "before_value": metric.before_value,
                        "after_value": metric.after_value,
                        "source_card_id": metric.source_card_id,
                        "source_context": metric.source_context,
                    }
                    for metric in card.metrics
                ],
                "metric_labels": card.metric_labels,
            }
            for card in evidence_cards[:80]
        ],
        "evidence_retrieval": evidence_retrieval.model_dump(mode="json")
        if evidence_retrieval
        else None,
        "layout_diagnostics_summary": _compact_layout(layout_diagnostics or {}),
        "deterministic_report": deterministic.model_dump(mode="json"),
    }
    return prompt.replace("{{ critic_input_json }}", json.dumps(payload, indent=2))


def _parse_ai_report(response: dict[str, Any]) -> ResumeCriticReport:
    payload = _extract_provider_json_payload(response)
    return ResumeCriticReport.model_validate(payload)


def _merge_reports(
    deterministic: ResumeCriticReport, ai_report: ResumeCriticReport
) -> ResumeCriticReport:
    issues = _dedupe_issues([*deterministic.issues, *ai_report.issues])
    suggestions = _dedupe_suggestions(
        [*deterministic.edit_suggestions, *ai_report.edit_suggestions]
    )
    ai_scores = ai_report.scores
    scores = deterministic.scores.model_copy(
        update={
            "overall_score": round(
                min(deterministic.scores.overall_score, ai_scores.overall_score), 1
            ),
            "human_hr_readability_score": min(
                deterministic.scores.human_hr_readability_score,
                ai_scores.human_hr_readability_score,
            ),
            "technical_hiring_manager_score": min(
                deterministic.scores.technical_hiring_manager_score,
                ai_scores.technical_hiring_manager_score,
            ),
            "evidence_alignment_score": min(
                deterministic.scores.evidence_alignment_score,
                ai_scores.evidence_alignment_score,
            ),
        }
    )
    return deterministic.model_copy(
        update={
            "mode": "deterministic_ai_assisted",
            "scores": scores,
            "issues": issues,
            "edit_suggestions": suggestions,
            "summary": _summary(scores, issues),
        }
    )


def _preflight_fallback_reason(provider: BaseAIProvider | None) -> str | None:
    if provider is None:
        return "AI critic provider unavailable; deterministic critic used."
    if getattr(provider, "name", "") == "mock":
        return "Mock provider cannot run AI resume critic."
    if getattr(provider, "name", "") in {"gemini", "deepseek"} and not getattr(
        provider, "api_key", ""
    ):
        return f"Missing API key/config for {provider.name}."
    return None


def _provider_json_kwargs(provider: BaseAIProvider) -> dict[str, Any]:
    if provider.name == "gemini":
        return {"response_mime_type": "application/json"}
    return {}


def _extract_provider_json_payload(response: dict[str, Any]) -> dict[str, Any]:
    if "choices" in response:
        content = response["choices"][0]["message"]["content"]
    elif "candidates" in response:
        content = response["candidates"][0]["content"]["parts"][0]["text"]
    else:
        content = response.get("content", response)
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        raise ValueError("AI critic response did not contain JSON text.")
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("AI critic response JSON must be an object.")
    return parsed


def _visible_text(resume: StructuredResume) -> str:
    return render_resume_markdown(resume)


def _iter_bullets(resume: StructuredResume) -> list[tuple[str, ResumeBulletItem]]:
    items: list[tuple[str, ResumeBulletItem]] = []
    for exp in resume.experience:
        items.extend(("experience", bullet) for bullet in exp.bullets)
    for project in resume.projects:
        items.extend(("projects", bullet) for bullet in project.bullets)
    return items


def _supporting_evidence(
    keyword: str, evidence_cards: list[EvidenceCard]
) -> list[EvidenceCard]:
    normalized = normalize_term(keyword)
    return [
        card
        for card in evidence_cards
        if normalized
        and (
            normalized in normalize_term(card.fact_text)
            or normalized
            in {
                normalize_term(item)
                for item in [*card.allowed_terms, *card.skills, *card.tools]
            }
        )
    ]


def _cards_for_bullet_text(
    text: str, evidence_cards: list[EvidenceCard]
) -> list[EvidenceCard]:
    numbers = {
        re.sub(r"[\s,]", "", item.group(0).casefold())
        for item in METRIC_NUMBER_PATTERN.finditer(text)
    }
    if numbers:
        matched = [
            card
            for card in evidence_cards
            if any(
                re.sub(r"[\s,]", "", metric.number_text.casefold()) in numbers
                for metric in card.metrics
            )
        ]
        if matched:
            return matched
    text_tokens = set(_tokens(text))
    scored = [
        (len(text_tokens & set(_tokens(card.fact_text))), card)
        for card in evidence_cards
        if card.fact_text
    ]
    return [
        card
        for score, card in sorted(scored, key=lambda item: item[0], reverse=True)[:4]
        if score > 1
    ]


def _unsupported_claim_risk(text: str, scoped_cards: list[EvidenceCard]) -> bool:
    match = SUPPORTED_CLAIM_RISK_PATTERN.search(text)
    if not match:
        return False
    evidence_text = normalize_term(" ".join(card.fact_text for card in scoped_cards))
    return normalize_term(match.group(0)) not in evidence_text


def _awkward_text(text: str) -> bool:
    stripped = re.sub(r"\s+", " ", text or "").strip()
    if not stripped:
        return False
    if AWKWARD_SUMMARY_PATTERN.search(stripped):
        return True
    if INCOMPLETE_CLAUSE_PATTERN.search(stripped):
        return True
    if re.search(r"\b(?:to|for|with)\s+(?:and|or|,|[.;])", stripped, re.I):
        return True
    return False


def _duplicate_confidence(left: str, right: str) -> float:
    left_tokens = set(_tokens(left))
    right_tokens = set(_tokens(right))
    if not left_tokens or not right_tokens:
        return 0.0
    jaccard = _jaccard(left, right)
    left_numbers = _number_keys(left)
    right_numbers = _number_keys(right)
    shared_numbers = left_numbers & right_numbers
    left_outcomes = _outcome_terms(left_tokens)
    right_outcomes = _outcome_terms(right_tokens)
    shared_outcomes = left_outcomes & right_outcomes
    left_methods = _method_terms(left)
    right_methods = _method_terms(right)
    method_overlap = _set_overlap(left_methods, right_methods)
    phrase_overlap = _phrase_overlap(left, right)
    same_action = _action_verb(left) == _action_verb(right) and bool(_action_verb(left))

    score = jaccard
    if shared_numbers:
        score += 0.28
    if shared_outcomes:
        score += 0.18
    if len(shared_outcomes) >= 2:
        score += 0.08
    if method_overlap >= 0.6:
        score += 0.16
    if phrase_overlap >= 0.28:
        score += 0.24
    if same_action and shared_outcomes and method_overlap >= 0.35:
        score += 0.18
    if same_action:
        score += 0.08
    if not shared_numbers and not shared_outcomes and jaccard < 0.9:
        score -= 0.2
    return max(0.0, min(1.0, score))


def _project_text(project: Any) -> str:
    return " ".join(
        [
            str(getattr(project, "name", "") or ""),
            " ".join(str(item) for item in getattr(project, "technologies", []) or []),
            " ".join(
                str(getattr(bullet, "text", "") or "")
                for bullet in getattr(project, "bullets", []) or []
            ),
        ]
    )


def _label_match(project_label: str, planned_label: str) -> bool:
    if not project_label or not planned_label:
        return False
    return project_label in planned_label or planned_label in project_label


def _unique_jd_terms(text: str, prior_text: str, jd_terms: list[str]) -> set[str]:
    normalized_text = normalize_term(text)
    normalized_prior = normalize_term(prior_text)
    unique: set[str] = set()
    for term in jd_terms:
        normalized = normalize_term(term)
        if (
            normalized
            and normalized in normalized_text
            and normalized not in normalized_prior
        ):
            unique.add(normalized)
    return unique


def _has_metric(text: str) -> bool:
    return bool(METRIC_NUMBER_PATTERN.search(text))


def _number_keys(text: str) -> set[str]:
    return {
        re.sub(r"[\s,]", "", match.group(0).casefold())
        for match in METRIC_NUMBER_PATTERN.finditer(text)
    }


def _action_verb(text: str) -> str:
    match = ACTION_VERB_PATTERN.search(text.strip())
    return match.group(0).casefold() if match else ""


def _outcome_terms(tokens: set[str]) -> set[str]:
    outcome_roots = {
        "latency",
        "throughput",
        "load",
        "time",
        "score",
        "grounding",
        "precision",
        "feedback",
        "completion",
        "validity",
        "accuracy",
        "setup",
        "rate",
        "performance",
        "response",
        "workflow",
        "orchestration",
        "planner",
        "executor",
        "approval",
        "checkpoint",
        "review",
        "citation",
        "retrieval",
        "ranking",
    }
    return tokens & outcome_roots


def _method_terms(text: str) -> set[str]:
    lowered = text.casefold()
    parts = re.split(r"\b(?:by|through|using|with|via|after)\b", lowered, maxsplit=1)
    method_text = parts[1] if len(parts) > 1 else lowered
    return set(_tokens(method_text))


def _set_overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / max(min(len(left), len(right)), 1)


def _phrase_overlap(left: str, right: str) -> float:
    left_phrases = _token_ngrams(_tokens(left), 2) | _token_ngrams(_tokens(left), 3)
    right_phrases = _token_ngrams(_tokens(right), 2) | _token_ngrams(_tokens(right), 3)
    if not left_phrases or not right_phrases:
        return 0.0
    return len(left_phrases & right_phrases) / max(
        min(len(left_phrases), len(right_phrases)), 1
    )


def _token_ngrams(tokens: list[str], size: int) -> set[tuple[str, ...]]:
    return {
        tuple(tokens[index : index + size])
        for index in range(0, max(len(tokens) - size + 1, 0))
    }


def _jaccard(left: str, right: str) -> float:
    left_tokens = set(_tokens(left))
    right_tokens = set(_tokens(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _tokens(text: str) -> list[str]:
    stop = {
        "and",
        "the",
        "with",
        "for",
        "from",
        "into",
        "that",
        "this",
        "using",
        "to",
        "of",
        "in",
        "on",
        "a",
        "an",
        "by",
        "as",
        "or",
        "across",
    }
    return [
        token.casefold()
        for token in TOKEN_PATTERN.findall(text)
        if token.casefold() not in stop
    ]


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = normalize_term(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _dedupe_issues(issues: list[ResumeCriticIssue]) -> list[ResumeCriticIssue]:
    seen: set[tuple[str, str, str]] = set()
    result: list[ResumeCriticIssue] = []
    for issue in issues:
        key = (issue.issue_type, issue.section, issue.problem)
        if key not in seen:
            seen.add(key)
            result.append(issue)
    return result[:40]


def _dedupe_suggestions(
    suggestions: list[ResumeEditSuggestion],
) -> list[ResumeEditSuggestion]:
    seen: set[tuple[str, str, str, str]] = set()
    result: list[ResumeEditSuggestion] = []
    for item in suggestions:
        key = (item.action, item.section, item.current_text, item.suggested_text)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result[:30]


def _compact_layout(diagnostics: dict[str, Any]) -> dict[str, Any]:
    keys = {
        "page_count",
        "density_status",
        "bottom_whitespace_status",
        "bottom_whitespace_inches",
        "section_boundary_removed_bullets",
        "section_boundary_rejected_bullets",
        "final_text_quality_rejections",
        "final_text_quality_repairs",
        "planner_priority_omissions",
        "content_pruned",
        "added_underfill_items",
        "rejected_underfill_items",
    }
    return {key: diagnostics.get(key) for key in keys if key in diagnostics}


def _summary(scores: ResumeScoreBreakdown, issues: list[ResumeCriticIssue]) -> str:
    counts = Counter(issue.severity for issue in issues)
    return (
        f"Critic score {scores.overall_score:.1f}/100 with "
        f"{counts.get('blocking', 0)} blocking, {counts.get('high', 0)} high, "
        f"and {counts.get('medium', 0)} medium issues."
    )


def _clamp(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 1)
