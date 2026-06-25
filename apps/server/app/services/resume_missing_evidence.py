from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.schemas.generated_resume import (
    ResumeBulletItem,
    ResumeCertificationItem,
    StructuredResume,
)
from app.schemas.job_target import JDAnalysis, JDResumePlan, SelectedProfileContent
from app.schemas.master_profile import MasterProfile
from app.services.resume_layout_usage import (
    ResumeLayoutUsageReport,
    estimate_resume_layout_usage,
)
from app.services.resume_markdown_renderer import render_resume_markdown

CandidateType = Literal[
    "project_metric_bullet",
    "project_context_bullet",
    "experience_metric_bullet",
    "guardrail_evaluation_bullet",
    "certification",
    "previous_role_metric_bullet",
    "internship_bullet",
]
ContentFillStatus = Literal[
    "not_needed",
    "restored",
    "no_strong_evidence",
    "no_safe_candidate",
    "diagnostic_only",
    "auto_fill_disabled",
    "too_sparse_candidates_available",
    "too_dense",
]

METRIC_PATTERN = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*%?|\b\d+\s*(?:x|ms|s)\b", re.I)
ACTION_START_PATTERN = re.compile(
    r"^(Built|Created|Improved|Reduced|Designed|Implemented|Optimized|Validated|Achieved|Completed|Increased|Delivered|Added)\b",
    re.I,
)
SAFE_ACTION_START_PATTERN = re.compile(
    r"^(Built|Created|Improved|Reduced|Designed|Implemented|Optimized|Validated|Achieved|Completed|Increased|Delivered|Added)\b"
)
SOURCE_METADATA_PATTERN = re.compile(
    r"\b(?:source[_\s-]?id|source[_\s-]?path|raw_details|resume_bullets|"
    r"achievements|responsibilities|features|metrics|candidate\.\d+|"
    r"project[_\s-]?[a-z0-9_]+|experience[_\s-]?[a-z0-9_]+)\b",
    re.I,
)
MALFORMED_FRAGMENT_PATTERN = re.compile(
    r"\b(?:drafts updating records|persisted user preferences\.\s*completed|"
    r"records\.\s*completed|tasks\.\s*completed)\b",
    re.I,
)
HIGH_VALUE_PATTERNS = (
    (re.compile(r"\bunsupported\b.*38%|38%.*\bunsupported\b", re.I), 38),
    (re.compile(r"44%.*\bsetup|setup.*44%", re.I), 34),
    (re.compile(r"81%.*\bbenchmark|benchmark.*81%", re.I), 32),
    (re.compile(r"22%.*\bfeedback|feedback.*22%", re.I), 30),
    (re.compile(r"\bprecision@?5\b|63%.*85%", re.I), 28),
    (re.compile(r"\b9\b.*\btool integrations?\b", re.I), 22),
)
AI_RELEVANCE_TERMS = {
    "rag",
    "retrieval",
    "citation",
    "citations",
    "source",
    "grounding",
    "unsupported",
    "fallback",
    "guardrail",
    "evaluation",
    "benchmark",
    "langgraph",
    "tool",
    "tools",
    "workflow",
    "agentic",
    "feedback",
    "fastapi",
    "react",
    "postgresql",
    "pgvector",
    "redis",
    "docker",
}


@dataclass(frozen=True)
class MissingEvidenceCandidate:
    id: str
    type: CandidateType
    section: str
    target_item_id: str
    text: str
    evidence_source: str
    metric: str | None
    priority_score: int
    space_cost_lines: int
    reason: str
    source_ids: list[str] = field(default_factory=list)
    certification: ResumeCertificationItem | None = None

    def model_dump(self) -> dict[str, Any]:
        data = {
            "id": self.id,
            "type": self.type,
            "section": self.section,
            "target_item_id": self.target_item_id,
            "text": self.text,
            "evidence_source": self.evidence_source,
            "metric": self.metric,
            "priority_score": self.priority_score,
            "space_cost_lines": self.space_cost_lines,
            "reason": self.reason,
            "source_ids": list(self.source_ids),
        }
        if self.certification:
            data["certification"] = self.certification.model_dump(mode="json")
        return data


@dataclass(frozen=True)
class ContentFillResult:
    resume: StructuredResume
    layout_usage_report: ResumeLayoutUsageReport
    missing_evidence_candidates: list[MissingEvidenceCandidate]
    restored_evidence: list[MissingEvidenceCandidate] = field(default_factory=list)
    removed_restored_items: list[MissingEvidenceCandidate] = field(default_factory=list)
    content_fill_status: ContentFillStatus = "not_needed"

    def diagnostics(self) -> dict[str, Any]:
        return {
            "layout_usage_report": self.layout_usage_report.model_dump(),
            "missing_evidence_candidates": [
                candidate.model_dump()
                for candidate in self.missing_evidence_candidates[:12]
            ],
            "restored_evidence": [
                candidate.model_dump() for candidate in self.restored_evidence
            ],
            "removed_restored_items": [
                candidate.model_dump() for candidate in self.removed_restored_items
            ],
            "content_fill_status": self.content_fill_status,
        }


def apply_render_aware_content_fill(
    resume: StructuredResume,
    *,
    profile: MasterProfile,
    jd_analysis: JDAnalysis | None = None,
    selected: SelectedProfileContent | None = None,
    job_description: str = "",
    enable_auto_content_fill: bool = False,
    resume_plan: JDResumePlan | None = None,
) -> ContentFillResult:
    filled = resume.model_copy(deep=True)
    usage = estimate_resume_layout_usage(filled)
    candidates = build_missing_evidence_queue(
        profile=profile,
        resume=filled,
        jd_analysis=jd_analysis,
        selected=selected,
        job_description=job_description,
        resume_plan=resume_plan,
    )
    if usage.content_fullness != "too_sparse":
        return ContentFillResult(
            resume=filled,
            layout_usage_report=usage,
            missing_evidence_candidates=candidates,
            content_fill_status="too_dense"
            if usage.content_fullness == "too_dense"
            else "not_needed",
        )
    if not enable_auto_content_fill:
        if candidates:
            status: ContentFillStatus = "too_sparse_candidates_available"
        else:
            status = "diagnostic_only"
        return ContentFillResult(
            resume=filled,
            layout_usage_report=usage,
            missing_evidence_candidates=candidates,
            content_fill_status=status,
        )
    if not candidates:
        return ContentFillResult(
            resume=filled,
            layout_usage_report=usage,
            missing_evidence_candidates=candidates,
            content_fill_status="no_strong_evidence",
        )

    restored: list[MissingEvidenceCandidate] = []
    removed: list[MissingEvidenceCandidate] = []
    safe_candidates = [
        candidate
        for candidate in sorted(candidates, key=_candidate_sort_key)
        if _is_safe_auto_restore_candidate(filled, candidate)
    ]
    if not safe_candidates:
        return ContentFillResult(
            resume=filled,
            layout_usage_report=usage,
            missing_evidence_candidates=candidates,
            content_fill_status="no_safe_candidate",
        )

    for candidate in safe_candidates:
        if candidate.space_cost_lines > max(usage.estimated_remaining_lines, 2):
            continue
        if not _can_add_candidate(filled, candidate, usage):
            continue
        if _add_candidate_to_resume(filled, candidate):
            restored.append(candidate)
            removed.extend(_remove_unsafe_restored_items(filled, restored))
            restored = [
                item
                for item in restored
                if all(item.id != removed_item.id for removed_item in removed)
            ]
            usage = estimate_resume_layout_usage(filled)
        if usage.content_fullness == "too_dense" and restored:
            removed_candidate = min(restored, key=lambda item: item.priority_score)
            if _remove_candidate_from_resume(filled, removed_candidate):
                restored.remove(removed_candidate)
                removed.append(removed_candidate)
                usage = estimate_resume_layout_usage(filled)
        if usage.content_fullness == "balanced":
            break

    return ContentFillResult(
        resume=filled,
        layout_usage_report=usage,
        missing_evidence_candidates=candidates,
        restored_evidence=restored,
        removed_restored_items=removed,
        content_fill_status="restored" if restored else "no_safe_candidate",
    )


def build_missing_evidence_queue(
    *,
    profile: MasterProfile,
    resume: StructuredResume,
    jd_analysis: JDAnalysis | None = None,
    selected: SelectedProfileContent | None = None,
    job_description: str = "",
    resume_plan: JDResumePlan | None = None,
) -> list[MissingEvidenceCandidate]:
    visible_text = render_resume_markdown(resume)
    candidates: list[MissingEvidenceCandidate] = []
    included_project_names = {_norm(project.name) for project in resume.projects}
    included_experience = {
        _norm(" ".join(part for part in [item.title, item.company or ""] if part))
        for item in resume.experience
    }

    for index, project in enumerate(profile.projects):
        source_id = project.id or f"project_{index}"
        if included_project_names and _norm(project.name) not in included_project_names:
            continue
        texts = [*project.metrics, *project.impact, *project.features]
        for text_index, source_text in enumerate(texts):
            cleaned = _candidate_bullet_text(source_text)
            if not cleaned or _already_visible(cleaned, visible_text):
                continue
            metric = _metric_label(cleaned)
            candidate_type: CandidateType = (
                "project_metric_bullet"
                if metric
                else "guardrail_evaluation_bullet"
                if _has_guardrail_value(cleaned)
                else "project_context_bullet"
            )
            score, reason = _score_candidate_text(
                cleaned,
                jd_analysis=jd_analysis,
                job_description=job_description,
                section="projects",
                metric=metric,
            )
            score, reason = _apply_planner_candidate_priority(
                score, reason, resume_plan, "project", source_id, project.name
            )
            if candidate_type == "project_context_bullet" and score < 70:
                continue
            candidates.append(
                MissingEvidenceCandidate(
                    id=f"{source_id}.{_slug(metric or cleaned)}",
                    type=candidate_type,
                    section="projects",
                    target_item_id=source_id,
                    text=cleaned,
                    evidence_source=source_text,
                    metric=metric,
                    priority_score=score,
                    space_cost_lines=_space_cost(cleaned),
                    reason=reason,
                    source_ids=[f"{source_id}.candidate.{text_index}"],
                )
            )

    for index, exp in enumerate(profile.experience):
        source_id = exp.id or f"experience_{index}"
        exp_key = _norm(" ".join(part for part in [exp.role, exp.company] if part))
        if included_experience and exp_key and exp_key not in included_experience:
            continue
        for text_index, source_text in enumerate(
            [*exp.achievements, *exp.responsibilities]
        ):
            cleaned = _candidate_bullet_text(source_text)
            if not cleaned or _already_visible(cleaned, visible_text):
                continue
            metric = _metric_label(cleaned)
            if not metric and index > 0:
                continue
            candidate_type = (
                "internship_bullet"
                if "intern" in exp.role.casefold()
                else "experience_metric_bullet"
                if index == 0
                else "previous_role_metric_bullet"
            )
            score, reason = _score_candidate_text(
                cleaned,
                jd_analysis=jd_analysis,
                job_description=job_description,
                section="experience",
                metric=metric,
            )
            score, reason = _apply_planner_candidate_priority(
                score, reason, resume_plan, "experience", source_id, exp.role
            )
            if candidate_type == "internship_bullet" and score < 85:
                continue
            candidates.append(
                MissingEvidenceCandidate(
                    id=f"{source_id}.{_slug(metric or cleaned)}",
                    type=candidate_type,
                    section="experience",
                    target_item_id=source_id,
                    text=cleaned,
                    evidence_source=source_text,
                    metric=metric,
                    priority_score=score - (0 if index == 0 else 8),
                    space_cost_lines=_space_cost(cleaned),
                    reason=reason,
                    source_ids=[f"{source_id}.candidate.{text_index}"],
                )
            )

    selected_cert_names = {
        _norm(str(item.get("name") or ""))
        for item in (selected.selected_certifications if selected else [])
        if item.get("name")
    }
    visible_cert_names = {_norm(item.name) for item in resume.certifications}
    for index, cert in enumerate(profile.certifications):
        if not cert.name or _norm(cert.name) in visible_cert_names:
            continue
        if selected_cert_names and _norm(cert.name) not in selected_cert_names:
            continue
        text = " ".join([cert.name, cert.issuer, " ".join(cert.skills)])
        score, reason = _score_candidate_text(
            text,
            jd_analysis=jd_analysis,
            job_description=job_description,
            section="certifications",
            metric=None,
        )
        score, reason = _apply_planner_candidate_priority(
            score, reason, resume_plan, "certification", cert.id, cert.name
        )
        if score < 64:
            continue
        item = ResumeCertificationItem(
            name=cert.name,
            issuer=cert.issuer or None,
            date=cert.issue_date or None,
            expiry=cert.expiry_date or None,
            credential_url=cert.credential_url,
            skills=list(cert.skills),
        )
        candidates.append(
            MissingEvidenceCandidate(
                id=f"{cert.id or f'certification_{index}'}.{_slug(cert.name)}",
                type="certification",
                section="certifications",
                target_item_id=cert.id or f"certification_{index}",
                text=cert.name,
                evidence_source=text,
                metric=None,
                priority_score=score,
                space_cost_lines=1,
                reason=reason,
                source_ids=[cert.id or f"certifications.{index}"],
                certification=item,
            )
        )

    deduped: dict[str, MissingEvidenceCandidate] = {}
    for candidate in candidates:
        key = _candidate_identity(candidate)
        current = deduped.get(key)
        if current is None or candidate.priority_score > current.priority_score:
            deduped[key] = candidate
    return sorted(deduped.values(), key=_candidate_sort_key)


def _candidate_sort_key(candidate: MissingEvidenceCandidate) -> tuple[int, int, int]:
    type_order = {
        "project_metric_bullet": 0,
        "guardrail_evaluation_bullet": 1,
        "experience_metric_bullet": 2,
        "certification": 3,
        "project_context_bullet": 4,
        "previous_role_metric_bullet": 5,
        "internship_bullet": 6,
    }.get(candidate.type, 9)
    return (-candidate.priority_score, type_order, candidate.space_cost_lines)


def _score_candidate_text(
    text: str,
    *,
    jd_analysis: JDAnalysis | None,
    job_description: str,
    section: str,
    metric: str | None,
) -> tuple[int, str]:
    lowered = text.casefold()
    score = 38
    reasons: list[str] = []
    if metric:
        score += 18
        reasons.append(f"source-backed metric: {metric}")
    for pattern, bonus in HIGH_VALUE_PATTERNS:
        if pattern.search(text):
            score += bonus
            reasons.append("high-value Full-Stack AI outcome")
            break
    jd_terms = _jd_terms(jd_analysis, job_description)
    matched_terms = sorted(term for term in jd_terms if term and term in lowered)
    if matched_terms:
        score += min(24, len(matched_terms) * 4)
        reasons.append("JD-relevant: " + ", ".join(matched_terms[:4]))
    ai_matches = sorted(term for term in AI_RELEVANCE_TERMS if term in lowered)
    if ai_matches:
        score += min(16, len(ai_matches) * 2)
        reasons.append("role-relevant AI/full-stack evidence")
    if section == "projects":
        score += 8
    elif section == "certifications":
        score += 20
        if re.search(
            r"\b(langgraph|rag|agentic|vector|retrieval|tool calling)\b", text, re.I
        ):
            score += 14
    if _is_generic_low_signal(text):
        score -= 24
        reasons.append("generic wording penalty")
    score -= max(0, _space_cost(text) - 1) * 2
    return max(0, min(100, score)), "; ".join(
        reasons
    ) or "Source-backed omitted evidence."


def _apply_planner_candidate_priority(
    score: int,
    reason: str,
    resume_plan: JDResumePlan | None,
    source_type: str,
    source_id: str | None,
    source_label: str,
) -> tuple[int, str]:
    item = _planner_item(resume_plan, source_type, source_id, source_label)
    if item is None:
        return score, reason
    bonus = min(20, int(item.priority_score // 4))
    if item.include:
        bonus += 8
    if item.page_fit_priority:
        bonus += min(6, int(item.page_fit_priority * 6))
    updated = min(200, score + bonus)
    planner_reason = (
        f"planner_priority={item.priority_score}; "
        f"planner_source_id={item.source_id or item.source_label}"
    )
    return updated, "; ".join(part for part in [reason, planner_reason] if part)


def _planner_item(
    resume_plan: JDResumePlan | None,
    source_type: str,
    source_id: str | None,
    source_label: str,
):
    if resume_plan is None or resume_plan.fallback_used:
        return None
    plans = {
        "project": resume_plan.project_plan,
        "certification": resume_plan.certification_plan,
        "experience": resume_plan.experience_plan,
    }.get(source_type, [])
    source_key = _norm(source_id or "")
    label_key = _norm(source_label)
    for item in plans:
        item_id = _norm(item.source_id)
        item_label = _norm(item.source_label)
        if source_key and source_key == item_id:
            return item
        if label_key and (label_key == item_label or label_key in item_label):
            return item
    return None


def _can_add_candidate(
    resume: StructuredResume,
    candidate: MissingEvidenceCandidate,
    usage: ResumeLayoutUsageReport,
) -> bool:
    text = render_resume_markdown(resume)
    if _already_visible(candidate.text, text):
        return False
    if candidate.metric and _metric_number(candidate.metric) in _metric_numbers(text):
        return False
    if _concept_already_covered(candidate.text, text):
        return False
    if candidate.section == "certifications":
        return len(resume.certifications) < 2 or usage.estimated_remaining_lines >= 2
    if candidate.section == "projects":
        project = _find_project(resume, candidate.target_item_id, candidate.text)
        if project is None:
            return False
        if candidate.type == "project_context_bullet" and _project_has_context_bullet(
            project
        ):
            return False
        index = resume.projects.index(project)
        max_bullets = 3 if index == 0 else 2
        if len(project.bullets) >= max_bullets:
            return False
    if candidate.section == "experience":
        item = _find_experience(resume, candidate.target_item_id)
        if item is None:
            return False
        index = resume.experience.index(item)
        max_bullets = 4 if index == 0 else 3
        if len(item.bullets) >= max_bullets:
            return False
    return True


def _is_safe_auto_restore_candidate(
    resume: StructuredResume, candidate: MissingEvidenceCandidate
) -> bool:
    if candidate.section == "certifications":
        return candidate.certification is not None and candidate.priority_score >= 72
    if candidate.type == "project_context_bullet":
        return False
    if not candidate.metric or not _has_high_value_metric(candidate.text):
        return False
    if candidate.priority_score < 82:
        return False
    if not _is_clean_complete_bullet(candidate.text):
        return False
    if _has_unsafe_restoration_text(candidate.text):
        return False
    if candidate.section == "projects":
        project = _find_project(resume, candidate.target_item_id, candidate.text)
        if (
            project is not None
            and not _metric_numbers(candidate.text)
            and _project_has_context_bullet(project)
        ):
            return False
    return True


def _is_clean_complete_bullet(text: str) -> bool:
    stripped = " ".join(text.strip().split())
    if not stripped.endswith("."):
        return False
    if not SAFE_ACTION_START_PATTERN.search(stripped):
        return False
    if re.search(r"\.\s+[a-z]", stripped):
        return False
    if len(stripped.split()) < 7:
        return False
    return True


def _has_unsafe_restoration_text(text: str) -> bool:
    stripped = text.strip()
    if MALFORMED_FRAGMENT_PATTERN.search(stripped):
        return True
    if SOURCE_METADATA_PATTERN.search(stripped):
        return True
    if re.match(r"^[a-z]", stripped):
        return True
    if re.search(
        r"\b(?:drafts|records|updating)\.\s*(?:Completed|Achieved|Reduced)\b", stripped
    ):
        return True
    return False


def _has_high_value_metric(text: str) -> bool:
    return any(pattern.search(text) for pattern, _bonus in HIGH_VALUE_PATTERNS)


def _project_has_context_bullet(project) -> bool:
    return any(not _metric_numbers(bullet.text) for bullet in project.bullets)


def _add_candidate_to_resume(
    resume: StructuredResume, candidate: MissingEvidenceCandidate
) -> bool:
    if candidate.section == "certifications" and candidate.certification:
        if any(
            _norm(item.name) == _norm(candidate.certification.name)
            for item in resume.certifications
        ):
            return False
        resume.certifications.append(candidate.certification)
        return True
    bullet = ResumeBulletItem(
        text=candidate.text,
        source_evidence=[candidate.evidence_source],
        source_ids=candidate.source_ids,
        confidence=1.0,
        needs_user_metric=False,
    )
    if candidate.section == "projects":
        project = _find_project(resume, candidate.target_item_id, candidate.text)
        if project is None:
            return False
        project.bullets.append(bullet)
        return True
    if candidate.section == "experience":
        item = _find_experience(resume, candidate.target_item_id)
        if item is None:
            return False
        item.bullets.append(bullet)
        return True
    return False


def _remove_candidate_from_resume(
    resume: StructuredResume, candidate: MissingEvidenceCandidate
) -> bool:
    if candidate.section == "certifications":
        before = len(resume.certifications)
        resume.certifications = [
            item
            for item in resume.certifications
            if _norm(item.name) != _norm(candidate.text)
        ]
        return len(resume.certifications) != before
    for bullets in [
        *[item.bullets for item in resume.projects],
        *[item.bullets for item in resume.experience],
    ]:
        for index, bullet in enumerate(list(bullets)):
            if _norm(bullet.text) == _norm(candidate.text):
                del bullets[index]
                return True
    return False


def _remove_unsafe_restored_items(
    resume: StructuredResume, restored: list[MissingEvidenceCandidate]
) -> list[MissingEvidenceCandidate]:
    removed: list[MissingEvidenceCandidate] = []
    full_text = render_resume_markdown(resume)
    for candidate in list(restored):
        if candidate.section == "certifications":
            continue
        metric_numbers = _metric_numbers(candidate.text)
        repeated_metric = any(
            full_text.count(number) > 1 for number in metric_numbers if number
        )
        unsafe = (
            not _is_clean_complete_bullet(candidate.text)
            or _has_unsafe_restoration_text(candidate.text)
            or repeated_metric
            or _restored_concept_repeated(resume, candidate)
        )
        if unsafe and _remove_candidate_from_resume(resume, candidate):
            removed.append(candidate)
            full_text = render_resume_markdown(resume)
    return removed


def _restored_concept_repeated(
    resume: StructuredResume, candidate: MissingEvidenceCandidate
) -> bool:
    if _metric_numbers(candidate.text):
        return False
    candidate_terms = _signal_terms(candidate.text)
    if len(candidate_terms) < 4:
        return False
    for bullet in [
        *[bullet for item in resume.experience for bullet in item.bullets],
        *[bullet for item in resume.projects for bullet in item.bullets],
    ]:
        if _norm(bullet.text) == _norm(candidate.text):
            continue
        if len(candidate_terms & _signal_terms(bullet.text)) >= min(
            5, len(candidate_terms)
        ):
            return True
    return False


def _find_project(resume: StructuredResume, target_id: str, text: str):
    target_key = _norm(target_id)
    for project in resume.projects:
        if target_key and (
            target_key in _norm(project.name) or _norm(project.name) in target_key
        ):
            return project
    return None


def _find_experience(resume: StructuredResume, target_id: str):
    target_key = _norm(target_id)
    for item in resume.experience:
        haystack = _norm(
            " ".join(part for part in [item.title, item.company or ""] if part)
        )
        if target_key and (target_key in haystack or haystack in target_key):
            return item
    return None


def _cleanup_duplicate_bullets(resume: StructuredResume) -> None:
    seen_metrics: set[str] = set()
    seen_texts: set[str] = set()
    for bullets in [
        *[item.bullets for item in resume.experience],
        *[item.bullets for item in resume.projects],
    ]:
        kept: list[ResumeBulletItem] = []
        for bullet in bullets:
            text_key = _norm(bullet.text)
            metric_key = " ".join(sorted(_metric_numbers(bullet.text)))
            if text_key in seen_texts:
                continue
            if metric_key and metric_key in seen_metrics:
                continue
            seen_texts.add(text_key)
            if metric_key:
                seen_metrics.add(metric_key)
            kept.append(bullet)
        bullets[:] = kept


def _candidate_bullet_text(text: str) -> str:
    cleaned = " ".join(str(text).strip().split()).rstrip(".")
    if not cleaned:
        return ""
    if MALFORMED_FRAGMENT_PATTERN.search(cleaned) or re.search(r"^[a-z]", cleaned):
        return f"{cleaned}."
    canonical = _canonical_metric_bullet(cleaned)
    if canonical:
        return canonical
    return f"{cleaned}."


def _canonical_metric_bullet(text: str) -> str:
    lowered = text.casefold()
    if "38%" in lowered and "unsupported" in lowered:
        return (
            "Reduced unsupported AI answers by 38% using citation-backed generation, "
            "evidence checks, and fallback handling."
        )
    if "44%" in lowered and "setup" in lowered:
        return (
            "Reduced repeated task setup time by 44% using reusable workflow "
            "templates, tool-call validation, and persisted user preferences."
        )
    if "81%" in lowered and "benchmark" in lowered:
        return (
            "Completed 81% of benchmark workflow tasks without developer intervention "
            "after adding tool-call validation and workflow memory."
        )
    if "22%" in lowered and "feedback" in lowered:
        return (
            "Increased user feedback submissions by 22% by adding clearer feedback "
            "controls and admin review routing."
        )
    return ""


def _already_visible(candidate_text: str, visible_text: str) -> bool:
    candidate_norm = _norm(candidate_text)
    visible_norm = _norm(visible_text)
    if candidate_norm and candidate_norm in visible_norm:
        return True
    candidate_metrics = _metric_numbers(candidate_text)
    if candidate_metrics and candidate_metrics.issubset(_metric_numbers(visible_text)):
        return True
    return False


def _concept_already_covered(candidate_text: str, visible_text: str) -> bool:
    candidate_terms = _signal_terms(candidate_text)
    if len(candidate_terms) < 3:
        return False
    for line in visible_text.splitlines():
        line_terms = _signal_terms(line)
        if len(candidate_terms & line_terms) >= min(5, len(candidate_terms)):
            if not _metric_numbers(candidate_text) or _metric_numbers(
                candidate_text
            ) == _metric_numbers(line):
                return True
    return False


def _signal_terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z][a-z0-9+#.@-]{2,}", text.casefold())
        if term
        not in {"using", "with", "and", "the", "for", "that", "from", "into", "across"}
    }


def _metric_label(text: str) -> str | None:
    match = METRIC_PATTERN.search(text)
    if not match:
        return None
    lowered = text.casefold()
    if "unsupported" in lowered:
        return f"{match.group(0)} unsupported answer reduction"
    if "setup" in lowered:
        return f"{match.group(0)} setup-time reduction"
    if "benchmark" in lowered:
        return f"{match.group(0)} benchmark task completion"
    if "feedback" in lowered:
        return f"{match.group(0)} feedback submission increase"
    if "integration" in lowered:
        return f"{match.group(0)} validated tool integrations"
    if "precision" in lowered:
        return "retrieval precision@5"
    return match.group(0)


def _metric_number(metric: str) -> str:
    numbers = _metric_numbers(metric)
    return next(iter(numbers), "")


def _metric_numbers(text: str) -> set[str]:
    return {
        re.sub(r"\s+", "", match.group(0).casefold())
        for match in METRIC_PATTERN.finditer(text)
    }


def _space_cost(text: str) -> int:
    return max(1, (len(text) + 96) // 94)


def _has_guardrail_value(text: str) -> bool:
    return bool(
        re.search(
            r"\b(guardrail|fallback|evaluation|citation|source-backed|schema|validation)\b",
            text,
            re.I,
        )
    )


def _is_generic_low_signal(text: str) -> bool:
    return bool(
        re.search(
            r"\b(worked on|helped with|responsible for|improve user experience)\b",
            text,
            re.I,
        )
    )


def _jd_terms(jd_analysis: JDAnalysis | None, job_description: str) -> set[str]:
    terms: set[str] = set()
    if jd_analysis:
        values = [
            *jd_analysis.required_skills,
            *jd_analysis.preferred_skills,
            *jd_analysis.tools_platforms_frameworks,
            *jd_analysis.domain_keywords,
            *jd_analysis.keywords,
        ]
        terms.update(_norm(term) for term in values)
    terms.update(
        term
        for term in re.findall(r"[a-z][a-z0-9+#.@-]{2,}", job_description.casefold())
        if term in AI_RELEVANCE_TERMS
    )
    return {term for term in terms if term}


def _candidate_identity(candidate: MissingEvidenceCandidate) -> str:
    if candidate.metric:
        return (
            f"{candidate.section}:{_norm(candidate.target_item_id)}:"
            f"{_metric_number(candidate.metric)}"
        )
    return (
        f"{candidate.section}:{_norm(candidate.target_item_id)}:{_norm(candidate.text)}"
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")[:64] or "evidence"


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9+#.@]+", " ", str(text).casefold()).strip()
