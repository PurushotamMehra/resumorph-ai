from __future__ import annotations

import re
from typing import Any

from app.schemas.job_target import (
    EvidenceRetrievalResult,
    JDAnalysis,
    JDResumeGenerationSettings,
    JDResumePlan,
    JDResumePlanItem,
    JDResumeScoringRubric,
    SelectedProfileContent,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_evidence_cards import EvidenceCard
from app.services.resume_source_normalization import (
    expand_supported_terms,
    is_supported_term,
    normalize_term,
)

METRIC_PATTERN = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*(?:%|x|ms|s|sec|hours|days)?\b")
YEAR_PATTERN = re.compile(r"\b(20\d{2}|19\d{2})\b")
READABILITY_TERMS = {
    "built",
    "created",
    "designed",
    "delivered",
    "improved",
    "reduced",
    "optimized",
    "validated",
    "owned",
    "led",
}
LOW_SIGNAL_TERMS = {"github", "website", "postman", "jira", "vs code"}


def build_jd_resume_plan(
    *,
    profile: MasterProfile,
    analysis: JDAnalysis,
    rubric: JDResumeScoringRubric,
    selected: SelectedProfileContent,
    evidence_cards: list[EvidenceCard],
    settings: JDResumeGenerationSettings,
    evidence_retrieval: EvidenceRetrievalResult | None = None,
) -> JDResumePlan:
    """Create a deterministic, rubric-driven resume strategy plan."""
    supported_terms = _supported_profile_terms(profile)
    required = _supported_keywords(rubric.required_keywords, supported_terms)
    preferred = _supported_keywords(
        [*rubric.preferred_keywords, *rubric.high_value_keywords], supported_terms
    )
    selected_ids = _selected_source_ids(selected)

    experience_plan = _plan_items(
        items=[item.model_dump(mode="json") for item in profile.experience],
        source_type="experience",
        analysis=analysis,
        rubric=rubric,
        selected_ids=selected_ids,
        settings=settings,
        evidence_cards=evidence_cards,
        evidence_retrieval=evidence_retrieval,
    )
    project_plan = _plan_items(
        items=[item.model_dump(mode="json") for item in profile.projects],
        source_type="project",
        analysis=analysis,
        rubric=rubric,
        selected_ids=selected_ids,
        settings=settings,
        evidence_cards=evidence_cards,
        evidence_retrieval=evidence_retrieval,
    )
    certification_plan = _plan_items(
        items=[item.model_dump(mode="json") for item in profile.certifications],
        source_type="certification",
        analysis=analysis,
        rubric=rubric,
        selected_ids=selected_ids,
        settings=settings,
        evidence_cards=evidence_cards,
        evidence_retrieval=evidence_retrieval,
    )

    experience_plan = _with_inclusion_budget(
        experience_plan, 2 if settings.target_page_count == 1 else 3
    )
    project_plan = _with_inclusion_budget(
        project_plan,
        2
        if settings.target_page_count == 1 and settings.page_limit_mode == "strict"
        else 3,
    )
    certification_plan = _with_inclusion_budget(certification_plan, 2)

    included_experience = [item for item in experience_plan if item.include]
    included_projects = [item for item in project_plan if item.include]
    included_certifications = [item for item in certification_plan if item.include]
    return JDResumePlan(
        target_role=rubric.target_role or analysis.role_category.replace("_", " "),
        role_family=rubric.role_family,
        summary_strategy=_summary_strategy(rubric, required, preferred),
        skills_strategy=_dedupe([*required, *preferred])[:18],
        experience_plan=experience_plan,
        project_plan=project_plan,
        certification_plan=certification_plan,
        bullet_budget={
            "experience": sum(item.target_bullet_count for item in included_experience),
            "projects": sum(item.target_bullet_count for item in included_projects),
            "certifications": len(included_certifications),
        },
        must_include_keywords=required[:16],
        preferred_keywords=preferred[:16],
        evidence_priority_notes=[
            "Prioritized source-backed evidence with required JD keyword overlap.",
            "Preferred metric-backed, recent, readable evidence when scores were close.",
        ],
        underfill_priority=_underfill_priority(
            included_projects, included_certifications, included_experience
        ),
        prune_priority=_prune_priority(
            certification_plan, project_plan, experience_plan
        ),
        avoid_overfocus=rubric.avoid_overfocus,
        unsupported_or_missing_requirements=[
            keyword
            for keyword in rubric.required_keywords[:20]
            if not is_supported_term(keyword, supported_terms)
        ],
        confidence=_plan_confidence(rubric, included_experience, included_projects),
        fallback_used=False,
    )


def fallback_jd_resume_plan(
    *,
    analysis: JDAnalysis,
    rubric: JDResumeScoringRubric | None = None,
    reason: str = "planner unavailable",
) -> JDResumePlan:
    target_role = rubric.target_role if rubric else analysis.role_category
    role_family = rubric.role_family if rubric else analysis.role_category
    return JDResumePlan(
        target_role=target_role,
        role_family=role_family,
        summary_strategy="Use existing deterministic JD-specific selection.",
        must_include_keywords=(
            rubric.required_keywords if rubric else analysis.required_skills
        )[:12],
        preferred_keywords=(
            rubric.preferred_keywords if rubric else analysis.preferred_skills
        )[:12],
        evidence_priority_notes=[reason[:180]],
        unsupported_or_missing_requirements=(
            rubric.unsupported_or_missing_requirements if rubric else []
        )[:12],
        confidence=0.0,
        fallback_used=True,
    )


def apply_plan_to_selected_content(
    profile: MasterProfile,
    selected: SelectedProfileContent,
    plan: JDResumePlan | None,
) -> SelectedProfileContent:
    if plan is None or plan.fallback_used:
        return selected
    return selected.model_copy(
        update={
            "selected_experience": _planned_dict_items(
                [item.model_dump(mode="json") for item in profile.experience],
                selected.selected_experience,
                plan.experience_plan,
            ),
            "selected_projects": _planned_dict_items(
                [item.model_dump(mode="json") for item in profile.projects],
                selected.selected_projects,
                plan.project_plan,
            ),
            "selected_certifications": _planned_dict_items(
                [item.model_dump(mode="json") for item in profile.certifications],
                selected.selected_certifications,
                plan.certification_plan,
            ),
        }
    )


def compact_plan_diagnostics(plan: JDResumePlan) -> dict[str, Any]:
    return {
        "target_role": plan.target_role,
        "role_family": plan.role_family,
        "summary_strategy": plan.summary_strategy,
        "bullet_budget": dict(plan.bullet_budget),
        "must_include_keywords": plan.must_include_keywords[:12],
        "preferred_keywords": plan.preferred_keywords[:12],
        "experience_priority": _compact_items(plan.experience_plan),
        "project_priority": _compact_items(plan.project_plan),
        "certification_priority": _compact_items(plan.certification_plan),
        "underfill_priority": plan.underfill_priority[:8],
        "prune_priority": plan.prune_priority[:8],
        "avoid_overfocus": plan.avoid_overfocus[:8],
        "unsupported_or_missing_requirements": plan.unsupported_or_missing_requirements[
            :12
        ],
        "confidence": plan.confidence,
        "fallback_used": plan.fallback_used,
    }


def _plan_items(
    *,
    items: list[dict[str, Any]],
    source_type: str,
    analysis: JDAnalysis,
    rubric: JDResumeScoringRubric,
    selected_ids: set[str],
    settings: JDResumeGenerationSettings,
    evidence_cards: list[EvidenceCard],
    evidence_retrieval: EvidenceRetrievalResult | None = None,
) -> list[JDResumePlanItem]:
    scored: list[JDResumePlanItem] = []
    for index, item in enumerate(items):
        source_id = _source_id(item, source_type, index)
        text = _item_text(item)
        cards = [
            card
            for card in evidence_cards
            if card.source_type == source_type and card.source_id == source_id
        ]
        score, keywords, reasons = _score_text(
            text=text,
            cards=cards,
            source_id=source_id,
            source_type=source_type,
            selected_ids=selected_ids,
            analysis=analysis,
            rubric=rubric,
            evidence_retrieval=evidence_retrieval,
        )
        target_bullet_count = _target_bullet_count(
            score, source_type, settings, has_metrics=bool(METRIC_PATTERN.search(text))
        )
        scored.append(
            JDResumePlanItem(
                source_id=source_id,
                source_label=_source_label(item, source_type),
                priority_score=round(score, 2),
                include=False,
                target_bullet_count=target_bullet_count,
                focus_keywords=keywords[:8],
                reason="; ".join(reasons[:3]) or "Lower rubric overlap.",
                page_fit_priority=round(_page_fit_score(text, source_type), 2),
                prune_priority=round(_prune_score(score, text, source_type), 2),
            )
        )
    return sorted(
        scored,
        key=lambda item: (
            item.priority_score,
            item.page_fit_priority,
            -item.prune_priority,
            item.source_label.casefold(),
        ),
        reverse=True,
    )


def _score_text(
    *,
    text: str,
    cards: list[EvidenceCard],
    source_id: str,
    source_type: str,
    selected_ids: set[str],
    analysis: JDAnalysis,
    rubric: JDResumeScoringRubric,
    evidence_retrieval: EvidenceRetrievalResult | None = None,
) -> tuple[float, list[str], list[str]]:
    normalized = _normalize(text)
    weights = rubric.scoring_weights
    score = 0.0
    reasons: list[str] = []
    required = _matched_terms(normalized, rubric.required_keywords)
    preferred = _matched_terms(
        normalized, [*rubric.preferred_keywords, *rubric.high_value_keywords]
    )
    responsibilities = _matched_terms(normalized, analysis.responsibilities)
    role_terms = _matched_terms(normalized, _role_terms(rubric.role_family))
    domain = _matched_terms(normalized, analysis.domain_keywords)
    ats = _matched_terms(normalized, analysis.keywords)
    if required:
        score += weights.get("required_skill_match", 22.0) * min(len(required), 4) / 4
        reasons.append("required match: " + ", ".join(required[:3]))
    if preferred:
        score += weights.get("preferred_skill_match", 8.0) * min(len(preferred), 4) / 4
        reasons.append("preferred match: " + ", ".join(preferred[:3]))
    if responsibilities:
        score += (
            weights.get("responsibility_match", 16.0)
            * min(len(responsibilities), 3)
            / 3
        )
        reasons.append("responsibility overlap")
    if role_terms:
        score += weights.get("role_title_match", 6.0)
    if domain:
        score += weights.get("domain_fit", 6.0) * min(len(domain), 3) / 3
    if source_type == "project" and (required or preferred or responsibilities):
        score += weights.get("project_relevance", 8.0)
    if source_type == "certification" and (required or preferred):
        score += weights.get("certification_relevance", 3.0)
    if METRIC_PATTERN.search(text) or any(card.metrics for card in cards):
        score += weights.get("metric_strength", 5.0)
        reasons.append("metric-backed")
    if _recency_score(text):
        score += weights.get("recency", 4.0) * _recency_score(text)
    if source_id in selected_ids:
        score += weights.get("source_confidence", 6.0)
    if ats:
        score += weights.get("ats_keyword_value", 5.0) * min(len(ats), 5) / 5
    if _readability_score(text):
        score += weights.get("human_readability_value", 3.0) * _readability_score(text)
    score += weights.get("page_fit_value", 3.0) * _page_fit_score(text, source_type)
    retrieval_item = _retrieval_item_for_source(
        evidence_retrieval, source_type, source_id
    )
    if retrieval_item:
        boost = min(14.0, retrieval_item.relevance_score * 0.22)
        score += boost
        reasons.append(
            "retrieval match: " + ", ".join(retrieval_item.matched_terms[:3])
        )
        keywords = _dedupe(
            [*required, *preferred, *domain, *ats, *retrieval_item.matched_terms]
        )
    else:
        keywords = _dedupe([*required, *preferred, *domain, *ats])
    if source_type == "certification" and not keywords:
        return 0.0, [], ["No JD keyword overlap."]
    return score, keywords, reasons


def _with_inclusion_budget(
    items: list[JDResumePlanItem], max_included: int
) -> list[JDResumePlanItem]:
    included = 0
    planned: list[JDResumePlanItem] = []
    for item in items:
        include = included < max_included and item.priority_score > 0
        if include:
            included += 1
        planned.append(item.model_copy(update={"include": include}))
    return planned


def _planned_dict_items(
    all_items: list[dict[str, Any]],
    fallback_items: list[dict[str, Any]],
    plan_items: list[JDResumePlanItem],
) -> list[dict[str, Any]]:
    by_id = {
        _source_id(item, _infer_source_type(item), index): item
        for index, item in enumerate(all_items)
    }
    planned = [
        by_id[item.source_id]
        for item in plan_items
        if item.include and item.source_id in by_id
    ]
    if planned:
        return planned
    return fallback_items


def _compact_items(items: list[JDResumePlanItem]) -> list[dict[str, Any]]:
    return [
        {
            "source_id": item.source_id,
            "source_label": item.source_label,
            "priority_score": item.priority_score,
            "include": item.include,
            "target_bullet_count": item.target_bullet_count,
            "focus_keywords": item.focus_keywords[:6],
            "page_fit_priority": item.page_fit_priority,
            "prune_priority": item.prune_priority,
        }
        for item in items[:8]
    ]


def _supported_profile_terms(profile: MasterProfile) -> set[str]:
    terms: list[str] = []
    for skills in profile.skills.values():
        terms.extend(skills)
    for item in profile.experience:
        terms.extend(item.tools)
    for item in profile.projects:
        terms.extend(
            [
                *item.tech_stack,
                *item.ai_concepts,
                *item.backend_concepts,
                *item.mobile_concepts,
            ]
        )
    for item in profile.certifications:
        terms.extend(item.skills)
        if item.name:
            terms.append(item.name)
    return expand_supported_terms(terms)


def _supported_keywords(values: list[str], supported_terms: set[str]) -> list[str]:
    return _dedupe(
        [value for value in values if is_supported_term(value, supported_terms)]
    )


def _source_id(item: dict[str, Any], source_type: str, index: int) -> str:
    if item.get("id"):
        return str(item["id"])
    if source_type == "project":
        return str(item.get("name") or f"project-{index}")
    if source_type == "certification":
        return str(item.get("name") or f"certification-{index}")
    return str(item.get("company") or item.get("role") or f"experience-{index}")


def _source_label(item: dict[str, Any], source_type: str) -> str:
    if source_type == "project":
        return str(item.get("name") or "")
    if source_type == "certification":
        return str(item.get("name") or "")
    return " at ".join(
        part
        for part in [str(item.get("role") or ""), str(item.get("company") or "")]
        if part
    )


def _infer_source_type(item: dict[str, Any]) -> str:
    if "tech_stack" in item or "features" in item:
        return "project"
    if "issuer" in item or "credential_url" in item:
        return "certification"
    return "experience"


def _item_text(item: dict[str, Any]) -> str:
    return " ".join(_flatten(value) for value in item.values())


def _flatten(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(_flatten(item) for item in value)
    if isinstance(value, dict):
        return " ".join(_flatten(item) for item in value.values())
    return str(value)


def _matched_terms(
    normalized_text: str, values: list[str] | tuple[str, ...]
) -> list[str]:
    matched: list[str] = []
    for value in values:
        normalized = normalize_term(value)
        if normalized and normalized in normalized_text:
            matched.append(value)
    return _dedupe(matched)


def _role_terms(role_family: str) -> list[str]:
    return [part for part in role_family.replace("_", " ").split() if len(part) > 2]


def _recency_score(text: str) -> float:
    years = [int(match) for match in YEAR_PATTERN.findall(text)]
    if not years:
        return 0.35 if "present" in text.casefold() else 0.0
    newest = max(years)
    if newest >= 2025:
        return 1.0
    if newest >= 2023:
        return 0.75
    if newest >= 2020:
        return 0.45
    return 0.15


def _readability_score(text: str) -> float:
    words = re.findall(r"[a-z]+", text.casefold())
    if not words:
        return 0.0
    action = any(word in READABILITY_TERMS for word in words)
    low_signal = sum(1 for word in words if word in LOW_SIGNAL_TERMS)
    return max(0.0, min(1.0, (0.75 if action else 0.35) - low_signal * 0.1))


def _page_fit_score(text: str, source_type: str) -> float:
    word_count = max(1, len(text.split()))
    compactness = 1.0 if word_count <= 80 else max(0.2, 120 / word_count)
    if source_type == "certification":
        compactness += 0.2
    return min(1.0, compactness)


def _prune_score(score: float, text: str, source_type: str) -> float:
    base = max(0.0, 100.0 - score)
    if source_type == "certification":
        base += 8.0
    if len(text.split()) > 120:
        base += 8.0
    return base


def _target_bullet_count(
    score: float,
    source_type: str,
    settings: JDResumeGenerationSettings,
    *,
    has_metrics: bool,
) -> int:
    if source_type == "certification":
        return 0
    if source_type == "project":
        return 2 if score >= 24 and has_metrics else 1
    if settings.content_density == "concise":
        return 2 if score >= 24 else 1
    return 3 if score >= 34 else 2 if score >= 18 else 1


def _selected_source_ids(selected: SelectedProfileContent) -> set[str]:
    ids: set[str] = set()
    for collection, source_type in [
        (selected.selected_experience, "experience"),
        (selected.selected_projects, "project"),
        (selected.selected_certifications, "certification"),
    ]:
        for index, item in enumerate(collection):
            ids.add(_source_id(item, source_type, index))
    return ids


def _retrieval_item_for_source(
    evidence_retrieval: EvidenceRetrievalResult | None,
    source_type: str,
    source_id: str,
):
    if not evidence_retrieval or not evidence_retrieval.used or not source_id:
        return None
    matches = [
        item
        for item in evidence_retrieval.ranked_cards
        if item.source_type == source_type and item.source_id == source_id
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: item.relevance_score)


def _summary_strategy(
    rubric: JDResumeScoringRubric, required: list[str], preferred: list[str]
) -> str:
    focus = ", ".join(_dedupe([*required, *preferred])[:5])
    role = (rubric.target_role or rubric.role_family.replace("_", " ")).replace(
        "_", " "
    )
    if focus:
        return (
            f"Position as a {role} candidate with source-backed evidence for {focus}."
        )
    return f"Position as a {role} candidate using only source-backed strengths."


def _underfill_priority(
    projects: list[JDResumePlanItem],
    certifications: list[JDResumePlanItem],
    experiences: list[JDResumePlanItem],
) -> list[str]:
    return [
        item.source_label
        for item in sorted(
            [*projects, *certifications, *experiences],
            key=lambda item: (item.priority_score, item.page_fit_priority),
            reverse=True,
        )
        if item.source_label
    ][:10]


def _prune_priority(
    certifications: list[JDResumePlanItem],
    projects: list[JDResumePlanItem],
    experiences: list[JDResumePlanItem],
) -> list[str]:
    return [
        item.source_label
        for item in sorted(
            [*certifications, *projects, *experiences],
            key=lambda item: (item.prune_priority, -item.priority_score),
            reverse=True,
        )
        if item.source_label
    ][:10]


def _plan_confidence(
    rubric: JDResumeScoringRubric,
    experiences: list[JDResumePlanItem],
    projects: list[JDResumePlanItem],
) -> float:
    coverage = min(1.0, (len(experiences) + len(projects)) / 3)
    return round(min(1.0, rubric.confidence * 0.65 + coverage * 0.35), 2)


def _normalize(value: str) -> str:
    return normalize_term(value)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result
