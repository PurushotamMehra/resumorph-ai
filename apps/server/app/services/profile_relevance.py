import re
from typing import Any

from app.schemas.job_target import (
    EvidenceRetrievalResult,
    JDAnalysis,
    JDResumeScoringRubric,
    SelectedProfileContent,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_evidence_cards import extract_evidence_cards
from app.services.resume_source_normalization import normalize_term, normalize_terms
from app.services.semantic_evidence_retriever import retrieve_relevant_evidence


def select_relevant_profile_content(
    profile: MasterProfile,
    analysis: JDAnalysis,
    rubric: JDResumeScoringRubric | None = None,
    evidence_retrieval: EvidenceRetrievalResult | None = None,
    retrieval_disabled: bool = False,
) -> SelectedProfileContent:
    if evidence_retrieval is None:
        evidence_retrieval = retrieve_relevant_evidence(
            evidence_cards=extract_evidence_cards(profile),
            analysis=analysis,
            rubric=rubric,
            disabled=retrieval_disabled,
        )
    retrieval_scores = _retrieval_scores_by_source(evidence_retrieval)
    profile_terms = _profile_skill_terms(profile)
    jd_skills = _dedupe(
        [
            *analysis.required_skills,
            *analysis.preferred_skills,
            *analysis.tools_platforms_frameworks,
        ]
    )
    selected_skills = [
        skill for skill in jd_skills if _contains_term(profile_terms, skill)
    ]
    missing = [
        f"Missing or weak evidence for JD skill: {skill}"
        for skill in analysis.required_skills
        if not _contains_term(profile_terms, skill)
    ]

    target_terms = _target_terms(analysis)
    selected_experience = _ranked_items(
        [item.model_dump(mode="json") for item in profile.experience],
        target_terms,
        [
            "role",
            "company",
            "domain",
            "summary",
            "responsibilities",
            "achievements",
            "tools",
        ],
        3,
        retrieval_scores,
        "experience",
    )
    selected_projects = _ranked_items(
        [item.model_dump(mode="json") for item in profile.projects],
        target_terms,
        [
            "name",
            "description",
            "tech_stack",
            "role",
            "features",
            "impact",
            "ai_concepts",
            "backend_concepts",
            "mobile_concepts",
            "metrics",
            "notes",
        ],
        3,
        retrieval_scores,
        "project",
    )
    selected_certifications = _ranked_items(
        [item.model_dump(mode="json") for item in profile.certifications],
        target_terms,
        ["name", "issuer", "skills", "notes"],
        3,
        retrieval_scores,
        "certification",
    )
    selected_education = [
        item.model_dump(mode="json")
        for item in profile.education[:2]
        if any([item.institution, item.degree, item.branch])
    ]

    selected_profile_facts = []
    if profile.summary:
        selected_profile_facts.append(profile.summary)
    selected_profile_facts.extend(_string_items(profile.achievements, target_terms, 3))
    selected_profile_facts.extend(_string_items(profile.career_notes, target_terms, 3))
    selected_profile_facts.extend(
        _string_items(profile.resume_targets, target_terms, 3)
    )

    omitted = _omitted_items(profile, selected_experience, selected_projects)
    if not selected_skills:
        missing.append("No exact JD skill matches were found in the Master Profile.")
    if not selected_experience and not selected_projects:
        missing.append("No strong experience or project evidence matched the JD terms.")

    return SelectedProfileContent(
        selected_profile_facts=_dedupe(selected_profile_facts)[:8],
        selected_skills=selected_skills,
        selected_experience=selected_experience,
        selected_projects=selected_projects,
        selected_education=selected_education,
        selected_certifications=selected_certifications,
        omitted_but_possible_items=omitted[:8],
        missing_or_weak_areas=_dedupe(missing),
    )


def profile_has_skill(profile: MasterProfile, skill: str) -> bool:
    return _contains_term(_profile_skill_terms(profile), skill)


def _profile_skill_terms(profile: MasterProfile) -> set[str]:
    terms: set[str] = set()
    for skills in profile.skills.values():
        for skill in skills:
            terms.update(normalize_terms(skill))
    for item in profile.experience:
        for tool in item.tools:
            terms.update(normalize_terms(tool))
    for item in profile.projects:
        for skill in [
            *item.tech_stack,
            *item.ai_concepts,
            *item.backend_concepts,
            *item.mobile_concepts,
        ]:
            terms.update(normalize_terms(skill))
    for item in profile.certifications:
        for skill in item.skills:
            terms.update(normalize_terms(skill))
    return {term for term in terms if term}


def _target_terms(analysis: JDAnalysis) -> set[str]:
    terms = [
        *analysis.required_skills,
        *analysis.preferred_skills,
        *analysis.tools_platforms_frameworks,
        *analysis.domain_keywords,
        *analysis.keywords,
        analysis.role_category.replace("_", " "),
    ]
    return {_normalize(term) for term in terms if _normalize(term)}


def _ranked_items(
    items: list[dict[str, Any]],
    target_terms: set[str],
    fields: list[str],
    limit: int,
    retrieval_scores: dict[tuple[str, str], float] | None = None,
    source_type: str = "",
) -> list[dict[str, Any]]:
    scored: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(items):
        text = " ".join(_flatten(item.get(field)) for field in fields)
        score = _score(text, target_terms)
        if retrieval_scores and source_type:
            score += int(
                retrieval_scores.get(
                    (source_type, _source_id(item, source_type, index)), 0.0
                )
                / 3
            )
        if score > 0:
            scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:limit]]


def _string_items(
    values: list[str | dict[str, Any]],
    target_terms: set[str],
    limit: int,
) -> list[str]:
    scored: list[tuple[int, str]] = []
    for value in values:
        rendered = _flatten(value)
        score = _score(rendered, target_terms)
        if score > 0:
            scored.append((score, rendered))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:limit]]


def _omitted_items(
    profile: MasterProfile,
    selected_experience: list[dict[str, Any]],
    selected_projects: list[dict[str, Any]],
) -> list[str]:
    selected_exp_ids = {
        str(item.get("id") or item.get("company") or "") for item in selected_experience
    }
    selected_project_ids = {
        str(item.get("id") or item.get("name") or "") for item in selected_projects
    }
    omitted: list[str] = []
    for item in profile.experience:
        key = str(item.id or item.company or "")
        if key not in selected_exp_ids and (item.role or item.company):
            omitted.append(
                f"Experience omitted for lower JD relevance: {item.role} at {item.company}".strip()
            )
    for item in profile.projects:
        key = str(item.id or item.name or "")
        if key not in selected_project_ids and item.name:
            omitted.append(f"Project omitted for lower JD relevance: {item.name}")
    return omitted


def _score(text: str, target_terms: set[str]) -> int:
    normalized = _normalize(text)
    score = 0
    for term in target_terms:
        if term and term in normalized:
            score += 5 if " " in term else 3
    if re.search(r"\d|%|\$", text):
        score += 2
    return score


def _contains_term(profile_terms: set[str], skill: str) -> bool:
    normalized = normalize_term(skill)
    return normalized in profile_terms or bool(normalize_terms(skill) & profile_terms)


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold().strip())


def _retrieval_scores_by_source(
    result: EvidenceRetrievalResult,
) -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    if not result.used:
        return scores
    for item in result.ranked_cards:
        if item.source_type not in {"experience", "project", "certification"}:
            continue
        key = (item.source_type, item.source_id)
        scores[key] = max(scores.get(key, 0.0), item.relevance_score)
    return scores


def _source_id(item: dict[str, Any], source_type: str, index: int) -> str:
    if item.get("id"):
        return str(item["id"])
    if source_type == "project":
        return str(item.get("name") or f"project-{index}")
    if source_type == "certification":
        return str(item.get("name") or f"certification-{index}")
    return str(item.get("company") or item.get("role") or f"experience-{index}")


def _flatten(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(_flatten(item) for item in value)
    if isinstance(value, dict):
        return " ".join(f"{key} {_flatten(item)}" for key, item in value.items())
    return str(value)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = value.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result
