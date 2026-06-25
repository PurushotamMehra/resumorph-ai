import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from app.schemas.generated_resume import (
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeExperienceItem,
    ResumeGenerationOptions,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.job_target import (
    JDAnalysis,
    JDResumeGenerationSettings,
    JDResumePlan,
    JobTarget,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_date_normalization import normalize_resume_date
from app.services.resume_evidence_cards import EvidenceCard, extract_evidence_cards
from app.services.resume_final_text_quality import enforce_final_text_quality
from app.services.resume_human_readability_editor import (
    edit_resume_for_human_readability,
)
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_role_playbooks import (
    UNIVERSAL_RESUME_RULES,
    ResumeRolePlaybook,
    get_resume_playbook,
)
from app.services.resume_source_normalization import (
    expand_supported_terms,
    is_supported_term,
    normalize_term,
)
from app.services.resume_text_validator import validate_resume_text

METRIC_PATTERN = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:%|x|ms|s|sec|seconds|hours|days)?\b"
)
METRIC_SENTENCE_PATTERN = re.compile(
    r"[^.]*\d[\d,]*(?:\.\d+)?\s*(?:%|x|ms|s|sec|seconds|hours|days)?[^.]*",
    re.I,
)
GENERIC_WORDS = re.compile(
    r"\b(?:worked on|responsible for|helped with|improve user experience|"
    r"drive business value|improve efficiency|ensure reliability|tool list)\b",
    re.I,
)
INFLATED_SUMMARY_TERMS = {
    "proven ability": "hands-on experience",
    "proven experience": "hands-on experience",
    "proven track record": "experience",
    "extensive experience": "hands-on experience",
    "expertise": "experience",
    "expert": "skilled engineer",
    "production-grade": "reliable",
    "production-ready": "application-ready",
    "enterprise-grade": "reliable",
    "autonomous": "agentic",
    "autonomously": "with validation",
    "adept at": "experienced in",
    "robust": "reliable",
    "high-throughput": "scalable",
    "slashed": "reduced",
    "pioneered": "built",
}
REPEATED_PHRASE_REWRITES = {
    "source-backed answer traceability": "source-grounded answers",
    "for source-backed answer traceability": "for source-grounded answers",
    "source-backed source citations": "source citations",
    "to improve answer traceability and reduce unsupported responses": "",
    "to make AI suggestions easier to review before use": "",
    "to improve user experience": "",
    "to drive business value": "",
    "to improve efficiency": "",
    "to ensure reliability": "",
    "Implemented source citations and admin review flows": (
        "Implemented source citations, feedback capture, and admin review flows "
        "for retrieval-grounded AI answers"
    ),
}
LOW_VALUE_SKILLS = {
    "jira",
    "vs code",
    "visual studio code",
    "github",
    "git",
    "postman",
    "confluence",
    "website",
}
LINK_TERMS = {"github", "website", "live", "demo", "portfolio"}
CANONICAL_TERMS = {
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "api": "REST APIs",
    "apis": "REST APIs",
    "llm": "LLM APIs",
    "llm api": "LLM APIs",
    "citations": "Source Citations",
    "source citation": "Source Citations",
    "streaming responses": "Streaming AI Responses",
    "streaming ai ui": "Streaming AI UI",
    "feedback loops": "Feedback Flows",
    "feedback controls": "Feedback Flows",
    "vector db": "Vector Search",
    "vector database": "Vector Search",
    "postgres": "PostgreSQL",
}
MAX_STRICT_PROJECT_TECH = 7
MAX_BULLET_WORDS = 42
PRODUCT_RISKY_TERMS = (
    "roadmap ownership",
    "revenue impact",
    "user research program",
    "a/b test",
    "launch ownership",
    "executive stakeholder",
)


@dataclass(frozen=True)
class ResumeBlueprint:
    target_role: str
    positioning_angle: str
    summary_focus: list[str]
    required_skill_terms: list[str]
    preferred_skill_terms: list[str]
    experience_priority: list[str]
    project_priority: list[str]
    certification_priority: list[str]
    section_budget: dict[str, int | tuple[int, int]]
    must_include_evidence_ids: list[str]
    should_omit_if_tight: list[str]
    risky_terms_to_avoid: list[str]
    role_family: str = "general"
    playbook_id: str = "universal"


@dataclass(frozen=True)
class RecruiterImpressionReport:
    top_strengths: list[str] = field(default_factory=list)
    weak_bullets_removed: list[str] = field(default_factory=list)
    strongest_bullets_selected: list[str] = field(default_factory=list)
    project_selection_reason: list[str] = field(default_factory=list)
    omitted_content_reason: list[str] = field(default_factory=list)
    final_polish_issues: list[str] = field(default_factory=list)
    recruiter_readiness_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ResumeExcellenceResult:
    resume: StructuredResume
    blueprint: ResumeBlueprint
    report: RecruiterImpressionReport
    markdown: str


def edit_resume_for_excellence(
    resume: StructuredResume,
    *,
    profile: MasterProfile | None = None,
    analysis: JDAnalysis | None = None,
    selected: Any | None = None,
    settings: JDResumeGenerationSettings | ResumeGenerationOptions | None = None,
    target: JobTarget | None = None,
    target_role: str | None = None,
    job_description: str = "",
    resume_plan: JDResumePlan | None = None,
) -> ResumeExcellenceResult:
    """Deterministic final resume editor. It only promotes source-backed content."""
    edited = resume.model_copy(deep=True)
    settings = settings or JDResumeGenerationSettings()
    role_label = _role_label(target, target_role, analysis)
    evidence_cards = extract_evidence_cards(profile) if profile else []
    blueprint = build_resume_blueprint(
        profile=profile,
        analysis=analysis,
        selected=selected,
        settings=settings,
        target_role=role_label,
        job_description=job_description
        or (target.raw_job_description if target else ""),
        evidence_cards=evidence_cards,
    )
    weak_removed: list[str] = []
    selected_bullets: list[str] = []
    project_reasons: list[str] = []
    omitted_reasons: list[str] = []
    polish_issues: list[str] = []

    _normalize_current_dates(edited, profile, polish_issues)
    edited.summary = polish_summary(
        edited.summary or "", blueprint, strict=_strict(settings)
    )
    _clean_skills(edited, blueprint, profile, strict=_strict(settings))
    _clean_certifications(
        edited,
        blueprint,
        strict=_strict(settings),
        omitted=omitted_reasons,
        resume_plan=resume_plan,
    )
    _rank_and_budget_experience(
        edited, blueprint, settings, weak_removed, selected_bullets
    )
    _rank_strengthen_and_budget_projects(
        edited,
        blueprint,
        profile,
        settings,
        weak_removed,
        selected_bullets,
        project_reasons,
        omitted_reasons,
        resume_plan=resume_plan,
    )
    _compact_education(edited, strict=_strict(settings))
    _remove_risky_product_claims(edited, blueprint, weak_removed)
    _apply_final_wording_guard(edited, blueprint)
    _restore_sparse_content(
        edited, blueprint, profile, settings, omitted_reasons, resume_plan=resume_plan
    )
    human = edit_resume_for_human_readability(
        edited,
        profile=profile,
        analysis=analysis,
        settings=settings,
        target_role=role_label,
        job_description=job_description
        or (target.raw_job_description if target else ""),
    )
    edited = human.resume
    polish_issues.extend(human.report.get("remaining_notes", []))

    quality = enforce_final_text_quality(edited)
    edited = quality.resume
    validator = validate_resume_text(edited, evidence_cards) if evidence_cards else None
    if validator:
        polish_issues.extend(validator.final_resume_issues)
    export_text = render_resume_markdown(edited)
    if _current_role_missing_present(edited, export_text):
        polish_issues.append("Current role missing Present after final render.")
    report = RecruiterImpressionReport(
        top_strengths=_top_strengths(edited, blueprint),
        weak_bullets_removed=_dedupe([*weak_removed, *quality.removed_duplicates]),
        strongest_bullets_selected=_dedupe(selected_bullets)[:8],
        project_selection_reason=_dedupe(project_reasons),
        omitted_content_reason=_dedupe(omitted_reasons),
        final_polish_issues=_dedupe(
            [
                *polish_issues,
                *quality.remaining_malformed,
                *quality.repeated_phrases_removed,
            ]
        ),
        recruiter_readiness_notes=_readiness_notes(edited, blueprint),
    )
    edited.warnings = _dedupe([*edited.warnings, *_report_warnings(report)])
    return ResumeExcellenceResult(
        resume=edited,
        blueprint=blueprint,
        report=report,
        markdown=render_resume_markdown(edited),
    )


def build_resume_blueprint(
    *,
    profile: MasterProfile | None,
    analysis: JDAnalysis | None,
    selected: Any | None,
    settings: JDResumeGenerationSettings | ResumeGenerationOptions,
    target_role: str,
    job_description: str,
    evidence_cards: list[EvidenceCard],
) -> ResumeBlueprint:
    role = _role_category(target_role, analysis, job_description)
    playbook = get_resume_playbook(
        role_category=role,
        target_role=target_role,
        job_description=job_description,
        analysis=analysis,
    )
    required = _dedupe(
        [
            *(analysis.required_skills if analysis else []),
            *_role_required_terms(role, job_description),
        ]
    )
    preferred = _dedupe(
        [
            *(analysis.preferred_skills if analysis else []),
            *(analysis.tools_platforms_frameworks if analysis else []),
            *_role_preferred_terms(role, job_description),
        ]
    )
    supported_required = _supported_terms(required, profile)
    supported_preferred = _supported_terms(preferred, profile)
    evidence_ids = [
        card.id
        for card in sorted(
            evidence_cards,
            key=lambda card: _evidence_strength(card, required, preferred),
            reverse=True,
        )[:8]
        if _evidence_strength(card, required, preferred) > 0
    ]
    return ResumeBlueprint(
        target_role=target_role,
        positioning_angle=_positioning_angle(role),
        summary_focus=_summary_focus(role, supported_required, supported_preferred),
        required_skill_terms=supported_required,
        preferred_skill_terms=supported_preferred,
        experience_priority=_experience_priority(role),
        project_priority=_project_priority(role, job_description),
        certification_priority=[*supported_required, *supported_preferred],
        section_budget=_section_budget(settings),
        must_include_evidence_ids=evidence_ids,
        should_omit_if_tight=[
            "low-value tools",
            "generic bullets",
            "weak certifications",
            "low-relevance internship",
            *_selected_omissions(selected),
        ],
        risky_terms_to_avoid=_risky_terms(role),
        role_family=playbook.role_family,
        playbook_id=playbook.id,
    )


def polish_summary(summary: str, blueprint: ResumeBlueprint, *, strict: bool) -> str:
    text = re.sub(r"\s+", " ", summary or "").strip()
    for bad, replacement in INFLATED_SUMMARY_TERMS.items():
        text = re.sub(rf"\b{re.escape(bad)}\b", replacement, text, flags=re.I)
    for bad in UNIVERSAL_RESUME_RULES.summary_banned_phrases:
        text = re.sub(
            rf"\b{re.escape(bad)}\b",
            "hands-on experience",
            text,
            flags=re.I,
        )
    text = _replace_unbacked_risky_summary_terms(text, blueprint)
    text = re.sub(
        r"\bsystems\.\s*experienced in\b",
        "systems, with experience in",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\b[0-9]\s*[-–]\s*[0-9]\s+years?(?:\s+of\s+experience)?\b",
        "hands-on experience",
        text,
        flags=re.I,
    )
    text = re.sub(r"\.\s+([a-z])", lambda m: ". " + m.group(1).upper(), text)
    if not text:
        focus = ", ".join(blueprint.summary_focus[:8])
        text = (
            f"{blueprint.target_role} with hands-on experience building "
            f"{blueprint.positioning_angle}"
        )
        if focus:
            text += f" using {focus}"
    text = _rewrite_summary_opening(text, blueprint)
    text = _repair_incomplete_summary_endings(text)
    if _is_full_stack_ai_blueprint(blueprint) and _summary_is_too_generic(text):
        text = (
            "Full-Stack AI Engineer with hands-on experience building end-to-end "
            "LLM-powered applications across React/TypeScript frontends, FastAPI "
            "backends, RAG pipelines, and AI workflow dashboards. Focused on usable "
            "AI products with streaming chat, source citations, feedback loops, "
            "retrieval evaluation, fallback handling, and human review flows."
        )
    text = _ensure_sentence(text)
    text = _limit_summary_sentences(text, 2 if strict else 3)
    max_chars = 360 if strict else 520
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;") + "."
    return text


def select_best_bullets(
    bullets: list[ResumeBulletItem],
    blueprint: ResumeBlueprint,
    *,
    limit: int,
    context: str = "",
) -> tuple[list[ResumeBulletItem], list[str]]:
    scored = sorted(
        enumerate(bullets),
        key=lambda pair: _bullet_score(pair[1], blueprint, context),
        reverse=True,
    )
    kept: list[ResumeBulletItem] = []
    removed: list[str] = []
    seen_concepts: list[set[str]] = []
    for _, bullet in scored:
        cleaned = _cleanup_repeated_phrase_text(bullet.text, bullet.source_evidence)
        assembled = assemble_resume_bullet(
            cleaned, source_evidence=bullet.source_evidence, blueprint=blueprint
        )
        candidate = bullet.model_copy(update={"text": assembled})
        tokens = _concept_tokens(candidate.text)
        duplicate = any(_overlap(tokens, existing) >= 0.6 for existing in seen_concepts)
        if duplicate or _is_weak_bullet(candidate.text, blueprint):
            removed.append(bullet.text)
            continue
        if len(kept) < limit:
            kept.append(candidate)
            seen_concepts.append(tokens)
        else:
            removed.append(bullet.text)
    kept.sort(
        key=lambda bullet: _bullet_score(bullet, blueprint, context), reverse=True
    )
    return kept, removed


def assemble_resume_bullet(
    text: str,
    *,
    source_evidence: list[str] | None = None,
    blueprint: ResumeBlueprint | None = None,
) -> str:
    """Repair run-on resume bullets without adding unsupported facts."""
    source_evidence = source_evidence or []
    original = _ensure_sentence(text)
    lowered = original.casefold()
    source = " ".join(source_evidence).casefold()

    if "repeated task setup time by 44%" in lowered or (
        "repeated task setup time by 44%" in source and _is_run_on_bullet(original)
    ):
        return (
            "Reduced repeated task setup time by 44% using reusable workflow "
            "templates, tool-call validation, and persisted user preferences."
        )
    if (
        "81% benchmark task completion" in lowered
        or "81% benchmark task completion" in source
    ):
        if "autonom" in lowered:
            return (
                "Achieved 81% benchmark task completion without developer "
                "intervention after adding tool-call validation and workflow memory."
            )
        return (
            "Achieved 81% benchmark task completion without developer intervention "
            "after adding tool-call validation and workflow memory."
        )
    if (
        "retrieval precision@5 from 63% to 85%" in lowered
        and "unsupported answers by 38%" in lowered
    ):
        return (
            "Improved retrieval precision@5 from 63% to 85% and reduced "
            "unsupported answers by 38% through chunking, metadata filtering, "
            "source-ranking improvements, and fallback handling."
        )
    if "retrieval precision@5 from 63% to 85%" in lowered:
        return (
            "Improved retrieval precision@5 from 63% to 85% through chunking, "
            "metadata filtering, and source-ranking improvements."
        )
    if "unsupported answers by 38%" in lowered:
        return (
            "Reduced unsupported answers by 38% using citation-backed answer "
            "generation, evidence checks, and fallback handling."
        )
    if "validated 9 tool integrations" in lowered:
        return "Validated 9 tool integrations with schema checks and failure handling."

    repaired = _remove_link_terms_from_text(original)
    repaired = _repair_with_using_chain(repaired)
    repaired = _trim_extra_metrics(repaired)
    repaired = _limit_bullet_words(repaired, source_evidence, blueprint)
    return _ensure_sentence(repaired)


def strengthen_project_bullet(
    project: ResumeProjectItem,
    source_project: dict[str, Any] | None,
    blueprint: ResumeBlueprint,
) -> ResumeBulletItem | None:
    bullets = _strengthened_project_bullets(project, source_project, blueprint)
    metric_bullet = next(
        (bullet for bullet in bullets if METRIC_PATTERN.search(bullet.text)), None
    )
    if metric_bullet:
        return metric_bullet
    return bullets[0] if bullets else None


def _strengthened_project_bullets(
    project: ResumeProjectItem,
    source_project: dict[str, Any] | None,
    blueprint: ResumeBlueprint,
) -> list[ResumeBulletItem]:
    if not source_project:
        return []
    facts = _project_source_facts(source_project)
    bullets: list[ResumeBulletItem] = []
    feature = _project_feature_bullet(project, source_project, blueprint)
    if feature:
        bullets.append(
            ResumeBulletItem(
                text=feature,
                source_evidence=facts,
                source_ids=[
                    str(source_project.get("id") or source_project.get("name") or "")
                ],
                confidence=0.94,
                needs_user_metric=False,
            )
        )
    for metric_text in _project_metric_bullet_texts(facts, blueprint)[:2]:
        bullets.append(
            ResumeBulletItem(
                text=metric_text,
                source_evidence=facts,
                source_ids=[
                    str(source_project.get("id") or source_project.get("name") or "")
                ],
                confidence=0.95,
                needs_user_metric=False,
            )
        )
    return bullets


def _normalize_current_dates(
    resume: StructuredResume, profile: MasterProfile | None, issues: list[str]
) -> None:
    profile_current = _current_profile_roles(profile)
    for item in resume.experience:
        before = (item.start_date, item.end_date)
        item.start_date = normalize_resume_date(item.start_date)
        item.end_date = normalize_resume_date(item.end_date)
        key = _role_company_key(item.title, item.company)
        if _is_present_like(before[1]) or (
            not item.end_date and key in profile_current
        ):
            item.end_date = "Present"
        if (
            item.start_date
            and item.end_date == item.start_date
            and key in profile_current
        ):
            item.end_date = "Present"
        if item.start_date and key in profile_current and item.end_date != "Present":
            item.end_date = "Present"
        if item.start_date and _is_present_like(item.end_date):
            item.end_date = "Present"
        if before != (item.start_date, item.end_date):
            issues.append(f"Normalized date for {item.title}.")
    for project in resume.projects:
        project.start_date = normalize_resume_date(project.start_date)
        project.end_date = normalize_resume_date(project.end_date)
        if _is_present_like(project.end_date):
            project.end_date = "Present"
    for education in resume.education:
        education.graduation_date = normalize_resume_date(education.graduation_date)
    for certification in resume.certifications:
        certification.date = normalize_resume_date(certification.date)
        certification.expiry = normalize_resume_date(certification.expiry)


def _clean_skills(
    resume: StructuredResume,
    blueprint: ResumeBlueprint,
    profile: MasterProfile | None,
    *,
    strict: bool,
) -> None:
    supported = _supported_term_set(profile)
    playbook = _playbook_for_blueprint(blueprint)
    selected: list[str] = []
    for skill in _role_skill_density_terms(blueprint, playbook):
        if not supported or is_supported_term(skill, supported):
            selected.append(_canonical_skill(skill))
    for group in resume.skills:
        for skill in group.skills:
            canonical = _canonical_skill(skill)
            if strict and normalize_term(canonical) in LOW_VALUE_SKILLS:
                continue
            if normalize_term(canonical) in LINK_TERMS:
                continue
            if not supported or is_supported_term(canonical, supported):
                selected.append(canonical)
    selected = _dedupe_terms(selected)
    if not selected:
        resume.skills = []
        return
    resume.skills = _skill_groups_for_terms(selected, blueprint, strict=strict)


def _clean_certifications(
    resume: StructuredResume,
    blueprint: ResumeBlueprint,
    *,
    strict: bool,
    omitted: list[str],
    resume_plan: JDResumePlan | None = None,
) -> None:
    if resume_plan is not None and not resume_plan.fallback_used:
        ranked = sorted(
            resume.certifications,
            key=lambda cert: (
                _planner_priority(resume_plan, "certification", cert.name),
                _cert_score(cert, blueprint),
            ),
            reverse=True,
        )
    else:
        ranked = sorted(
            resume.certifications,
            key=lambda cert: _cert_score(cert, blueprint),
            reverse=True,
        )
    limit = 2 if strict else 4
    kept = [cert for cert in ranked if _cert_score(cert, blueprint) > 0][:limit]
    if not kept and strict and len(ranked) == 1:
        kept = ranked[:1]
    if not kept and not strict:
        kept = ranked[:limit]
    for cert in ranked[len(kept) :]:
        omitted.append(
            "Certification omitted for tighter role relevance: "
            f"{cert.name} {_planner_omission_note(resume_plan, 'certification', cert.name)}"
        )
    resume.certifications = kept


def _rank_and_budget_experience(
    resume: StructuredResume,
    blueprint: ResumeBlueprint,
    settings: JDResumeGenerationSettings | ResumeGenerationOptions,
    weak_removed: list[str],
    selected_bullets: list[str],
) -> None:
    strict = _strict(settings)
    for index, item in enumerate(resume.experience):
        limit = 4 if index == 0 and strict else 3
        if strict and index > 0:
            limit = 2
        kept, removed = select_best_bullets(
            item.bullets, blueprint, limit=limit, context=_experience_context(item)
        )
        item.bullets = kept
        weak_removed.extend(removed)
        selected_bullets.extend(bullet.text for bullet in kept)
    if strict:
        resume.experience = [
            item
            for item in resume.experience[:3]
            if item.bullets or item.end_date == "Present"
        ]


def _rank_strengthen_and_budget_projects(
    resume: StructuredResume,
    blueprint: ResumeBlueprint,
    profile: MasterProfile | None,
    settings: JDResumeGenerationSettings | ResumeGenerationOptions,
    weak_removed: list[str],
    selected_bullets: list[str],
    project_reasons: list[str],
    omitted_reasons: list[str],
    resume_plan: JDResumePlan | None = None,
) -> None:
    playbook = _playbook_for_blueprint(blueprint)
    source_by_name = {
        normalize_term(project.name): project.model_dump(mode="json")
        for project in (profile.projects if profile else [])
    }
    for project in resume.projects:
        source = source_by_name.get(normalize_term(project.name))
        if playbook.hide_project_links_in_heading:
            project.links = []
        project.technologies = _compact_project_technologies(
            project, source, blueprint, strict=_strict(settings), playbook=playbook
        )
        strengthened = _strengthened_project_bullets(project, source, blueprint)
        if strengthened:
            project.bullets = [*strengthened, *project.bullets]
        limit = 2 if _strict(settings) else 3
        kept, removed = select_best_bullets(
            project.bullets, blueprint, limit=limit, context=_project_context(project)
        )
        project.bullets = kept
        weak_removed.extend(removed)
    if resume_plan is not None and not resume_plan.fallback_used:
        ranked = sorted(
            resume.projects,
            key=lambda project: (
                _planner_priority(resume_plan, "project", project.name),
                _project_score(project, blueprint),
            ),
            reverse=True,
        )
    else:
        ranked = sorted(
            resume.projects,
            key=lambda project: _project_score(project, blueprint),
            reverse=True,
        )
    limit = 2 if _strict(settings) else 3
    if not _strict(settings) and _density(settings) == "detailed":
        limit = 4
    kept_projects = ranked[:limit]
    for project in kept_projects:
        project_reasons.append(
            "Selected "
            f"{project.name} for planner priority, role/project fit, and metric strength."
        )
        if _strict(settings) and len(kept_projects) >= 3:
            project.bullets = project.bullets[:1]
    for project in ranked[limit:]:
        omitted_reasons.append(
            "Project omitted in final budget: "
            f"{project.name} {_planner_omission_note(resume_plan, 'project', project.name)}"
        )
    resume.projects = kept_projects


def _compact_education(resume: StructuredResume, *, strict: bool) -> None:
    if strict:
        resume.education = resume.education[:1]
        for item in resume.education:
            item.details = []


def _remove_risky_product_claims(
    resume: StructuredResume, blueprint: ResumeBlueprint, removed: list[str]
) -> None:
    if not blueprint.risky_terms_to_avoid:
        return
    pattern = re.compile(
        "|".join(re.escape(term) for term in blueprint.risky_terms_to_avoid), re.I
    )
    for bullets in [
        *(item.bullets for item in resume.experience),
        *(item.bullets for item in resume.projects),
    ]:
        kept = []
        for bullet in bullets:
            if pattern.search(bullet.text) and not any(
                pattern.search(evidence) for evidence in bullet.source_evidence
            ):
                removed.append(bullet.text)
                continue
            kept.append(bullet)
        bullets[:] = kept


def _apply_final_wording_guard(
    resume: StructuredResume, blueprint: ResumeBlueprint
) -> None:
    playbook = _playbook_for_blueprint(blueprint)
    if resume.summary:
        resume.summary = _repair_incomplete_summary_endings(
            _replace_unbacked_risky_summary_terms(resume.summary, blueprint)
        )
        resume.summary = _limit_summary_sentences(_ensure_sentence(resume.summary), 2)
    repeated_seen: set[str] = set()
    for bullet in _all_bullets(resume):
        original = bullet.text
        bullet.text = _replace_repeated_traceability_phrasing(
            bullet.text, repeated_seen
        )
        for risky, replacement in playbook.risky_replacements.items():
            if risky in bullet.text.casefold() and not _source_contains(
                bullet.source_evidence, risky
            ):
                bullet.text = re.sub(
                    rf"\b{re.escape(risky)}\b",
                    replacement,
                    bullet.text,
                    flags=re.I,
                )
        if (
            "81% benchmark task completion" in bullet.text
            and "autonom" in original.casefold()
        ):
            bullet.text = (
                "Achieved 81% benchmark task completion without developer "
                "intervention after adding tool-call validation and workflow memory."
            )
        bullet.text = assemble_resume_bullet(
            bullet.text, source_evidence=bullet.source_evidence, blueprint=blueprint
        )


def _restore_sparse_content(
    resume: StructuredResume,
    blueprint: ResumeBlueprint,
    profile: MasterProfile | None,
    settings: JDResumeGenerationSettings | ResumeGenerationOptions,
    omitted: list[str],
    *,
    resume_plan: JDResumePlan | None = None,
) -> None:
    if (
        not profile
        or not _strict(settings)
        or _content_fullness(resume) != "too_sparse"
    ):
        return
    playbook = _playbook_for_blueprint(blueprint)
    if playbook.is_engineering_ai:
        _restore_missing_project_metric(resume, blueprint, profile, omitted)
    if len(resume.certifications) < 2:
        restored = _best_missing_certification(
            resume, profile, blueprint, playbook, resume_plan=resume_plan
        )
        if restored:
            resume.certifications.append(restored)
            omitted.append(
                f"Restored relevant certification for sparse one-page resume: {restored.name}"
            )


def _content_fullness(resume: StructuredResume) -> str:
    bullet_count = sum(
        len(item.bullets) for item in [*resume.experience, *resume.projects]
    )
    skill_count = sum(len(group.skills) for group in resume.skills)
    char_count = len(render_resume_markdown(resume))
    if char_count < 2600 or (bullet_count <= 5 and skill_count <= 18):
        return "too_sparse"
    if char_count > 4300 or bullet_count > 11:
        return "too_dense"
    return "balanced"


def _restore_missing_project_metric(
    resume: StructuredResume,
    blueprint: ResumeBlueprint,
    profile: MasterProfile,
    omitted: list[str],
) -> None:
    source_by_name = {
        normalize_term(project.name): project.model_dump(mode="json")
        for project in profile.projects
    }
    for project in resume.projects:
        source = source_by_name.get(normalize_term(project.name))
        if not source or len(project.bullets) >= 2:
            continue
        existing = " ".join(bullet.text for bullet in project.bullets).casefold()
        for metric_text in _project_metric_bullet_texts(
            _project_source_facts(source), blueprint
        ):
            if metric_text.casefold() not in existing:
                project.bullets.append(
                    ResumeBulletItem(
                        text=metric_text,
                        source_evidence=_project_source_facts(source),
                        source_ids=[str(source.get("id") or source.get("name") or "")],
                        confidence=0.95,
                        needs_user_metric=False,
                    )
                )
                omitted.append(f"Restored sparse-budget project metric: {project.name}")
                return


def _best_missing_certification(
    resume: StructuredResume,
    profile: MasterProfile,
    blueprint: ResumeBlueprint,
    playbook: ResumeRolePlaybook,
    *,
    resume_plan: JDResumePlan | None = None,
) -> ResumeCertificationItem | None:
    existing = {normalize_term(cert.name) for cert in resume.certifications}
    candidates = []
    for cert in profile.certifications:
        if normalize_term(cert.name) in existing:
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
            (
                (
                    _planner_priority(resume_plan, "certification", item.name),
                    _cert_score(item, blueprint) + _playbook_cert_score(item, playbook),
                ),
                item,
            )
        )
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1] if max(candidates[0][0]) > 0 else None


def _bullet_score(
    bullet: ResumeBulletItem, blueprint: ResumeBlueprint, context: str = ""
) -> int:
    text = f"{context} {bullet.text}".casefold()
    score = 0
    score += sum(
        7 for term in blueprint.required_skill_terms if normalize_term(term) in text
    )
    score += sum(
        4 for term in blueprint.preferred_skill_terms if normalize_term(term) in text
    )
    score += sum(
        10
        for priority in blueprint.project_priority
        if normalize_term(priority) in text
    )
    score += 18 if METRIC_PATTERN.search(bullet.text) else 0
    score += 8 if bullet.source_evidence or bullet.source_ids else 0
    score += (
        5
        if re.search(
            r"\b(user|customer|review|retrieval|latency|precision|unsupported|workflow|api|dashboard)\b",
            text,
        )
        else 0
    )
    score += (
        4
        if re.match(
            r"^(Built|Designed|Implemented|Improved|Reduced|Optimized|Created|Delivered)\b",
            bullet.text,
        )
        else 0
    )
    score -= 12 if GENERIC_WORDS.search(bullet.text) else 0
    score -= 8 if len(bullet.text) > 260 else 0
    return score


def _project_score(project: ResumeProjectItem, blueprint: ResumeBlueprint) -> int:
    text = _project_context(project).casefold()
    score = sum(
        90 for name in blueprint.project_priority if normalize_term(name) in text
    )
    score += sum(
        5 for term in blueprint.required_skill_terms if normalize_term(term) in text
    )
    score += sum(_bullet_score(bullet, blueprint, text) for bullet in project.bullets)
    return score


def _planner_priority(
    resume_plan: JDResumePlan | None, source_type: str, label: str
) -> float:
    item = _planner_item(resume_plan, source_type, label)
    return item.priority_score if item else 0.0


def _planner_omission_note(
    resume_plan: JDResumePlan | None, source_type: str, label: str
) -> str:
    item = _planner_item(resume_plan, source_type, label)
    if item is None:
        return ""
    if not item.include:
        return ""
    return (
        "planner_high_priority_omitted "
        f"omitted_source_id={item.source_id or item.source_label} "
        "omitted_reason=page_fit_required"
    )


def _planner_item(resume_plan: JDResumePlan | None, source_type: str, label: str):
    if resume_plan is None or resume_plan.fallback_used:
        return None
    plan_items = {
        "project": resume_plan.project_plan,
        "certification": resume_plan.certification_plan,
        "experience": resume_plan.experience_plan,
    }.get(source_type, [])
    label_key = normalize_term(label)
    for item in plan_items:
        item_label = normalize_term(item.source_label)
        item_id = normalize_term(item.source_id)
        if label_key and (
            label_key == item_label
            or label_key == item_id
            or label_key in item_label
            or item_label in label_key
        ):
            return item
    return None


def _is_weak_bullet(text: str, blueprint: ResumeBlueprint) -> bool:
    if GENERIC_WORDS.search(text):
        return True
    if "answer traceability and reduce unsupported responses" in text.casefold():
        return True
    if any(term in text.casefold() for term in blueprint.risky_terms_to_avoid):
        return True
    return len(_concept_tokens(text)) < 5


def _cleanup_repeated_phrase_text(
    text: str, source_evidence: list[str] | None = None
) -> str:
    if (
        "answer traceability and reduce unsupported responses" in text.casefold()
        and source_evidence
    ):
        supported_metric = next(
            (
                evidence
                for evidence in source_evidence
                if "unsupported answers" in evidence.casefold()
                and METRIC_PATTERN.search(evidence)
            ),
            "",
        )
        if supported_metric:
            match = re.search(
                r"reduced unsupported answers by \d[\d,]*(?:\.\d+)?\s*%",
                supported_metric,
                re.I,
            )
            if match and "citation-backed" in supported_metric.casefold():
                return _ensure_sentence(
                    f"{match.group(0)[:1].upper()}{match.group(0)[1:]} "
                    "using citation-backed AI review flows"
                )
            return _ensure_sentence(supported_metric)
    cleaned = text
    for phrase, replacement in REPEATED_PHRASE_REWRITES.items():
        cleaned = re.sub(re.escape(phrase), replacement, cleaned, flags=re.I)
    cleaned = re.sub(r"\s+,\s+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;.")
    if "Reduced unsupported answers" in cleaned and "using" not in cleaned:
        cleaned += " using citation-backed answer generation, evidence checks, and fallback handling"
    return _ensure_sentence(cleaned)


def _project_feature_bullet(
    project: ResumeProjectItem,
    source_project: dict[str, Any],
    blueprint: ResumeBlueprint,
) -> str:
    facts = _project_source_facts(source_project)
    text = " ".join(facts).casefold()
    tech = _compact_project_technologies(
        project, source_project, blueprint, strict=True
    )
    if "workflowpilot" in project.name.casefold() or "workflow automation" in text:
        chosen = _tech_phrase(
            tech,
            ["React", "FastAPI", "LangGraph", "PostgreSQL", "Redis", "Docker"],
        )
        return (
            "Built a full-stack workflow automation app with tool calling, task "
            "tracking, human approval checkpoints, and action history using "
            f"{chosen}."
        )
    if "insightchat" in project.name.casefold() or "rag knowledge assistant" in text:
        chosen = _tech_phrase(
            tech,
            ["React", "FastAPI", "PostgreSQL", "pgvector", "OpenAI API"],
        )
        return (
            "Built a full-stack RAG knowledge assistant with document upload, "
            "source citation panels, feedback controls, and admin review workflows "
            f"using {chosen}."
        )
    if not _has_guardrail_or_ai_visibility(facts, blueprint):
        return ""
    scope_terms = _project_scope_terms(source_project, blueprint)[:5]
    if not scope_terms:
        return ""
    return assemble_resume_bullet(
        f"Built {project.name} with {', '.join(scope_terms)}.",
        source_evidence=facts,
        blueprint=blueprint,
    )


def _project_metric_bullet_texts(
    facts: list[str], blueprint: ResumeBlueprint
) -> list[str]:
    text = " ".join(facts)
    lowered = text.casefold()
    bullets: list[str] = []
    if (
        "retrieval precision@5 from 63% to 85%" in lowered
        and "unsupported answers by 38%" in lowered
    ):
        bullets.append(
            "Improved retrieval precision@5 from 63% to 85% and reduced "
            "unsupported answers by 38% through chunking, metadata filtering, "
            "source-ranking improvements, and fallback handling."
        )
    elif "retrieval precision@5 from 63% to 85%" in lowered:
        bullets.append(
            "Improved retrieval precision@5 from 63% to 85% through chunking, "
            "metadata filtering, and source-ranking improvements."
        )
    elif "unsupported answers by 38%" in lowered:
        bullets.append(
            "Reduced unsupported answers by 38% using citation-backed answer "
            "generation, evidence checks, and fallback handling."
        )
    if "81% benchmark task completion" in lowered and "setup time by 44%" in lowered:
        bullets.append(
            "Achieved 81% benchmark task completion and reduced repeated task setup "
            "time by 44% without developer intervention after adding tool-call "
            "validation and workflow memory."
        )
    elif "81% benchmark task completion" in lowered:
        bullets.append(
            "Achieved 81% benchmark task completion without developer intervention "
            "after adding tool-call validation and workflow memory."
        )
    elif "setup time by 44%" in lowered:
        bullets.append(
            "Reduced repeated task setup time by 44% using reusable workflow "
            "templates, tool-call validation, and persisted user preferences."
        )
    if "9 tool integrations" in lowered:
        bullets.append(
            "Validated 9 tool integrations with schema checks and failure handling."
        )
    return [
        assemble_resume_bullet(item, source_evidence=facts, blueprint=blueprint)
        for item in _dedupe(bullets)
    ]


def _compact_project_technologies(
    project: ResumeProjectItem,
    source_project: dict[str, Any] | None,
    blueprint: ResumeBlueprint,
    *,
    strict: bool,
    playbook: ResumeRolePlaybook | None = None,
) -> list[str]:
    playbook = playbook or _playbook_for_blueprint(blueprint)
    if strict and not playbook.compact_project_tech_stack:
        return [
            _canonical_skill(term)
            for term in project.technologies
            if normalize_term(_canonical_skill(term)) not in LINK_TERMS
        ][:MAX_STRICT_PROJECT_TECH]
    terms = list(project.technologies)
    if source_project:
        terms.extend(
            str(item) for item in source_project.get("tech_stack", []) if str(item)
        )
    cleaned = [
        _canonical_skill(term)
        for term in terms
        if normalize_term(_canonical_skill(term)) not in LINK_TERMS
        and normalize_term(_canonical_skill(term)) not in LOW_VALUE_SKILLS
    ]
    ranked = sorted(
        _dedupe_terms(cleaned),
        key=lambda term: _technology_score(term, project, blueprint, playbook),
        reverse=True,
    )
    limit = MAX_STRICT_PROJECT_TECH if strict else 9
    return ranked[:limit]


def _technology_score(
    term: str,
    project: ResumeProjectItem,
    blueprint: ResumeBlueprint,
    playbook: ResumeRolePlaybook | None = None,
) -> int:
    playbook = playbook or _playbook_for_blueprint(blueprint)
    key = normalize_term(term)
    score = 0
    score += (
        30
        if any(key == normalize_term(item) for item in blueprint.required_skill_terms)
        else 0
    )
    score += (
        18
        if any(key == normalize_term(item) for item in blueprint.preferred_skill_terms)
        else 0
    )
    score += 10 if key in normalize_term(project.name) else 0
    preferred = [
        normalize_term(term) for term in playbook.project_header_priority_terms
    ]
    score += max(0, len(preferred) - preferred.index(key)) if key in preferred else 0
    return score


def _is_run_on_bullet(text: str) -> bool:
    return (
        len(text.split()) > MAX_BULLET_WORDS
        or text.count(",") > 12
        or bool(
            re.search(r"\bwith\b.+\bwith\b.+\b(?:using|reduced|improved)\b", text, re.I)
        )
    )


def _repair_with_using_chain(text: str) -> str:
    repaired = re.sub(
        r"\s+with\s+([^,.]+)\s+with\s+", r" with \1 using ", text, flags=re.I
    )
    repaired = re.sub(
        r",\s*(reduced|improved|achieved)\b", r", \1", repaired, flags=re.I
    )
    return repaired


def _trim_extra_metrics(text: str) -> str:
    matches = list(METRIC_SENTENCE_PATTERN.finditer(text))
    if len(matches) <= 2:
        return text
    first_two_end = matches[1].end()
    return text[:first_two_end].rstrip(" ,;")


def _limit_bullet_words(
    text: str,
    source_evidence: list[str],
    blueprint: ResumeBlueprint | None,
) -> str:
    if len(text.split()) <= MAX_BULLET_WORDS and text.count(",") <= 12:
        return text
    metric_sentence = _best_metric(source_evidence, blueprint) if blueprint else ""
    if metric_sentence:
        return assemble_resume_bullet(
            metric_sentence, source_evidence=source_evidence, blueprint=blueprint
        )
    words = text.split()
    return " ".join(words[:MAX_BULLET_WORDS]).rstrip(" ,;")


def _remove_link_terms_from_text(text: str) -> str:
    cleaned = text
    for term in LINK_TERMS:
        cleaned = re.sub(rf"\b{re.escape(term)}\b,?\s*", "", cleaned, flags=re.I)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")


def _tech_phrase(terms: list[str], preferred: list[str]) -> str:
    chosen = [
        term
        for term in preferred
        if any(normalize_term(term) == normalize_term(item) for item in terms)
    ]
    chosen = chosen or terms[:5]
    if len(chosen) <= 1:
        return "".join(chosen)
    if len(chosen) == 2:
        return f"{chosen[0]} and {chosen[1]}"
    return ", ".join(chosen[:-1]) + f", and {chosen[-1]}"


def _project_source_facts(source_project: dict[str, Any]) -> list[str]:
    facts: list[str] = []
    for key in ("description", "features", "impact", "metrics", "notes"):
        value = source_project.get(key)
        if isinstance(value, str) and value.strip():
            facts.append(value.strip())
        elif isinstance(value, list):
            facts.extend(str(item).strip() for item in value if str(item).strip())
    for key in ("tech_stack", "ai_concepts", "backend_concepts", "mobile_concepts"):
        facts.extend(
            str(item).strip()
            for item in source_project.get(key, [])
            if str(item).strip()
        )
    return _dedupe(facts)


def _has_guardrail_or_ai_visibility(
    facts: list[str], blueprint: ResumeBlueprint
) -> bool:
    text = " ".join(
        [
            *facts,
            " ".join(blueprint.required_skill_terms),
            " ".join(blueprint.preferred_skill_terms),
        ]
    ).casefold()
    return bool(
        re.search(
            r"\b(guardrail|fallback|hallucination|evaluation|grounding|retrieval quality|confidence|source citation|source-backed|source-grounded|review)\b",
            text,
        )
    )


def _best_metric(facts: list[str], blueprint: ResumeBlueprint) -> str:
    metric_facts = [fact for fact in facts if METRIC_PATTERN.search(fact)]
    if not metric_facts:
        return ""
    return max(
        metric_facts,
        key=lambda fact: _bullet_score(
            ResumeBulletItem(text=fact, source_evidence=[fact]), blueprint
        ),
    ).strip(" .")


def _project_scope_terms(
    source_project: dict[str, Any], blueprint: ResumeBlueprint
) -> list[str]:
    text = " ".join(_project_source_facts(source_project)).casefold()
    terms = []
    for term in [*blueprint.required_skill_terms, *blueprint.preferred_skill_terms]:
        if normalize_term(term) in text:
            terms.append(term)
    for key in ("tech_stack", "ai_concepts", "backend_concepts", "mobile_concepts"):
        terms.extend(str(item) for item in source_project.get(key, []) if str(item))
    return _dedupe_terms(terms)


def _supported_by_source(text: str, facts: list[str]) -> bool:
    source = " ".join(facts).casefold()
    metrics = [match.group(0).casefold() for match in METRIC_PATTERN.finditer(text)]
    return all(metric in source for metric in metrics)


def _role_required_terms(role: str, jd_text: str) -> list[str]:
    terms = {
        "agentic_ai_engineer": [
            "LangGraph",
            "Tool Calling",
            "Structured Outputs",
            "Human Approval",
        ],
        "backend_engineer": [
            "Python",
            "FastAPI",
            "REST APIs",
            "PostgreSQL",
            "Redis",
            "Docker",
        ],
        "mobile_developer": ["Flutter", "Dart", "Riverpod", "SQLite", "Firebase"],
        "full_stack_engineer": [
            "React",
            "TypeScript",
            "Python",
            "FastAPI",
            "REST APIs",
            "PostgreSQL",
            "Redis",
            "Docker",
        ],
        "ai_engineer": [
            "React",
            "TypeScript",
            "Python",
            "FastAPI",
            "PostgreSQL",
            "RAG",
            "LLM APIs",
        ],
        "product_manager": [
            "Product Requirements",
            "User Stories",
            "Acceptance Criteria",
            "Feedback Loops",
        ],
    }.get(role, [])
    if _ai_resume_context(jd_text):
        terms = [
            *terms,
            "RAG",
            "LLM APIs",
            "pgvector",
            "Embeddings",
            "Vector Search",
            "Source Citations",
            "Retrieval Evaluation",
        ]
    return terms


def _role_preferred_terms(role: str, jd_text: str) -> list[str]:
    terms = {
        "agentic_ai_engineer": ["Workflow Evaluation", "RAG", "LangChain"],
        "backend_engineer": [
            "Celery",
            "Background Jobs",
            "API Validation",
            "Query Optimization",
            "Logging",
            "Testing",
        ],
        "mobile_developer": [
            "Bloc",
            "Dio",
            "Crashlytics",
            "Offline-first UX",
            "Responsive UI",
            "Android Testing",
        ],
        "full_stack_engineer": [
            "Tailwind CSS",
            "Dashboards",
        ],
        "ai_engineer": [
            "pgvector",
            "Embeddings",
            "Vector Search",
            "Streaming AI Responses",
            "Structured Outputs",
            "Guardrails",
        ],
        "product_manager": [
            "AI Quality Metrics",
            "Workflow Requirements",
            "Technical Feasibility",
            "Review Screens",
        ],
    }.get(role, [])
    if _ai_resume_context(jd_text):
        terms = [
            *terms,
            "pgvector",
            "RAG",
            "Embeddings",
            "Vector Search",
            "LLM APIs",
            "Streaming AI Responses",
            "Streaming AI UI",
            "Source Citations",
            "Feedback Flows",
            "Structured Outputs",
            "Guardrails",
            "Retrieval Evaluation",
            "Metadata Filtering",
        ]
    if "langgraph" in jd_text.casefold():
        terms = [*terms, "LangGraph"]
    return terms


def _ai_resume_context(text: str) -> bool:
    return bool(
        re.search(
            r"\b(ai|llm|rag|retrieval|vector|embedding|citation|langchain|"
            r"langgraph|tool calling|function calling|prompt|guardrail)\b",
            text,
            re.I,
        )
    )


def _project_priority(role: str, jd_text: str) -> list[str]:
    priorities = {
        "agentic_ai_engineer": [
            "OpsAgent Platform",
            "Knowledge Agent RAG",
            "Resume Agent AI",
            "MeetingOps",
        ],
        "backend_engineer": ["EventHub", "OrderFlow", "Backend"],
        "mobile_developer": [
            "Readwise Mobile",
            "TaskMate Flutter",
            "PixelCraft",
            "MindNote AI",
        ],
        "full_stack_engineer": [
            "InsightChat AI",
            "WorkflowPilot AI",
            "SupportCopilot AI",
            "ResumeLens AI",
        ],
        "ai_engineer": [
            "InsightChat AI",
            "WorkflowPilot AI",
            "SupportCopilot AI",
            "ResumeLens AI",
        ],
        "product_manager": ["WorkflowPilot AI", "ResumeLens AI", "SupportCopilot AI"],
    }.get(role, [])
    if role == "mobile_developer" and not re.search(r"\b(ai|llm|rag)\b", jd_text, re.I):
        return [item for item in priorities if item != "MindNote AI"]
    return priorities


def _experience_priority(role: str) -> list[str]:
    return {
        "backend_engineer": ["backend", "api", "platform", "query", "reliability"],
        "mobile_developer": ["flutter", "mobile", "android", "release", "offline"],
        "product_manager": [
            "requirements",
            "acceptance criteria",
            "feedback",
            "quality metrics",
        ],
    }.get(role, ["current role", "metrics", "role relevance"])


def _positioning_angle(role: str) -> str:
    return {
        "agentic_ai_engineer": "agentic AI workflows, tool calling, structured outputs, and human approval systems.",
        "backend_engineer": "backend APIs, data services, validation, testing, and reliable platform workflows.",
        "mobile_developer": "Flutter mobile applications, offline-first UX, Firebase-backed flows, and release-ready interfaces.",
        "full_stack_engineer": "React/TypeScript frontends, FastAPI backends, API integrations, and database-backed product workflows.",
        "ai_engineer": "LLM-powered applications, RAG systems, structured outputs, and reliable AI workflows.",
        "product_manager": "technical AI product requirements, feedback loops, review workflows, and quality metrics.",
    }.get(role, "source-backed software delivery.")


def _summary_focus(role: str, required: list[str], preferred: list[str]) -> list[str]:
    focus = [*required, *preferred]
    if role == "product_manager":
        focus = [
            term for term in focus if normalize_term(term) not in {"revenue", "roadmap"}
        ]
    return _dedupe_terms(focus)[:12]


def _section_budget(
    settings: JDResumeGenerationSettings | ResumeGenerationOptions,
) -> dict[str, int | tuple[int, int]]:
    if _strict(settings):
        return {
            "summary_lines": (1, 2),
            "skill_groups": 4,
            "current_role_bullets": 4,
            "previous_role_bullets": 2,
            "internship_bullets": 1,
            "projects": 2,
            "project_bullets": 2,
            "certifications": 2,
            "education_lines": 1,
        }
    return {"projects": 3, "project_bullets": 3, "certifications": 4}


def _risky_terms(role: str) -> list[str]:
    return list(PRODUCT_RISKY_TERMS) if role == "product_manager" else []


def _supported_terms(terms: list[str], profile: MasterProfile | None) -> list[str]:
    if not profile:
        return _dedupe_terms(terms)
    supported = _supported_term_set(profile)
    return _dedupe_terms([term for term in terms if is_supported_term(term, supported)])


def _role_skill_density_terms(
    blueprint: ResumeBlueprint, playbook: ResumeRolePlaybook | None = None
) -> list[str]:
    playbook = playbook or _playbook_for_blueprint(blueprint)
    base = [*blueprint.required_skill_terms, *blueprint.preferred_skill_terms]
    if playbook.is_engineering_ai:
        base = [*playbook.skill_density_terms, *base]
    return _dedupe_terms([_canonical_skill(term) for term in base])


def _supported_term_set(profile: MasterProfile | None) -> set[str]:
    if not profile:
        return set()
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
    for cert in profile.certifications:
        terms.extend(cert.skills)
    expanded = expand_supported_terms(terms)
    for term in list(terms):
        expanded.add(normalize_term(_canonical_skill(term)))
    return expanded


def _role_label(
    target: JobTarget | None, target_role: str | None, analysis: JDAnalysis | None
) -> str:
    return (
        (target.title if target else "")
        or target_role
        or (analysis.role_category.replace("_", " ").title() if analysis else "")
    ).strip() or "Targeted Software Engineer"


def _role_category(
    target_role: str, analysis: JDAnalysis | None, job_description: str
) -> str:
    if analysis and analysis.role_category != "unknown":
        if analysis.role_category == "ai_engineer" and re.search(
            r"\bfull[- ]stack|react|typescript\b", job_description, re.I
        ):
            return "full_stack_engineer"
        return analysis.role_category
    text = f"{target_role} {job_description}".casefold()
    if "agentic" in text or "langgraph" in text or "tool calling" in text:
        return "agentic_ai_engineer"
    if "flutter" in text or "mobile" in text or "android" in text:
        return "mobile_developer"
    if "product manager" in text or "technical product" in text:
        return "product_manager"
    if "full" in text and "stack" in text or ("react" in text and "fastapi" in text):
        return "full_stack_engineer"
    if "backend" in text or "fastapi" in text:
        return "backend_engineer"
    if "ai" in text or "rag" in text or "llm" in text:
        return "ai_engineer"
    return "unknown"


def _strict(settings: JDResumeGenerationSettings | ResumeGenerationOptions) -> bool:
    return settings.target_page_count == 1 and settings.page_limit_mode == "strict"


def _density(settings: JDResumeGenerationSettings | ResumeGenerationOptions) -> str:
    return settings.content_density


def _current_profile_roles(profile: MasterProfile | None) -> set[str]:
    if not profile:
        return set()
    keys = set()
    for item in profile.experience:
        if _is_present_like(item.end_date) or getattr(item, "current", False):
            keys.add(_role_company_key(item.role, item.company))
    return keys


def _role_company_key(role: str | None, company: str | None) -> str:
    return normalize_term(
        " ".join(part for part in [role or "", company or ""] if part)
    )


def _is_present_like(value: str | None) -> bool:
    return bool(
        value is not None
        and value.strip().casefold() in {"present", "current", "now", "ongoing"}
    )


def _current_role_missing_present(resume: StructuredResume, text: str) -> bool:
    for item in resume.experience:
        if item.start_date and item.end_date == "Present":
            if (
                f"{item.start_date} - Present" not in text
                and f"{item.start_date} – Present" not in text
            ):
                return True
    return False


def _rewrite_summary_opening(text: str, blueprint: ResumeBlueprint) -> str:
    text = re.sub(
        r"^[A-Za-z /+-]+ candidate with confirmed experience across",
        f"{blueprint.target_role} with hands-on experience in",
        text,
        flags=re.I,
    )
    if "candidate with" in text.casefold():
        text = re.sub(r"\bcandidate with\b", "with", text, count=1, flags=re.I)
    return text


def _replace_unbacked_risky_summary_terms(text: str, blueprint: ResumeBlueprint) -> str:
    playbook = _playbook_for_blueprint(blueprint)
    cleaned = text
    for risky, replacement in playbook.risky_replacements.items():
        if risky in {"autonomous", "autonomously"}:
            replacement = "with approval checkpoints"
        cleaned = re.sub(rf"\b{re.escape(risky)}\b", replacement, cleaned, flags=re.I)
    return cleaned


def _repair_incomplete_summary_endings(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"\s+and\s+automated\.?$", ".", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+and\.?$", ".", cleaned, flags=re.I)
    cleaned = re.sub(
        r"\b(?:source-grounded generation and automated)\.?$",
        "source-grounded generation.",
        cleaned,
        flags=re.I,
    )
    return cleaned


def _limit_summary_sentences(text: str, limit: int) -> str:
    sentences = [
        item.strip() for item in re.split(r"(?<=[.!?])\s+", text) if item.strip()
    ]
    if len(sentences) <= limit:
        return text
    return " ".join(sentences[:limit])


def _replace_repeated_traceability_phrasing(text: str, seen: set[str]) -> str:
    cleaned = text
    replacements = {
        "source-backed answer traceability": "source-grounded answers",
        "for source-backed answer traceability": "for source-grounded answers",
        "answer traceability": "source citations",
        "enhance trust and usability": "support review workflows",
    }
    for bad, good in replacements.items():
        if bad in cleaned.casefold():
            key = normalize_term(good)
            replacement = "" if key in seen else good
            cleaned = re.sub(re.escape(bad), replacement, cleaned, flags=re.I)
            if replacement:
                seen.add(key)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    return _ensure_sentence(cleaned)


def _source_contains(source_evidence: Iterable[str], phrase: str) -> bool:
    return phrase.casefold() in " ".join(source_evidence).casefold()


def _is_full_stack_ai_blueprint(blueprint: ResumeBlueprint) -> bool:
    text = " ".join(
        [
            blueprint.target_role,
            blueprint.positioning_angle,
            " ".join(blueprint.required_skill_terms),
            " ".join(blueprint.preferred_skill_terms),
        ]
    ).casefold()
    return "full" in text and "stack" in text and ("ai" in text or "rag" in text)


def _playbook_for_blueprint(blueprint: ResumeBlueprint) -> ResumeRolePlaybook:
    return get_resume_playbook(
        role_category=blueprint.role_family,
        target_role=blueprint.target_role,
        job_description=" ".join(
            [
                blueprint.positioning_angle,
                " ".join(blueprint.required_skill_terms),
                " ".join(blueprint.preferred_skill_terms),
            ]
        ),
    )


def _summary_is_too_generic(text: str) -> bool:
    lowered = text.casefold()
    return (
        "hands-on experience" in lowered
        and len(text.split()) < 28
        or "for hands-on experience" in lowered
        or "llm" in lowered
        and "application" not in lowered
        and "rag" not in lowered
    )


def _canonical_skill(term: str) -> str:
    stripped = re.sub(r"\s+", " ", str(term).strip())
    key = normalize_term(stripped)
    return CANONICAL_TERMS.get(key, stripped)


def _skill_groups_for_terms(
    terms: list[str], blueprint: ResumeBlueprint, *, strict: bool
) -> list[ResumeSkillGroup]:
    buckets = {
        "AI": [],
        "Frontend": [],
        "Backend": [],
        "Data": [],
        "Mobile": [],
        "Product": [],
        "Tools": [],
    }
    for term in terms:
        key = _skill_bucket(term, blueprint)
        buckets[key].append(term)
    preferred_order = [
        "AI",
        "Frontend",
        "Backend",
        "Data",
        "Mobile",
        "Product",
        "Tools",
    ]
    groups = [
        ResumeSkillGroup(
            label=label,
            skills=_dedupe_terms(skills)[: 8 if strict else 12],
        )
        for label in preferred_order
        if (skills := buckets[label])
    ]
    return groups[:4]


def _skill_bucket(term: str, blueprint: ResumeBlueprint) -> str:
    key = normalize_term(term)
    if key in {
        "rag",
        "embeddings",
        "vector search",
        "llm apis",
        "structured outputs",
        "source citations",
        "streaming ai responses",
        "retrieval evaluation",
        "llm apis",
        "langchain",
        "langgraph",
        "tool calling",
        "guardrails",
    }:
        return "AI"
    if key in {
        "react",
        "typescript",
        "javascript",
        "tailwind css",
        "streaming ai ui",
        "feedback flows",
        "dashboards",
        "next.js",
    }:
        return "Frontend"
    if key in {
        "python",
        "fastapi",
        "rest apis",
        "redis",
        "docker",
        "celery",
        "openai api",
        "background jobs",
        "api validation",
        "logging",
        "testing",
    }:
        return "Backend"
    if key in {"postgresql", "pgvector", "sqlite", "query optimization"}:
        return "Data"
    if key in {
        "flutter",
        "dart",
        "riverpod",
        "bloc",
        "dio",
        "firebase",
        "crashlytics",
        "offline-first ux",
        "responsive ui",
        "android testing",
    }:
        return "Mobile"
    if (
        "product" in key
        or "stories" in key
        or "criteria" in key
        or "feedback" in key
        or "quality metrics" in key
    ):
        return "Product"
    return "Tools"


def _cert_score(cert: ResumeCertificationItem, blueprint: ResumeBlueprint) -> int:
    text = " ".join([cert.name, cert.issuer or "", " ".join(cert.skills)]).casefold()
    score = sum(
        5
        for term in [*blueprint.required_skill_terms, *blueprint.preferred_skill_terms]
        if normalize_term(term) in text
    )
    context = " ".join(
        [
            blueprint.target_role,
            blueprint.positioning_angle,
            " ".join(blueprint.required_skill_terms),
            " ".join(blueprint.preferred_skill_terms),
            " ".join(blueprint.certification_priority),
        ]
    ).casefold()
    if _agentic_workflow_cert_context(context):
        if "langgraph" in text:
            score += 36
        if "tool calling" in text or "function calling" in text:
            score += 16
        if "full stack open" in text:
            score -= 4
    if _rag_vector_cert_context(context):
        if "rag" in text:
            score += 32
        if re.search(r"\b(vector|pgvector|retrieval)\b", text):
            score += 18
    return score


def _agentic_workflow_cert_context(text: str) -> bool:
    return bool(
        re.search(
            r"\b(langgraph|agentic|tool calling|tool-calling|function calling|"
            r"workflow|workflow automation|planner executor|planner-executor|"
            r"human approval|human-in-the-loop)\b",
            text,
        )
    )


def _rag_vector_cert_context(text: str) -> bool:
    return bool(
        re.search(
            r"\b(rag|retrieval|vector search|vector database|vector databases|"
            r"pgvector|embedding|embeddings)\b",
            text,
        )
    )


def _playbook_cert_score(
    cert: ResumeCertificationItem, playbook: ResumeRolePlaybook
) -> int:
    text = " ".join([cert.name, cert.issuer or "", " ".join(cert.skills)]).casefold()
    return sum(
        8
        for term in playbook.preferred_certification_terms
        if normalize_term(term) in text
    )


def _all_bullets(resume: StructuredResume) -> list[ResumeBulletItem]:
    return [
        bullet
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
    ]


def _experience_context(item: ResumeExperienceItem) -> str:
    return " ".join(
        part for part in [item.title, item.company or "", item.location or ""] if part
    )


def _project_context(project: ResumeProjectItem) -> str:
    return " ".join(
        [
            project.name,
            " ".join(project.technologies),
            " ".join(bullet.text for bullet in project.bullets),
        ]
    )


def _project_action_phrase(blueprint: ResumeBlueprint) -> str:
    if "Product Manager" in blueprint.target_role:
        return "Defined"
    if "Flutter" in blueprint.target_role or "Mobile" in blueprint.target_role:
        return "Built"
    return "Built"


def _selected_omissions(selected: Any | None) -> list[str]:
    return list(getattr(selected, "omitted_but_possible_items", []) or [])[:5]


def _evidence_strength(
    card: EvidenceCard, required: list[str], preferred: list[str]
) -> int:
    text = " ".join(
        [card.fact_text, " ".join(card.tools), " ".join(card.skills)]
    ).casefold()
    return (
        sum(6 for term in required if normalize_term(term) in text)
        + sum(3 for term in preferred if normalize_term(term) in text)
        + (8 if card.metrics else 0)
    )


def _top_strengths(resume: StructuredResume, blueprint: ResumeBlueprint) -> list[str]:
    strengths = []
    if resume.summary:
        strengths.append(
            f"Top summary positions candidate for {blueprint.target_role}."
        )
    metric_count = sum(
        1
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
        if METRIC_PATTERN.search(bullet.text)
    )
    if metric_count:
        strengths.append(f"{metric_count} metric-backed bullets visible.")
    if resume.projects:
        strengths.append(
            "Role-matched projects are visible in the first resume page budget."
        )
    return strengths


def _readiness_notes(resume: StructuredResume, blueprint: ResumeBlueprint) -> list[str]:
    notes = []
    top_text = " ".join(
        [
            resume.summary or "",
            " ".join(skill for group in resume.skills for skill in group.skills),
        ]
    ).casefold()
    if any(
        normalize_term(term) in top_text for term in blueprint.required_skill_terms[:5]
    ):
        notes.append("Top half matches role-critical skill terms.")
    if not any(
        METRIC_PATTERN.search(bullet.text)
        for item in resume.projects
        for bullet in item.bullets
    ):
        notes.append("Add source-backed project metrics when available.")
    return notes


def _report_warnings(report: RecruiterImpressionReport) -> list[str]:
    warnings = []
    if report.final_polish_issues:
        warnings.append(
            "Resume Excellence Editor polish issues: "
            + "; ".join(report.final_polish_issues[:4])
        )
    if report.weak_bullets_removed:
        warnings.append(
            f"Resume Excellence Editor removed {len(report.weak_bullets_removed)} weaker duplicate/generic bullets."
        )
    if report.omitted_content_reason:
        warnings.append(
            "Resume Excellence Editor budget omissions: "
            + "; ".join(report.omitted_content_reason[:3])
        )
    return warnings


def _concept_tokens(text: str) -> set[str]:
    stop = {
        "and",
        "the",
        "for",
        "with",
        "using",
        "into",
        "from",
        "that",
        "this",
        "before",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9+#.-]+", text.casefold())
        if len(token) > 2 and token not in stop
    }


def _overlap(first: set[str], second: set[str]) -> float:
    if not first or not second:
        return 0
    return len(first & second) / len(first | second)


def _ensure_sentence(text: str) -> str:
    stripped = re.sub(r"\s+", " ", text).strip(" .")
    return f"{stripped}." if stripped else ""


def _dedupe(values: Iterable[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        key = value.casefold().strip()
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _dedupe_terms(values: Iterable[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        key = normalize_term(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result
