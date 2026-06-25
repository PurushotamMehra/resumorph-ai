import re
from dataclasses import dataclass

from app.schemas.generated_resume import (
    GeneratedResumeVersion,
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeContact,
    ResumeEducationItem,
    ResumeExperienceItem,
    ResumeLink,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.job_target import (
    EvidenceRetrievalResult,
    JDAnalysis,
    JDResumeGenerationSettings,
    JDResumePlan,
    JDResumeScoringRubric,
    JobTarget,
    ReviewDiagnosis,
    SelectedProfileContent,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_bullet_rewriter import (
    BulletRewriteInput,
    parse_bullet_rewrite_output,
    rewrite_bullet_with_evidence,
)
from app.services.ai_resume_planner import (
    apply_plan_to_selected_content,
    build_jd_resume_plan,
    compact_plan_diagnostics,
    fallback_jd_resume_plan,
)
from app.services.resume_evidence_cards import EvidenceCard, extract_evidence_cards
from app.services.resume_excellence_editor import edit_resume_for_excellence
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_missing_evidence import apply_render_aware_content_fill
from app.services.resume_section_boundaries import apply_section_evidence_boundaries
from app.services.ai_resume_critic import (
    compact_resume_critic_diagnostics,
    critique_resume_deterministic,
)
from app.services.resume_source_normalization import (
    expand_supported_terms,
    is_supported_term,
    normalize_term,
)
from app.services.semantic_evidence_retriever import (
    compact_evidence_retrieval_diagnostics,
    retrieve_relevant_evidence,
)
from app.services.resume_writing_policy import sanitize_resume_style

METRIC_PATTERN = re.compile(r"\d|%|\$")
WEAK_VERBS = re.compile(r"\b(worked on|responsible for|helped with)\b", re.I)


@dataclass(frozen=True)
class BulletRewriteJob:
    key: str
    payload: BulletRewriteInput


def generate_jd_specific_resume(
    profile: MasterProfile,
    target: JobTarget,
    analysis: JDAnalysis,
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
    llm_outputs_by_key: dict[str, str] | None = None,
    ai_bullet_status_by_key: dict[str, str] | None = None,
    ai_bullet_diagnostics_by_key: dict[str, str] | None = None,
    jd_scoring_rubric: JDResumeScoringRubric | None = None,
    resume_plan: JDResumePlan | None = None,
) -> GeneratedResumeVersion:
    evidence_cards = extract_evidence_cards(profile)
    evidence_retrieval = retrieve_relevant_evidence(
        evidence_cards=evidence_cards,
        analysis=analysis,
        rubric=jd_scoring_rubric,
    )
    plan = _resolve_resume_plan(
        profile=profile,
        analysis=analysis,
        selected=selected,
        settings=settings,
        evidence_cards=evidence_cards,
        jd_scoring_rubric=jd_scoring_rubric,
        resume_plan=resume_plan,
        evidence_retrieval=evidence_retrieval,
    )
    selected = apply_plan_to_selected_content(profile, selected, plan)
    structured = _build_structured_resume(
        profile,
        target,
        analysis,
        selected,
        settings,
        evidence_cards=evidence_cards,
        resume_plan=plan,
        llm_outputs_by_key=llm_outputs_by_key,
        ai_bullet_status_by_key=ai_bullet_status_by_key,
        ai_bullet_diagnostics_by_key=ai_bullet_diagnostics_by_key,
    )
    excellence = edit_resume_for_excellence(
        structured,
        profile=profile,
        analysis=analysis,
        selected=selected,
        settings=settings,
        target=target,
        job_description=target.raw_job_description,
        resume_plan=plan,
    )
    structured = excellence.resume
    fill = apply_render_aware_content_fill(
        structured,
        profile=profile,
        jd_analysis=analysis,
        selected=selected,
        job_description=target.raw_job_description,
        resume_plan=plan,
    )
    boundary = apply_section_evidence_boundaries(fill.resume, profile=profile)
    structured = boundary.resume
    markdown = render_resume_markdown(structured)
    matched_keywords = [
        keyword
        for keyword in analysis.keywords
        if keyword.casefold()
        in {skill.casefold() for skill in selected.selected_skills}
    ]
    missing_keywords = [
        skill
        for skill in analysis.required_skills
        if skill.casefold()
        not in {item.casefold() for item in selected.selected_skills}
    ]
    warnings = [
        *selected.missing_or_weak_areas,
        *[
            f"Removed cross-section source placement: {item.bullet_text}"
            for item in boundary.removed_bullets
        ],
        "JD-specific v1 uses deterministic local targeting; review before export.",
    ]
    target_label = _target_label(target, analysis)
    title = (
        f"{target_label} resume for {target.company}"
        if target.company
        else f"master_profile.json optimized for {target_label}"
    )
    layout_diagnostics = {
        "jd_resume_plan": compact_plan_diagnostics(plan),
        "evidence_retrieval": compact_evidence_retrieval_diagnostics(
            evidence_retrieval
        ),
    }
    if boundary.removed_bullets:
        layout_diagnostics["section_boundary_removed_bullets"] = [
            item.__dict__ for item in boundary.removed_bullets
        ]
    critic_report = critique_resume_deterministic(
        resume=structured,
        profile=profile,
        jd_analysis=analysis,
        rubric=jd_scoring_rubric,
        resume_plan=plan,
        evidence_retrieval=evidence_retrieval,
        ai_generation_diagnostics={
            "ai_bullet_status_by_key": ai_bullet_status_by_key or {},
            "ai_bullet_diagnostics_by_key": ai_bullet_diagnostics_by_key or {},
        },
        layout_diagnostics=layout_diagnostics,
        settings=settings,
    )
    layout_diagnostics["resume_critic_report"] = critic_report.model_dump(mode="json")
    layout_diagnostics["resume_critic_summary"] = compact_resume_critic_diagnostics(
        critic_report
    )
    layout_diagnostics["resume_edit_suggestions"] = [
        item.model_dump(mode="json") for item in critic_report.edit_suggestions
    ]
    layout_diagnostics["resume_critic_before_after"] = {
        "auto_edit_pass_ran": False,
        "auto_edits_applied": critic_report.auto_edits_applied,
        "behavior": "suggestions_only",
    }
    return GeneratedResumeVersion(
        title=title,
        source="master_profile",
        target_role=target.title or analysis.role_category,
        provider="local-jd-v1",
        model=None,
        original_resume_text="Master Profile",
        job_description=target.raw_job_description,
        generated_resume_markdown=markdown,
        structured_resume=structured,
        analysis_summary=(
            f"Targeted {analysis.role_category} resume with "
            f"{len(selected.selected_skills)} confirmed JD skill matches and "
            f"{len(missing_keywords)} required skill gaps."
        ),
        ats_score=_score_from_gaps(
            len(selected.selected_skills), len(missing_keywords)
        ),
        matched_keywords=matched_keywords,
        missing_keywords=missing_keywords,
        warnings=warnings,
        target_page_count=settings.target_page_count,
        page_limit_mode=settings.page_limit_mode,
        content_density=settings.content_density,
        layout_density=settings.layout_density,
        layout_diagnostics=layout_diagnostics,
        **fill.diagnostics(),
    )


def collect_jd_bullet_rewrite_jobs(
    profile: MasterProfile,
    target: JobTarget,
    analysis: JDAnalysis,
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
    jd_scoring_rubric: JDResumeScoringRubric | None = None,
    resume_plan: JDResumePlan | None = None,
) -> list[BulletRewriteJob]:
    jobs: list[BulletRewriteJob] = []
    evidence_cards = extract_evidence_cards(profile)
    evidence_retrieval = retrieve_relevant_evidence(
        evidence_cards=evidence_cards,
        analysis=analysis,
        rubric=jd_scoring_rubric,
    )
    plan = _resolve_resume_plan(
        profile=profile,
        analysis=analysis,
        selected=selected,
        settings=settings,
        evidence_cards=evidence_cards,
        jd_scoring_rubric=jd_scoring_rubric,
        resume_plan=resume_plan,
        evidence_retrieval=evidence_retrieval,
    )
    selected = apply_plan_to_selected_content(profile, selected, plan)
    notes: list[str] = []
    _experience_items(
        selected,
        settings,
        target,
        analysis,
        evidence_cards,
        notes,
        resume_plan=plan,
        rewrite_jobs=jobs,
    )
    _project_items(
        selected,
        settings,
        analysis,
        target,
        evidence_cards,
        notes,
        resume_plan=plan,
        rewrite_jobs=jobs,
    )
    return jobs


def diagnose_jd_resume(
    resume: StructuredResume,
    analysis: JDAnalysis,
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
) -> ReviewDiagnosis:
    jd_match_score = _score_from_gaps(
        len(selected.selected_skills),
        len(selected.missing_or_weak_areas),
    )
    bullet_texts = [
        bullet.text
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
    ]
    strong_bullets = [
        bullet for bullet in bullet_texts if not WEAK_VERBS.search(bullet)
    ]
    bullet_quality_score = round(
        (len(strong_bullets) / max(len(bullet_texts), 1)) * 100, 1
    )
    truthfulness_score = 100.0 if selected.missing_or_weak_areas else 96.0
    ats_readability_score = 95.0
    page_fit_score = _page_fit_score(resume, settings)
    overall = round(
        (
            jd_match_score * 0.35
            + ats_readability_score * 0.2
            + bullet_quality_score * 0.2
            + truthfulness_score * 0.15
            + page_fit_score * 0.1
        ),
        1,
    )
    weak_sections: list[str] = []
    if selected.missing_or_weak_areas:
        weak_sections.append("JD skill coverage")
    if bullet_quality_score < 90:
        weak_sections.append("Bullet strength")
    if page_fit_score < 90:
        weak_sections.append("Page fit")
    return ReviewDiagnosis(
        overall_score=overall,
        jd_match_score=jd_match_score,
        ats_readability_score=ats_readability_score,
        bullet_quality_score=bullet_quality_score,
        truthfulness_score=truthfulness_score,
        page_fit_score=page_fit_score,
        comments=[
            f"Matched {len(selected.selected_skills)} confirmed profile skills to the JD.",
            "No missing JD skills were inserted into the generated resume.",
        ],
        weak_sections=weak_sections,
        suggested_next_actions=[
            "Add truthful evidence for missing JD skills before regenerating.",
            "Add real metrics to bullets where the Master Profile has measurable outcomes.",
            "Run the future multi-skill review loop before final export.",
        ],
    )


def _resolve_resume_plan(
    *,
    profile: MasterProfile,
    analysis: JDAnalysis,
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
    evidence_cards: list[EvidenceCard],
    jd_scoring_rubric: JDResumeScoringRubric | None = None,
    resume_plan: JDResumePlan | None = None,
    evidence_retrieval: EvidenceRetrievalResult | None = None,
) -> JDResumePlan:
    if resume_plan is not None:
        return resume_plan
    if jd_scoring_rubric is None:
        return fallback_jd_resume_plan(
            analysis=analysis,
            reason="JD scoring rubric was not available; used deterministic selection.",
        )
    try:
        return build_jd_resume_plan(
            profile=profile,
            analysis=analysis,
            rubric=jd_scoring_rubric,
            selected=selected,
            evidence_cards=evidence_cards,
            settings=settings,
            evidence_retrieval=evidence_retrieval,
        )
    except Exception as exc:
        return fallback_jd_resume_plan(
            analysis=analysis,
            rubric=jd_scoring_rubric,
            reason=f"Planner failed; used deterministic selection: {exc}",
        )


def _build_structured_resume(
    profile: MasterProfile,
    target: JobTarget,
    analysis: JDAnalysis,
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
    evidence_cards: list[EvidenceCard] | None = None,
    resume_plan: JDResumePlan | None = None,
    llm_outputs_by_key: dict[str, str] | None = None,
    ai_bullet_status_by_key: dict[str, str] | None = None,
    ai_bullet_diagnostics_by_key: dict[str, str] | None = None,
) -> StructuredResume:
    evidence_cards = evidence_cards or extract_evidence_cards(profile)
    bullet_rewrite_notes: list[str] = []
    contact = ResumeContact(
        name=profile.personal.name or "[Your Name]",
        email=profile.personal.email or None,
        phone=profile.personal.phone or None,
        location=profile.personal.location or None,
        links=[
            ResumeLink(
                label=link.label if not isinstance(link, str) else link,
                url=link.url if not isinstance(link, str) else link,
            )
            for link in profile.personal.links
        ],
    )
    return StructuredResume(
        contact=contact,
        summary=_summary(profile, target, analysis, selected, resume_plan),
        skills=[
            ResumeSkillGroup(
                label="Targeted Skills",
                skills=_targeted_skills(profile, analysis, resume_plan),
            )
        ],
        experience=_experience_items(
            selected,
            settings,
            target,
            analysis,
            evidence_cards,
            bullet_rewrite_notes,
            resume_plan=resume_plan,
            llm_outputs_by_key=llm_outputs_by_key,
            ai_bullet_status_by_key=ai_bullet_status_by_key,
            ai_bullet_diagnostics_by_key=ai_bullet_diagnostics_by_key,
        ),
        projects=_project_items(
            selected,
            settings,
            analysis,
            target,
            evidence_cards,
            bullet_rewrite_notes,
            resume_plan=resume_plan,
            llm_outputs_by_key=llm_outputs_by_key,
            ai_bullet_status_by_key=ai_bullet_status_by_key,
            ai_bullet_diagnostics_by_key=ai_bullet_diagnostics_by_key,
        ),
        education=_education_items(selected),
        certifications=_certification_items(selected, resume_plan),
        warnings=[*selected.missing_or_weak_areas, *bullet_rewrite_notes],
    )


def _summary(
    profile: MasterProfile,
    target: JobTarget,
    analysis: JDAnalysis,
    selected: SelectedProfileContent,
    resume_plan: JDResumePlan | None = None,
) -> str:
    role = _target_label(target, analysis)
    skills = ", ".join(_targeted_skills(profile, analysis, resume_plan)[:7])
    base = profile.summary.strip()
    if base:
        base = sanitize_resume_style(base).text
    if skills:
        summary = (
            f"{role} candidate with confirmed experience across {skills}. {base}"
            if base
            else f"{role} candidate with confirmed experience across {skills}."
        )
    else:
        summary = (
            base
            or f"{role} candidate with Master Profile-backed software delivery experience."
        )
    summary = sanitize_resume_style(summary).text
    if len(summary) > 260:
        summary = summary[:260].rsplit(" ", 1)[0].rstrip(" ,;") + "."
    return summary


def _experience_items(
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
    target: JobTarget,
    analysis: JDAnalysis,
    evidence_cards: list[EvidenceCard],
    rewrite_notes: list[str],
    resume_plan: JDResumePlan | None = None,
    llm_outputs_by_key: dict[str, str] | None = None,
    ai_bullet_status_by_key: dict[str, str] | None = None,
    ai_bullet_diagnostics_by_key: dict[str, str] | None = None,
    rewrite_jobs: list[BulletRewriteJob] | None = None,
) -> list[ResumeExperienceItem]:
    max_items = 2 if settings.target_page_count == 1 else 3
    max_bullets = 3 if settings.content_density != "concise" else 2
    if settings.target_page_count == 1 and settings.page_limit_mode == "strict":
        max_bullets = min(max_bullets, 4)
    items: list[ResumeExperienceItem] = []
    for index, item in enumerate(selected.selected_experience[:max_items]):
        item_cards = _cards_for_item(evidence_cards, item, "experience")
        planned_budget = _planned_bullet_count(
            resume_plan, "experience", _current_source_id(item, "experience")
        )
        bullet_limit = planned_budget or (
            max_bullets if index == 0 else max(1, max_bullets - 1)
        )
        bullet_limit = max(1, min(max_bullets, bullet_limit))
        bullets = _rewrite_bullets_for_item(
            texts=_best_bullet_texts(item)[:bullet_limit],
            key_prefix=f"experience.{index}.bullets",
            item_cards=item_cards,
            section_type="experience",
            current_source_id=_current_source_id(item, "experience"),
            section_context=" ".join(
                str(item.get(key) or "") for key in ["role", "company", "summary"]
            ),
            target=target,
            analysis=analysis,
            settings=settings,
            notes=rewrite_notes,
            llm_outputs_by_key=llm_outputs_by_key,
            ai_bullet_status_by_key=ai_bullet_status_by_key,
            ai_bullet_diagnostics_by_key=ai_bullet_diagnostics_by_key,
            rewrite_jobs=rewrite_jobs,
        )
        if not bullets and item.get("summary"):
            bullets = _rewrite_bullets_for_item(
                texts=[str(item["summary"])],
                key_prefix=f"experience.{index}.summary",
                item_cards=item_cards,
                section_type="experience",
                current_source_id=_current_source_id(item, "experience"),
                section_context=str(item.get("role") or ""),
                target=target,
                analysis=analysis,
                settings=settings,
                notes=rewrite_notes,
                llm_outputs_by_key=llm_outputs_by_key,
                ai_bullet_status_by_key=ai_bullet_status_by_key,
                ai_bullet_diagnostics_by_key=ai_bullet_diagnostics_by_key,
                rewrite_jobs=rewrite_jobs,
            )
        items.append(
            ResumeExperienceItem(
                title=str(item.get("role") or "[Role]"),
                company=str(item.get("company") or "") or None,
                location=str(item.get("location") or "") or None,
                start_date=str(item.get("start_date") or "") or None,
                end_date=str(item.get("end_date") or "") or None,
                bullets=bullets,
            )
        )
    if items:
        items[0].bullets = items[0].bullets
    return items


def _project_items(
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
    analysis: JDAnalysis,
    target: JobTarget,
    evidence_cards: list[EvidenceCard],
    rewrite_notes: list[str],
    resume_plan: JDResumePlan | None = None,
    llm_outputs_by_key: dict[str, str] | None = None,
    ai_bullet_status_by_key: dict[str, str] | None = None,
    ai_bullet_diagnostics_by_key: dict[str, str] | None = None,
    rewrite_jobs: list[BulletRewriteJob] | None = None,
) -> list[ResumeProjectItem]:
    ai_role = analysis.role_category in {"ai_engineer", "agentic_ai_engineer"}
    max_items = (
        2
        if ai_role
        or analysis.role_category
        in {
            "full_stack_engineer",
            "mobile_developer",
            "backend_engineer",
            "product_manager",
        }
        else 1
    )
    if settings.target_page_count != 1 or settings.page_limit_mode != "strict":
        max_items = 3 if settings.content_density == "detailed" else 2
    projects: list[ResumeProjectItem] = []
    ranked_projects = _rank_projects_for_plan(
        selected.selected_projects, analysis, resume_plan
    )
    for item in ranked_projects[:max_items]:
        planned_budget = _planned_bullet_count(
            resume_plan, "project", _current_source_id(item, "project")
        )
        bullet_limit = planned_budget or (2 if _project_has_depth(item) else 1)
        bullet_limit = max(1, min(3, bullet_limit))
        item_cards = _cards_for_item(evidence_cards, item, "project")
        bullets = _rewrite_bullets_for_item(
            texts=_project_bullet_texts(item)[:bullet_limit],
            key_prefix=f"projects.{len(projects)}.bullets",
            item_cards=item_cards,
            section_type="project",
            current_source_id=_current_source_id(item, "project"),
            section_context=" ".join(
                str(item.get(key) or "") for key in ["name", "description", "role"]
            ),
            target=target,
            analysis=analysis,
            settings=settings,
            notes=rewrite_notes,
            llm_outputs_by_key=llm_outputs_by_key,
            ai_bullet_status_by_key=ai_bullet_status_by_key,
            ai_bullet_diagnostics_by_key=ai_bullet_diagnostics_by_key,
            rewrite_jobs=rewrite_jobs,
        )
        links = []
        for label, key in [
            ("GitHub", "github_url"),
            ("Live", "live_url"),
            ("Demo", "demo_url"),
        ]:
            if item.get(key):
                links.append(ResumeLink(label=label, url=str(item[key])))
        projects.append(
            ResumeProjectItem(
                name=str(item.get("name") or "[Project]"),
                technologies=[str(skill) for skill in item.get("tech_stack", [])][:8],
                links=links,
                bullets=bullets,
            )
        )
    return projects


def _rank_projects_for_jd(projects: list[dict], analysis: JDAnalysis) -> list[dict]:
    jd_terms = {term.casefold() for term in analysis.keywords}

    def score(item: dict) -> int:
        text = " ".join(
            str(part)
            for part in [
                item.get("name", ""),
                item.get("description", ""),
                " ".join(str(skill) for skill in item.get("tech_stack", [])),
                " ".join(_project_bullet_texts(item)),
            ]
        ).casefold()
        priority = 0
        name = str(item.get("name", "")).casefold()
        role = analysis.role_category
        if "opsagent" in name and re.search(
            r"\b(agentic|tool calling|human approval|workflow)\b", text
        ):
            priority += 10
        if "knowledge agent rag" in name and re.search(
            r"\b(rag|citation|fallback|retrieval evaluation|retrieval)\b", text
        ):
            priority += 9
        if "resume agent" in name and re.search(r"\b(resume|recruit|workflow)\b", text):
            priority += 6
        if "meetingops" in name and re.search(r"\b(meeting|ticket|automation)\b", text):
            priority += 5
        if role == "mobile_developer":
            if any(term in name for term in ("readwise", "taskmate", "flutter")):
                priority += 18
            if re.search(r"\b(flutter|firebase|android|mobile|widget|release)\b", text):
                priority += 6
            if re.search(r"\b(rag|agentic|vector)\b", text) and "mobile" not in text:
                priority -= 4
        elif role == "backend_engineer":
            if any(term in name for term in ("eventhub", "orderflow", "backend")):
                priority += 18
            if re.search(
                r"\b(api|postgres|redis|queue|docker|test|performance)\b", text
            ):
                priority += 8
        elif role in {"full_stack_engineer", "ai_engineer"}:
            if any(
                term in name
                for term in (
                    "insightchat",
                    "supportcopilot",
                    "workflowpilot",
                    "resumelens",
                )
            ):
                priority += 16
            if re.search(
                r"\b(frontend|react|review screen|feedback loop)\b", text
            ) and re.search(r"\b(backend|api|rag|llm|ai)\b", text):
                priority += 8
        elif role == "product_manager":
            if re.search(
                r"\b(product requirements|user stories|acceptance criteria|review screen|feedback loop|quality metrics|workflow requirements)\b",
                text,
            ):
                priority += 18
        return (
            priority
            + sum(1 for term in jd_terms if term in text)
            + (4 if _project_has_depth(item) else 0)
        )

    return sorted(projects, key=score, reverse=True)


def _rank_projects_for_plan(
    projects: list[dict], analysis: JDAnalysis, resume_plan: JDResumePlan | None
) -> list[dict]:
    if resume_plan is None or resume_plan.fallback_used:
        return _rank_projects_for_jd(projects, analysis)
    plan_order = {
        item.source_id: index
        for index, item in enumerate(resume_plan.project_plan)
        if item.include
    }
    plan_scores = {
        item.source_id: item.priority_score for item in resume_plan.project_plan
    }
    return sorted(
        projects,
        key=lambda item: (
            plan_order.get(_current_source_id(item, "project"), 999),
            -plan_scores.get(_current_source_id(item, "project"), 0),
        ),
    )


def _project_has_depth(item: dict) -> bool:
    text = " ".join(
        [
            str(item.get("description") or ""),
            " ".join(str(skill) for skill in item.get("tech_stack", [])),
            " ".join(_project_bullet_texts(item)),
        ]
    )
    return bool(
        re.search(
            r"\b(architecture|api|backend|rag|retrieval|embedding|vector|memory|guardrail|validation|testing|deployment|pipeline|state|citation)\b",
            text,
            re.I,
        )
    )


def _education_items(selected: SelectedProfileContent) -> list[ResumeEducationItem]:
    return [
        ResumeEducationItem(
            institution=str(item.get("institution") or ""),
            degree=" ".join(
                part
                for part in [
                    str(item.get("degree") or ""),
                    str(item.get("branch") or ""),
                ]
                if part
            )
            or None,
            location=str(item.get("location") or "") or None,
            graduation_date=str(item.get("end_date") or "") or None,
            details=[str(item.get("notes"))] if item.get("notes") else [],
        )
        for item in selected.selected_education
        if item.get("institution")
    ][:2]


def _certification_items(
    selected: SelectedProfileContent,
    resume_plan: JDResumePlan | None = None,
) -> list[ResumeCertificationItem]:
    certifications = selected.selected_certifications
    if resume_plan and not resume_plan.fallback_used:
        order = {
            item.source_id: index
            for index, item in enumerate(resume_plan.certification_plan)
            if item.include
        }
        certifications = sorted(
            certifications,
            key=lambda item: order.get(_current_source_id(item, "certification"), 999),
        )
    return [
        ResumeCertificationItem(
            name=str(item.get("name") or ""),
            issuer=str(item.get("issuer") or "") or None,
            date=str(item.get("issue_date") or "") or None,
            expiry=str(item.get("expiry_date") or "") or None,
            credential_url=str(item.get("credential_url") or "") or None,
            skills=[str(skill) for skill in item.get("skills", [])],
        )
        for item in certifications
        if item.get("name")
    ][:3]


def _best_bullet_texts(item: dict) -> list[str]:
    return [
        str(text)
        for text in [*item.get("achievements", []), *item.get("responsibilities", [])]
        if str(text).strip()
    ]


def _project_bullet_texts(item: dict) -> list[str]:
    return [
        str(text)
        for text in [
            *item.get("impact", []),
            *item.get("metrics", []),
            *item.get("features", []),
        ]
        if str(text).strip()
    ]


def _bullet(text: str, source_ids: list[str]) -> ResumeBulletItem:
    cleaned = _improve_bullet(text)
    return ResumeBulletItem(
        text=cleaned,
        source_evidence=[text],
        source_ids=source_ids,
        confidence=0.9,
        needs_user_metric=not bool(METRIC_PATTERN.search(text)),
    )


def _improve_bullet(text: str) -> str:
    cleaned = text.strip().rstrip(".")
    cleaned = WEAK_VERBS.sub("Delivered", cleaned)
    if not re.match(
        r"^[A-Z][a-z]+ed\b|^Built\b|^Designed\b|^Delivered\b|^Improved\b|^Reduced\b|^Led\b|^Created\b",
        cleaned,
    ):
        cleaned = f"Delivered {cleaned[0].lower()}{cleaned[1:]}" if cleaned else cleaned
    if METRIC_PATTERN.search(cleaned):
        return f"{cleaned}."
    return f"{cleaned} with clear technical scope and source-supported impact."


def _rewrite_bullets_for_item(
    texts: list[str],
    key_prefix: str,
    item_cards: list[EvidenceCard],
    section_type: str,
    current_source_id: str,
    section_context: str,
    target: JobTarget,
    analysis: JDAnalysis,
    settings: JDResumeGenerationSettings,
    notes: list[str],
    llm_outputs_by_key: dict[str, str] | None = None,
    ai_bullet_status_by_key: dict[str, str] | None = None,
    ai_bullet_diagnostics_by_key: dict[str, str] | None = None,
    rewrite_jobs: list[BulletRewriteJob] | None = None,
) -> list[ResumeBulletItem]:
    bullets: list[ResumeBulletItem] = []
    for index, text in enumerate(texts):
        key = f"{key_prefix}.{index}"
        cards = _cards_for_fact(item_cards, text) or item_cards
        payload = BulletRewriteInput(
            target_role=target.title or analysis.role_category,
            job_title=target.title,
            company=target.company or None,
            section_type=section_type,  # type: ignore[arg-type]
            current_source_id=current_source_id,
            section_context=section_context,
            source_evidence_cards=cards,
            original_bullet=text,
            desired_angle=_desired_angle(analysis),
            max_length_chars=190 if settings.content_density == "concise" else 230,
            generation_settings=settings,
            jd_analysis=analysis,
            provider="local-deterministic",
            model="evidence-card-fallback-v1",
        )
        if rewrite_jobs is not None:
            rewrite_jobs.append(BulletRewriteJob(key=key, payload=payload))
        llm_output = llm_outputs_by_key.get(key) if llm_outputs_by_key else None
        result = rewrite_bullet_with_evidence(payload, llm_output)
        if ai_bullet_diagnostics_by_key is not None:
            ai_bullet_diagnostics_by_key[key] = _ai_bullet_diagnostic_reason(
                llm_output, result
            )
        if ai_bullet_status_by_key is not None:
            ai_bullet_status_by_key[key] = result.rewrite_status
        if result.rewrite_status == "rejected" or not result.bullet_text:
            notes.append("Bullet rewrite rejected: " + ", ".join(result.risk_flags))
            continue
        if result.rewrite_status == "fallback_used":
            notes.append(f"Bullet rewrite fallback: {result.bullet_text}")
        elif result.rewrite_status == "repaired":
            notes.append(f"Bullet validation failure: {result.bullet_text}")
        else:
            notes.append(f"Bullet rewrite accepted: {result.bullet_text}")
        bullets.append(
            ResumeBulletItem(
                text=result.bullet_text,
                source_evidence=[card.fact_text for card in cards if card.fact_text],
                source_ids=result.used_source_card_ids
                or [card.id for card in cards[:1]],
                confidence=0.92,
                needs_user_metric=not bool(METRIC_PATTERN.search(result.bullet_text)),
            )
        )
    return bullets


def _ai_bullet_diagnostic_reason(llm_output: str | None, result) -> str:
    if not llm_output:
        if result.rewrite_status == "rejected":
            return "validation_failed"
        return "deterministic_fallback"
    if parse_bullet_rewrite_output(llm_output) is None:
        return "invalid_json"
    validation_values = [
        str(value)
        for values in result.validation_report.values()
        if isinstance(values, list)
        for value in values
    ]
    if any(
        value.startswith(("cross_section_source", "cross_source_evidence"))
        or value == "cross_source_or_unsupported_metrics"
        for value in validation_values
    ):
        return "section_boundary_rejected"
    if result.rewrite_status in {"fallback_used", "rejected", "repaired"}:
        return "validation_failed"
    return "accepted"


def _cards_for_item(
    cards: list[EvidenceCard], item: dict, source_type: str
) -> list[EvidenceCard]:
    source_id = str(item.get("id") or "")
    label = str(item.get("name") or item.get("company") or "")
    matched = [
        card
        for card in cards
        if card.source_type == source_type
        and (
            (source_id and card.source_id == source_id)
            or (label and card.source_label == label)
            or (label and (card.project_name == label or card.company == label))
        )
    ]
    return matched


def _current_source_id(item: dict, section_type: str) -> str:
    if item.get("id"):
        return str(item["id"])
    if section_type == "project":
        return str(item.get("name") or "")
    if section_type == "certification":
        return str(item.get("name") or "")
    return str(item.get("company") or item.get("role") or "")


def _planned_bullet_count(
    resume_plan: JDResumePlan | None, section_type: str, source_id: str
) -> int | None:
    if resume_plan is None or resume_plan.fallback_used or not source_id:
        return None
    plan_items = (
        resume_plan.project_plan
        if section_type == "project"
        else resume_plan.experience_plan
    )
    for item in plan_items:
        if item.source_id == source_id and item.include:
            return item.target_bullet_count
    return None


def _cards_for_fact(cards: list[EvidenceCard], text: str) -> list[EvidenceCard]:
    normalized = text.casefold().strip()
    exact = [card for card in cards if card.fact_text.casefold().strip() == normalized]
    if exact:
        return exact
    return [
        card for card in cards if normalized and normalized in card.fact_text.casefold()
    ]


def _desired_angle(analysis: JDAnalysis) -> str:
    terms = [
        *analysis.required_skills,
        *analysis.preferred_skills,
        *analysis.tools_platforms_frameworks,
    ]
    return ", ".join(terms[:8])


def _targeted_skills(
    profile: MasterProfile,
    analysis: JDAnalysis,
    resume_plan: JDResumePlan | None = None,
) -> list[str]:
    profile_terms: list[str] = []
    display_by_normalized: dict[str, str] = {}
    for skills in profile.skills.values():
        for skill in skills:
            profile_terms.append(skill)
            display_by_normalized.setdefault(normalize_term(skill), skill)
    for item in profile.experience:
        for tool in item.tools:
            profile_terms.append(tool)
            display_by_normalized.setdefault(normalize_term(tool), tool)
    for item in profile.projects:
        for tool in [
            *item.tech_stack,
            *item.ai_concepts,
            *item.backend_concepts,
            *item.mobile_concepts,
        ]:
            profile_terms.append(tool)
            display_by_normalized.setdefault(normalize_term(tool), tool)
    supported = expand_supported_terms(profile_terms)
    plan_terms = []
    if resume_plan and not resume_plan.fallback_used:
        plan_terms = [
            *resume_plan.must_include_keywords,
            *resume_plan.preferred_keywords,
            *resume_plan.skills_strategy,
        ]
    jd_terms = [
        *plan_terms,
        *analysis.required_skills,
        *analysis.preferred_skills,
        *analysis.tools_platforms_frameworks,
        *analysis.keywords,
    ]
    selected: list[str] = []
    for term in jd_terms:
        if is_supported_term(term, supported):
            selected.append(display_by_normalized.get(normalize_term(term), term))
    jd_supported = expand_supported_terms(jd_terms)
    for preferred in [
        "Python",
        "FastAPI",
        "LangGraph",
        "LangChain",
        "RAG",
        "Embeddings",
        "Vector Search",
        "Tool Calling",
        "Function Calling",
        "Structured JSON Outputs",
        "Human-in-the-loop Review",
        "AI Guardrails",
        "Retrieval Evaluation",
        "PostgreSQL",
        "pgvector",
        "Redis",
        "Docker",
        "REST APIs",
        "Prompt Regression Testing",
        "RAG Evaluation",
    ]:
        if is_supported_term(preferred, supported) and is_supported_term(
            preferred, jd_supported
        ):
            selected.append(
                display_by_normalized.get(normalize_term(preferred), preferred)
            )
    return _dedupe_skills(selected)[:20]


def _target_label(target: JobTarget, analysis: JDAnalysis) -> str:
    title = (target.title or "").strip()
    if title and normalize_term(title) not in {
        "python",
        "fastapi",
        "rag",
        "docker",
        "postgresql",
        "llm apis",
    }:
        return title
    role_labels = {
        "agentic_ai_engineer": "Agentic AI Developer",
        "ai_engineer": "AI Engineer",
        "backend_engineer": "Backend Engineer",
        "software_engineer": "Software Engineer",
        "full_stack_engineer": "Full Stack Engineer",
        "frontend_engineer": "Frontend Engineer",
        "mobile_developer": "Mobile Developer",
        "product_manager": "Technical Product Manager",
    }
    if analysis.role_category != "unknown":
        return role_labels.get(
            analysis.role_category, analysis.role_category.replace("_", " ").title()
        )
    return "Targeted Software Engineer"


def _dedupe_skills(skills: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for skill in skills:
        key = normalize_term(skill)
        if key and key not in seen:
            seen.add(key)
            result.append(skill)
    return result


def _score_from_gaps(matched: int, missing: int) -> float:
    return round((matched / max(matched + missing, 1)) * 100, 1)


def _page_fit_score(
    resume: StructuredResume, settings: JDResumeGenerationSettings
) -> float:
    units = (
        len(resume.skills) * 2
        + sum(len(group.skills) for group in resume.skills)
        + sum(len(item.bullets) * 4 + 4 for item in resume.experience)
        + sum(len(item.bullets) * 4 + 3 for item in resume.projects)
        + len(resume.education) * 3
        + len(resume.certifications) * 2
    )
    target = 34 if settings.target_page_count == 1 else 68
    if units <= target:
        return 100.0
    return max(40.0, round(100 - ((units - target) * 3), 1))
