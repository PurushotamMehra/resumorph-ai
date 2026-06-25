import re
from dataclasses import dataclass

from app.schemas.generated_resume import ResumeBulletItem, StructuredResume
from app.schemas.job_target import (
    JDAnalysis,
    JDResumeGenerationSettings,
    JobTarget,
    ResumeReviewIteration,
    ResumeReviewLoopResult,
    ResumeReviewerReport,
    ResumeReviewScores,
    ReviewDiagnosis,
    SelectedProfileContent,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_source_normalization import (
    expand_supported_terms,
    unsupported_term_components,
)

ATS_RISK_PATTERN = re.compile(r"\b(table|column|icon|graphic|chart|image)\b", re.I)
BUZZWORD_PATTERN = re.compile(
    r"\b(synergy|rockstar|ninja|guru|world[- ]class|cutting[- ]edge)\b", re.I
)
METRIC_PATTERN = re.compile(r"\d|%|\$")
WEAK_VERB_PATTERN = re.compile(
    r"\b(worked on|helped with|responsible for|involved in|assisted with|familiar with)\b",
    re.I,
)
STRONG_VERB_PATTERN = re.compile(
    r"^(Built|Designed|Delivered|Improved|Reduced|Led|Created|Implemented|Developed|Refactored|Optimized|Validated|Modeled)\b"
)


@dataclass(frozen=True)
class ResumeReviewInput:
    generated_resume_draft: StructuredResume
    master_profile: MasterProfile
    jd_analysis: JDAnalysis | None = None
    selected_profile_content: SelectedProfileContent | None = None
    settings: JDResumeGenerationSettings | None = None
    job_target: JobTarget | None = None
    max_iterations: int = 2
    stop_if_overall_score_at_least: float = 85.0
    stop_if_no_safe_changes_available: bool = True


@dataclass(frozen=True)
class RewriteResult:
    resume: StructuredResume
    applied_changes: list[str]


def run_resume_review_loop(review_input: ResumeReviewInput) -> ResumeReviewLoopResult:
    settings = review_input.settings or JDResumeGenerationSettings()
    current = review_input.generated_resume_draft.model_copy(deep=True)
    initial_reports = review_resume(
        current,
        review_input.master_profile,
        review_input.jd_analysis,
        review_input.selected_profile_content,
        settings,
    )
    initial_scores = combine_review_scores(initial_reports, current, settings)
    reviewer_reports = initial_reports
    iteration_history: list[ResumeReviewIteration] = []
    applied_changes: list[str] = []
    final_scores = initial_scores

    for iteration in range(1, review_input.max_iterations + 1):
        if final_scores.overall_score >= review_input.stop_if_overall_score_at_least:
            iteration_history.append(
                ResumeReviewIteration(
                    iteration=iteration,
                    scores_before_rewrite=final_scores,
                    changes_attempted=[],
                    scores_after_rewrite=final_scores,
                    stop_reason="score_threshold_reached",
                )
            )
            break

        rewrite = rewrite_weak_resume_sections(
            current,
            review_input.master_profile,
            review_input.jd_analysis,
            review_input.selected_profile_content,
            settings,
        )
        if (
            not rewrite.applied_changes
            and review_input.stop_if_no_safe_changes_available
        ):
            iteration_history.append(
                ResumeReviewIteration(
                    iteration=iteration,
                    scores_before_rewrite=final_scores,
                    changes_attempted=[],
                    scores_after_rewrite=final_scores,
                    stop_reason="no_safe_changes_available",
                )
            )
            break

        before_scores = final_scores
        current = rewrite.resume
        applied_changes.extend(rewrite.applied_changes)
        reviewer_reports = review_resume(
            current,
            review_input.master_profile,
            review_input.jd_analysis,
            review_input.selected_profile_content,
            settings,
        )
        final_scores = combine_review_scores(reviewer_reports, current, settings)
        stop_reason = None
        if final_scores.overall_score >= review_input.stop_if_overall_score_at_least:
            stop_reason = "score_threshold_reached"
        elif iteration == review_input.max_iterations:
            stop_reason = "max_iterations_reached"

        iteration_history.append(
            ResumeReviewIteration(
                iteration=iteration,
                scores_before_rewrite=before_scores,
                changes_attempted=rewrite.applied_changes,
                scores_after_rewrite=final_scores,
                stop_reason=stop_reason,
            )
        )
        if stop_reason:
            break

    weak_sections = _dedupe(
        section for report in reviewer_reports for section in report.weak_sections
    )
    remaining_issues = _dedupe(
        finding for report in reviewer_reports for finding in report.specific_findings
    )
    suggested_next_actions = _dedupe(
        fix for report in reviewer_reports for fix in report.suggested_fixes
    )
    return ResumeReviewLoopResult(
        initial_resume=review_input.generated_resume_draft,
        final_resume=current,
        initial_scores=initial_scores,
        final_scores=final_scores,
        reviewer_reports=reviewer_reports,
        weak_sections=weak_sections,
        applied_changes=_dedupe(applied_changes),
        iteration_history=iteration_history,
        remaining_issues=remaining_issues,
        suggested_next_actions=suggested_next_actions,
    )


def review_resume(
    resume: StructuredResume,
    profile: MasterProfile,
    analysis: JDAnalysis | None,
    selected: SelectedProfileContent | None,
    settings: JDResumeGenerationSettings,
) -> list[ResumeReviewerReport]:
    return [
        _review_ats(resume, analysis, selected, settings),
        _review_recruiter(resume, analysis),
        _review_technical(resume, analysis),
        _review_bullets(resume),
        _review_truthfulness(resume, profile, analysis, selected),
    ]


def combine_review_scores(
    reports: list[ResumeReviewerReport],
    resume: StructuredResume,
    settings: JDResumeGenerationSettings,
) -> ResumeReviewScores:
    report_scores = {report.reviewer: report.score for report in reports}
    truthfulness = report_scores.get("truthfulness", 100.0)
    jd_match = report_scores.get("ats", 100.0)
    ats = report_scores.get("ats", 100.0)
    recruiter = report_scores.get("recruiter", 100.0)
    technical = report_scores.get("technical_hiring_manager", 100.0)
    bullet = report_scores.get("bullet_quality", 100.0)
    page_fit = _page_fit_score(resume, settings)
    weighted = (
        truthfulness * 0.25
        + jd_match * 0.18
        + bullet * 0.16
        + ats * 0.14
        + recruiter * 0.12
        + technical * 0.1
        + page_fit * 0.05
    )
    overall = min(weighted, truthfulness) if truthfulness < 80 else weighted
    return ResumeReviewScores(
        overall_score=round(overall, 1),
        ats_readability_score=round(ats, 1),
        jd_match_score=round(jd_match, 1),
        recruiter_score=round(recruiter, 1),
        technical_depth_score=round(technical, 1),
        bullet_quality_score=round(bullet, 1),
        truthfulness_score=round(truthfulness, 1),
        page_fit_score=round(page_fit, 1),
    )


def diagnosis_from_review_loop(review_loop: ResumeReviewLoopResult) -> ReviewDiagnosis:
    comments = [
        f"{report.reviewer.replace('_', ' ').title()}: {report.comments[0]}"
        for report in review_loop.reviewer_reports
        if report.comments
    ]
    return ReviewDiagnosis(
        overall_score=review_loop.final_scores.overall_score,
        jd_match_score=review_loop.final_scores.jd_match_score,
        ats_readability_score=review_loop.final_scores.ats_readability_score,
        bullet_quality_score=review_loop.final_scores.bullet_quality_score,
        truthfulness_score=review_loop.final_scores.truthfulness_score,
        page_fit_score=review_loop.final_scores.page_fit_score,
        comments=comments[:6],
        weak_sections=review_loop.weak_sections,
        suggested_next_actions=review_loop.suggested_next_actions,
    )


def rewrite_weak_resume_sections(
    resume: StructuredResume,
    profile: MasterProfile,
    analysis: JDAnalysis | None,
    selected: SelectedProfileContent | None,
    settings: JDResumeGenerationSettings,
) -> RewriteResult:
    rewritten = resume.model_copy(deep=True)
    supported_terms = _supported_terms(profile, selected)
    unsupported_jd_terms = _unsupported_jd_terms(analysis, supported_terms)
    changes: list[str] = []

    removed = _remove_unsupported_terms(rewritten, unsupported_jd_terms)
    changes.extend(removed)

    if selected and rewritten.summary:
        improved_summary = _target_summary(rewritten.summary, selected, analysis)
        if improved_summary != rewritten.summary:
            rewritten.summary = improved_summary
            changes.append("Improved summary alignment with confirmed JD evidence.")

    for section_name, bullets in _iter_bullet_lists(rewritten):
        changed_bullets = []
        for bullet in bullets:
            improved = _rewrite_bullet_if_safe(bullet)
            if improved.text != bullet.text:
                changes.append(f"Improved vague bullet in {section_name}.")
            changed_bullets.append(improved)
        bullets[:] = changed_bullets

    _prioritize_resume_content(rewritten, analysis, selected, changes)
    if settings.target_page_count == 1 and settings.page_limit_mode == "strict":
        changes.extend(_tighten_for_one_page(rewritten))

    return RewriteResult(resume=rewritten, applied_changes=_dedupe(changes))


def _review_ats(
    resume: StructuredResume,
    analysis: JDAnalysis | None,
    selected: SelectedProfileContent | None,
    settings: JDResumeGenerationSettings,
) -> ResumeReviewerReport:
    findings: list[str] = []
    weak_sections: list[str] = []
    fixes: list[str] = []
    score = 100.0
    text = _resume_text(resume)

    if ATS_RISK_PATTERN.search(text):
        score -= 18
        findings.append(
            "Resume content mentions ATS-risk formatting such as tables, columns, icons, or graphics."
        )
        weak_sections.append("ATS formatting")
        fixes.append("Use plain text sections and avoid table/column/icon language.")
    if not resume.skills or not any(group.skills for group in resume.skills):
        score -= 15
        findings.append("Skills section is missing or empty.")
        weak_sections.append("Skills")
        fixes.append(
            "Add a readable plain-text skills section using confirmed profile skills."
        )
    if resume.projects and not resume.experience:
        score -= 8
        findings.append("Projects appear before any experience evidence.")
        weak_sections.append("Section ordering")
        fixes.append("Place experience before projects when experience is available.")
    if analysis and selected:
        selected_terms = {skill.casefold() for skill in selected.selected_skills}
        jd_terms = [
            term
            for term in analysis.required_skills
            if term.casefold() in selected_terms
        ]
        score -= max(0, len(analysis.required_skills) - len(jd_terms)) * 4
        if len(jd_terms) < len(analysis.required_skills):
            findings.append(
                "Some required JD skills are not backed by selected profile evidence."
            )
            weak_sections.append("JD keyword coverage")
            fixes.append(
                "Add real evidence for missing JD skills before targeting them."
            )
    page_score = _page_fit_score(resume, settings)
    if page_score < 90:
        score -= (90 - page_score) * 0.5
        findings.append(
            "Estimated content density is high for the requested page target."
        )
        weak_sections.append("Page fit")
        fixes.append("Tighten lower-priority bullets or projects.")

    return _report(
        "ats",
        score,
        "ATS readability is strong."
        if score >= 90
        else "ATS readability needs cleanup.",
        weak_sections,
        findings,
        fixes,
    )


def _review_recruiter(
    resume: StructuredResume, analysis: JDAnalysis | None
) -> ResumeReviewerReport:
    findings: list[str] = []
    weak_sections: list[str] = []
    fixes: list[str] = []
    score = 100.0
    summary = resume.summary or ""

    if len(summary.split()) < 8:
        score -= 18
        findings.append("Summary is too thin to communicate role fit quickly.")
        weak_sections.append("Summary")
        fixes.append("Lead with role alignment and confirmed strongest skills.")
    if analysis:
        role_terms = analysis.role_category.replace("_", " ").split()
        if not any(term in summary.casefold() for term in role_terms if len(term) > 2):
            score -= 10
            findings.append("Summary does not clearly echo the target role category.")
            weak_sections.append("Top third")
            fixes.append(
                "Align the summary with the target role using truthful profile evidence."
            )
    if _weak_bullets(resume):
        score -= 12
        findings.append("Some bullets use generic phrasing that weakens hireability.")
        weak_sections.append("Experience bullets")
        fixes.append("Rewrite vague bullets into action, scope, and impact phrasing.")

    return _report(
        "recruiter",
        score,
        "The resume communicates hireability quickly."
        if score >= 90
        else "Recruiter-facing positioning can be sharper.",
        weak_sections,
        findings,
        fixes,
    )


def _review_technical(
    resume: StructuredResume, analysis: JDAnalysis | None
) -> ResumeReviewerReport:
    findings: list[str] = []
    weak_sections: list[str] = []
    fixes: list[str] = []
    score = 100.0
    bullets = _all_bullet_texts(resume)
    tools = _resume_skill_terms(resume)

    contextual_tools = sum(
        1
        for tool in tools
        if any(re.search(rf"\b{re.escape(tool)}\b", bullet, re.I) for bullet in bullets)
    )
    if tools and contextual_tools < min(3, len(tools)):
        score -= 14
        findings.append(
            "Several listed tools are not used in project or experience context."
        )
        weak_sections.append("Technical evidence")
        fixes.append(
            "Prefer skills that also appear in source-backed implementation bullets."
        )
    if BUZZWORD_PATTERN.search(_resume_text(resume)):
        score -= 12
        findings.append(
            "Buzzword-heavy wording appears without implementation evidence."
        )
        weak_sections.append("Technical credibility")
        fixes.append("Replace buzzwords with concrete implementation detail.")
    if analysis and analysis.role_category in {
        "backend_engineer",
        "ai_engineer",
        "agentic_ai_engineer",
    }:
        if not any(_has_implementation_detail(bullet) for bullet in bullets):
            score -= 18
            findings.append(
                "Technical bullets lack concrete implementation detail for the JD role."
            )
            weak_sections.append("Technical depth")
            fixes.append(
                "Use source-backed details about APIs, data flow, validation, RAG, or mobile/backend implementation."
            )

    return _report(
        "technical_hiring_manager",
        score,
        "Technical evidence is credible."
        if score >= 90
        else "Technical evidence needs stronger context.",
        weak_sections,
        findings,
        fixes,
    )


def _review_bullets(resume: StructuredResume) -> ResumeReviewerReport:
    findings: list[str] = []
    weak_sections: list[str] = []
    fixes: list[str] = []
    bullets = _all_bullet_texts(resume)
    score = 100.0

    vague = [bullet for bullet in bullets if WEAK_VERB_PATTERN.search(bullet)]
    repeated = len(bullets) - len({bullet.casefold() for bullet in bullets})
    long_bullets = [bullet for bullet in bullets if len(bullet.split()) > 32]
    missing_outcomes = [
        bullet
        for bullet in bullets
        if not METRIC_PATTERN.search(bullet) and "impact" not in bullet.casefold()
    ]
    weak_starts = [
        bullet for bullet in bullets if not STRONG_VERB_PATTERN.search(bullet)
    ]

    if vague:
        score -= min(30, len(vague) * 10)
        findings.append(
            "Vague verbs detected: worked on/helped with/responsible for/involved in/assisted with/familiar with."
        )
        weak_sections.append("Bullet wording")
        fixes.append(
            "Start bullets with concrete action verbs and source-backed scope."
        )
    if repeated:
        score -= min(20, repeated * 8)
        findings.append("Repeated bullet text detected.")
        weak_sections.append("Bullet repetition")
        fixes.append("Remove duplicate bullets or merge overlapping evidence.")
    if long_bullets:
        score -= min(15, len(long_bullets) * 5)
        findings.append("Some bullets are too long for quick scanning.")
        weak_sections.append("Bullet length")
        fixes.append("Tighten bullets to one action and one impact.")
    if missing_outcomes:
        score -= min(16, len(missing_outcomes) * 4)
        findings.append("Some bullets lack measurable or clearly stated outcomes.")
        weak_sections.append("Bullet outcomes")
        fixes.append(
            "Add real metrics when available, otherwise use careful impact language."
        )
    if weak_starts:
        score -= min(16, len(weak_starts) * 4)
        findings.append("Some bullets do not start with strong action verbs.")
        weak_sections.append("Action verbs")
        fixes.append(
            "Use action verbs such as Built, Delivered, Improved, Reduced, Designed, or Led when true."
        )

    return _report(
        "bullet_quality",
        score,
        "Bullets are action-oriented."
        if score >= 90
        else "Some bullets need stronger action/scope/impact phrasing.",
        weak_sections,
        findings,
        fixes,
    )


def _review_truthfulness(
    resume: StructuredResume,
    profile: MasterProfile,
    analysis: JDAnalysis | None,
    selected: SelectedProfileContent | None,
) -> ResumeReviewerReport:
    supported_terms = _supported_terms(profile, selected)
    unsupported_terms = _unsupported_jd_terms(analysis, supported_terms)
    findings: list[str] = []
    weak_sections: list[str] = []
    fixes: list[str] = []
    score = 100.0
    text = _resume_text(resume)

    inserted_terms = [
        term
        for term in unsupported_terms
        if re.search(rf"\b{re.escape(term)}\b", text, re.I)
    ]
    if inserted_terms:
        score -= min(60, len(inserted_terms) * 20)
        findings.append(
            "Unsupported JD terms found in resume: " + ", ".join(inserted_terms) + "."
        )
        weak_sections.append("Truthfulness")
        fixes.append(
            "Remove unsupported JD skills and add them only after the Master Profile has evidence."
        )

    source_ids = _selected_source_ids(selected)
    unsupported_source_ids = [
        source_id
        for bullet in _all_bullets(resume)
        for source_id in bullet.source_ids
        if source_ids
        and source_id not in source_ids
        and not source_id.startswith("evidence-")
    ]
    if unsupported_source_ids:
        score -= min(25, len(set(unsupported_source_ids)) * 8)
        findings.append(
            "Some bullet source IDs do not map to selected profile content."
        )
        weak_sections.append("Source traceability")
        fixes.append("Keep strong claims traceable to selected profile facts.")

    return _report(
        "truthfulness",
        score,
        "Claims trace back to profile evidence."
        if score >= 95
        else "Unsupported claims must be removed before export.",
        weak_sections,
        findings,
        fixes,
    )


def _remove_unsupported_terms(
    resume: StructuredResume, unsupported_terms: set[str]
) -> list[str]:
    if not unsupported_terms:
        return []
    changes: list[str] = []
    for group in resume.skills:
        original = list(group.skills)
        group.skills = [
            skill
            for skill in group.skills
            if skill.casefold() not in {term.casefold() for term in unsupported_terms}
        ]
        if group.skills != original:
            changes.append("Removed unsupported JD skill from skills section.")
    for project in resume.projects:
        original = list(project.technologies)
        project.technologies = [
            tech
            for tech in project.technologies
            if tech.casefold() not in {term.casefold() for term in unsupported_terms}
        ]
        if project.technologies != original:
            changes.append(f"Removed unsupported tool from project {project.name}.")
    for section_name, bullets in _iter_bullet_lists(resume):
        kept = []
        for bullet in bullets:
            if any(
                re.search(rf"\b{re.escape(term)}\b", bullet.text, re.I)
                for term in unsupported_terms
            ):
                changes.append(
                    f"Removed unsupported JD keyword claim from {section_name}."
                )
                continue
            kept.append(bullet)
        bullets[:] = kept
    if resume.summary:
        summary = resume.summary
        for term in unsupported_terms:
            summary = re.sub(rf"\b{re.escape(term)}\b,?\s*", "", summary, flags=re.I)
        summary = re.sub(r"\s{2,}", " ", summary).strip(" ,")
        if summary != resume.summary:
            resume.summary = summary
            changes.append("Removed unsupported JD keyword from summary.")
    return changes


def _rewrite_bullet_if_safe(bullet: ResumeBulletItem) -> ResumeBulletItem:
    text = bullet.text.strip()
    source_text = next(
        (item.strip() for item in bullet.source_evidence if item.strip()), ""
    )
    candidate = source_text if source_text and WEAK_VERB_PATTERN.search(text) else text
    candidate = WEAK_VERB_PATTERN.sub("Delivered", candidate).strip().rstrip(".")
    if candidate and not STRONG_VERB_PATTERN.search(candidate):
        candidate = f"Delivered {candidate[0].lower()}{candidate[1:]}"
    if (
        candidate
        and not METRIC_PATTERN.search(candidate)
        and "impact" not in candidate.casefold()
    ):
        candidate = f"{candidate} with source-supported technical scope and impact"
    if candidate:
        candidate = f"{candidate}."
    if candidate == text or not candidate:
        return bullet
    return bullet.model_copy(update={"text": candidate})


def _target_summary(
    summary: str, selected: SelectedProfileContent, analysis: JDAnalysis | None
) -> str:
    confirmed = ", ".join(selected.selected_skills[:4])
    role = analysis.role_category.replace("_", " ") if analysis else "target role"
    if not confirmed:
        return summary
    prefix = f"{role.title()} candidate with confirmed {confirmed} experience."
    if summary.startswith(prefix):
        return summary
    return f"{prefix} {summary}".strip()


def _prioritize_resume_content(
    resume: StructuredResume,
    analysis: JDAnalysis | None,
    selected: SelectedProfileContent | None,
    changes: list[str],
) -> None:
    if not analysis:
        return
    jd_terms = {term.casefold() for term in analysis.keywords}

    def project_score(project) -> int:
        text = " ".join(
            [
                project.name,
                *project.technologies,
                *[bullet.text for bullet in project.bullets],
            ]
        )
        return sum(1 for term in jd_terms if term in text.casefold())

    before_projects = [project.name for project in resume.projects]
    resume.projects.sort(key=project_score, reverse=True)
    if [project.name for project in resume.projects] != before_projects:
        changes.append("Reordered projects by JD relevance.")

    if selected:
        selected_skill_order = {
            skill.casefold(): index
            for index, skill in enumerate(selected.selected_skills)
        }
        for group in resume.skills:
            before = list(group.skills)
            group.skills.sort(
                key=lambda skill: selected_skill_order.get(
                    skill.casefold(), len(selected_skill_order)
                )
            )
            if group.skills != before:
                changes.append("Reordered skills by JD relevance.")


def _tighten_for_one_page(resume: StructuredResume) -> list[str]:
    changes: list[str] = []
    while _page_fit_score(resume, JDResumeGenerationSettings()) < 90:
        project = next(
            (item for item in reversed(resume.projects) if len(item.bullets) > 1), None
        )
        if project:
            project.bullets.pop()
            changes.append(
                f"Tightened lower-priority project bullet from {project.name}."
            )
            continue
        experience = next(
            (item for item in reversed(resume.experience) if len(item.bullets) > 1),
            None,
        )
        if experience:
            experience.bullets.pop()
            changes.append(
                f"Tightened lower-priority experience bullet from {experience.title}."
            )
            continue
        break
    return changes


def _supported_terms(
    profile: MasterProfile, selected: SelectedProfileContent | None
) -> set[str]:
    terms = [item for values in profile.skills.values() for item in values]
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
    if selected:
        terms.extend(selected.selected_skills)
        terms.extend(_extract_known_terms(selected.selected_profile_facts))
    return expand_supported_terms(terms)


def _unsupported_jd_terms(
    analysis: JDAnalysis | None, supported_terms: set[str]
) -> set[str]:
    if not analysis:
        return set()
    jd_terms = [
        *analysis.required_skills,
        *analysis.preferred_skills,
        *analysis.tools_platforms_frameworks,
    ]
    unsupported: set[str] = set()
    for term in jd_terms:
        unsupported.update(unsupported_term_components(term, supported_terms))
    return unsupported


def _extract_known_terms(items: list[str]) -> set[str]:
    terms: set[str] = set()
    for item in items:
        for token in re.findall(
            r"[A-Za-z][A-Za-z0-9+#.-]*(?:\s[A-Za-z][A-Za-z0-9+#.-]*)?", item
        ):
            if len(token) > 2:
                terms.add(token.casefold())
    return terms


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


def _has_implementation_detail(text: str) -> bool:
    return bool(
        re.search(
            r"\b(api|rest|sql|query|database|pipeline|rag|embedding|vector|endpoint|validation|mobile|flutter|backend|service)\b",
            text,
            re.I,
        )
    )


def _weak_bullets(resume: StructuredResume) -> list[str]:
    return [
        bullet
        for bullet in _all_bullet_texts(resume)
        if WEAK_VERB_PATTERN.search(bullet)
    ]


def _resume_skill_terms(resume: StructuredResume) -> list[str]:
    return [
        skill for group in resume.skills for skill in group.skills if len(skill) > 1
    ]


def _resume_text(resume: StructuredResume) -> str:
    return render_resume_markdown(resume)


def _all_bullets(resume: StructuredResume) -> list[ResumeBulletItem]:
    return [
        bullet
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
    ]


def _all_bullet_texts(resume: StructuredResume) -> list[str]:
    return [bullet.text for bullet in _all_bullets(resume)]


def _iter_bullet_lists(resume: StructuredResume):
    for item in resume.experience:
        yield f"experience: {item.title}", item.bullets
    for item in resume.projects:
        yield f"project: {item.name}", item.bullets


def _selected_source_ids(selected: SelectedProfileContent | None) -> set[str]:
    if not selected:
        return set()
    ids: set[str] = set()
    for collection in [
        selected.selected_experience,
        selected.selected_projects,
        selected.selected_education,
        selected.selected_certifications,
    ]:
        for item in collection:
            if item.get("id"):
                ids.add(str(item["id"]))
            if item.get("name"):
                ids.add(str(item["name"]))
            if item.get("company"):
                ids.add(str(item["company"]))
    return ids


def _report(
    reviewer: str,
    score: float,
    comment: str,
    weak_sections: list[str],
    findings: list[str],
    fixes: list[str],
) -> ResumeReviewerReport:
    return ResumeReviewerReport(
        reviewer=reviewer,
        score=max(0.0, min(100.0, round(score, 1))),
        comments=[comment],
        weak_sections=_dedupe(weak_sections),
        specific_findings=_dedupe(findings),
        suggested_fixes=_dedupe(fixes),
    )


def _dedupe(items) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if not item:
            continue
        key = str(item).casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(str(item))
    return result
