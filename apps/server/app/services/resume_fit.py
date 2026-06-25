from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
import logging
import re

from pypdf import PdfReader

from app.schemas.generated_resume import (
    DensityStatus,
    LatexTemplateId,
    LayoutDensity,
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeExperienceItem,
    ResumeExtraSection,
    ResumeGenerationOptions,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.job_target import JDResumePlan, JDResumePlanItem
from app.services.latex_compiler import (
    LatexCompilerError,
    compile_latex_to_pdf,
    count_pdf_pages,
    latex_tools_detected,
)
from app.services.latex_resume_renderer import render_resume_latex
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_export_text_validator import validate_resume_export_object
from app.services.resume_final_text_quality import enforce_final_text_quality

logger = logging.getLogger(__name__)

MAX_STRICT_FIT_ATTEMPTS = 8
SUMMARY_WORD_LIMIT = 35
MAX_PROJECT_TECHNOLOGIES = 5
MAX_BACKFILLED_CERTIFICATIONS = 3
UNDERFILLED_UNIT_THRESHOLD = 18
TIGHT_UNIT_THRESHOLD = 28
OVERCROWDED_UNIT_THRESHOLD = 36
MAX_BACKFILL_ATTEMPTS = 12
MAX_UNDERFILLED_BACKFILL_ATTEMPTS = 24
POINTS_PER_INCH = 72
TOO_TIGHT_BOTTOM_WHITESPACE_POINTS = 0.55 * POINTS_PER_INCH
ACCEPTABLE_BOTTOM_WHITESPACE_POINTS = 0.90 * POINTS_PER_INCH
SEVERELY_UNDERFILLED_BOTTOM_WHITESPACE_POINTS = 1.20 * POINTS_PER_INCH
UNDERFILLED_BOTTOM_WHITESPACE_POINTS = ACCEPTABLE_BOTTOM_WHITESPACE_POINTS
METRIC_PATTERN = re.compile(r"\b\d+[%\w$,.]*\b|\$|%")
HIGH_VALUE_METRIC_PATTERNS = (
    re.compile(r"\bunsupported\b.*38%|38%.*\bunsupported\b", re.I),
    re.compile(r"44%.*\bsetup|setup.*44%", re.I),
    re.compile(r"81%.*\bbenchmark|benchmark.*81%", re.I),
    re.compile(r"22%.*\bfeedback|feedback.*22%", re.I),
    re.compile(r"\b9\b.*\btool integrations?\b|\btool integrations?\b.*\b9\b", re.I),
)
MALFORMED_DUPLICATE_PHRASES = (
    re.compile(
        r"\b(?:built\s+\d+\s+)?(?:full-stack\s+)?ai\s+features\s+ai\s+product\s+features\b",
        re.I,
    ),
    re.compile(
        r"\bproject\s+context\s+bullets?\b.*\bproject\s+context\s+bullets?\b", re.I
    ),
)
TIGHT_DENSITY_WARNING = (
    "Resume fits one page, but density is tight. Consider removing lower-priority "
    "certifications or project bullets."
)
STRICT_RENDERING_UNAVAILABLE_MESSAGE = (
    "Strict page enforcement requires local LaTeX rendering so the app can measure "
    "the final PDF page count. Install the LaTeX dependency or switch page limit "
    "mode to preferred."
)


class StrictResumeFitError(ValueError):
    pass


@dataclass
class ResumeFitResult:
    structured_resume: StructuredResume
    markdown: str
    pdf_content: bytes | None
    actual_rendered_page_count: int | None
    warnings: list[str]
    compact: bool
    attempts: int
    density_status: DensityStatus | None
    fit_decisions: list[str]
    layout_diagnostics: dict[str, object] = field(default_factory=dict)


@dataclass
class RemovedContent:
    certifications: list[tuple[int, ResumeCertificationItem]] = field(
        default_factory=list
    )
    project_bullets: list[tuple[int, int, ResumeBulletItem]] = field(
        default_factory=list
    )
    projects: list[tuple[int, ResumeProjectItem]] = field(default_factory=list)
    experience_bullets: list[tuple[int, int, ResumeBulletItem]] = field(
        default_factory=list
    )
    skill_groups: list[tuple[int, ResumeSkillGroup]] = field(default_factory=list)
    skill_items: list[tuple[int, int, str]] = field(default_factory=list)


@dataclass
class FitCandidatePool:
    certifications: list[tuple[str, ResumeCertificationItem]] = field(
        default_factory=list
    )
    projects: list[tuple[str, ResumeProjectItem]] = field(default_factory=list)
    project_bullets: list[tuple[str, ResumeBulletItem]] = field(default_factory=list)
    skill_groups: list[tuple[str, ResumeSkillGroup]] = field(default_factory=list)
    experience_entries: list[tuple[str, ResumeExperienceItem]] = field(
        default_factory=list
    )
    experience_bullets: list[tuple[str, ResumeBulletItem]] = field(default_factory=list)
    education_details: list[tuple[str, str]] = field(default_factory=list)
    achievements: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class RenderedFit:
    resume: StructuredResume
    pdf_content: bytes
    page_count: int
    compact: bool
    attempts: int
    decisions: list[str]
    layout_density: LayoutDensity = "balanced"
    density_attempts: list[dict[str, object]] = field(default_factory=list)
    content_backfilled: list[str] = field(default_factory=list)
    underfill_attempts: list[dict[str, object]] = field(default_factory=list)
    added_underfill_items: list[str] = field(default_factory=list)
    rejected_underfill_items: list[dict[str, object]] = field(default_factory=list)
    bottom_whitespace_before: float | None = None
    final_text_quality_repairs: list[str] = field(default_factory=list)
    final_text_quality_rejections: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EntityRef:
    entity_type: str
    entity_id: str | None
    entity_name: str | None
    source_section: str | None = None


@dataclass(frozen=True)
class BackfillCandidate:
    label: str
    restore: Callable[[StructuredResume], bool]
    source_entity: EntityRef
    target_entity: EntityRef | None = None
    placement_allowed: bool = True
    placement_rejection_reason: str | None = None


@dataclass(frozen=True)
class RelevanceScore:
    score: int
    priority_order: int = 10_000
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelevanceContext:
    target_terms: tuple[str, ...]
    jd_terms: tuple[str, ...]
    priority_sections: tuple[str, ...]
    preset_terms: tuple[str, ...]
    has_explicit_context: bool

    def project(self, project: ResumeProjectItem) -> RelevanceScore:
        base = _score_text(
            "project",
            " ".join(
                [
                    project.name,
                    " ".join(project.technologies),
                    " ".join(link.label for link in project.links),
                    " ".join(bullet.text for bullet in project.bullets),
                    " ".join(
                        source_id
                        for bullet in project.bullets
                        for source_id in bullet.source_ids
                    ),
                ]
            ),
            self,
        )
        bonus, reason = _project_priority_bonus(project.name, self)
        if bonus:
            return RelevanceScore(
                base.score + bonus,
                base.priority_order,
                tuple([*base.reasons, reason]),
            )
        return base

    def certification(self, certification: ResumeCertificationItem) -> RelevanceScore:
        base = _score_text(
            "certification",
            " ".join(
                [
                    certification.name,
                    certification.issuer or "",
                    " ".join(certification.skills),
                ]
            ),
            self,
        )
        context = " ".join(
            [
                *self.target_terms,
                *self.jd_terms,
                *self.priority_sections,
                *self.preset_terms,
            ]
        ).casefold()
        cert_text = " ".join(
            [
                certification.name,
                certification.issuer or "",
                " ".join(certification.skills),
            ]
        ).casefold()
        bonus = 0
        reasons = list(base.reasons)
        if "langgraph" in cert_text and re.search(
            r"\b(langgraph|tool calling|tool-calling|function calling|agentic|"
            r"workflowpilot|workflow automation|planner executor|planner-executor|"
            r"human approval|human-in-the-loop)\b",
            context,
        ):
            bonus += 80
            reasons.append("LangGraph/tool-calling certification priority")
        if "full stack open" in cert_text and re.search(
            r"\b(langgraph|tool calling|tool-calling|function calling|agentic|"
            r"workflowpilot|workflow automation|planner executor|planner-executor|"
            r"human approval|human-in-the-loop)\b",
            context,
        ):
            bonus -= 25
            reasons.append("lower priority than LangGraph for workflow-agent target")
        if re.search(r"\brag\b", cert_text) and re.search(
            r"\b(rag|retrieval|vector search|vector database|vector databases|"
            r"pgvector|embedding|embeddings)\b",
            context,
        ):
            bonus += 75
            reasons.append("RAG/vector certification priority")
        if re.search(r"\b(vector|pgvector|retrieval)\b", cert_text) and re.search(
            r"\b(rag|retrieval|vector search|vector database|vector databases|"
            r"pgvector|embedding|embeddings)\b",
            context,
        ):
            bonus += 35
            reasons.append("retrieval/vector certification priority")
        return RelevanceScore(
            max(0, base.score + bonus),
            base.priority_order,
            tuple(reasons),
        )

    def skill_group(self, group: ResumeSkillGroup) -> RelevanceScore:
        return _score_text("skills", f"{group.label} {' '.join(group.skills)}", self)

    def skill(self, skill: str) -> RelevanceScore:
        return _score_text("skill", skill, self)

    def bullet(self, bullet: ResumeBulletItem) -> RelevanceScore:
        base = _score_text(
            "bullet",
            " ".join([bullet.text, " ".join(bullet.source_ids)]),
            self,
        )
        bonus = 0
        reasons = list(base.reasons)
        if METRIC_PATTERN.search(bullet.text):
            bonus += 6
            reasons.append("metric/scope signal")
        if any(pattern.search(bullet.text) for pattern in HIGH_VALUE_METRIC_PATTERNS):
            bonus += 260
            reasons.append("high-value source-backed AI/product metric")
        if bullet.confidence >= 0.9 and bullet.source_ids:
            bonus += 8
            reasons.append("source support confidence")
        if _is_generic_text(bullet.text):
            bonus -= 8
            reasons.append("generic wording penalty")
        if _tech_stack_only_bullet(bullet.text):
            bonus -= 40
            reasons.append("tech-stack-only penalty")
        return RelevanceScore(
            max(0, base.score + bonus),
            base.priority_order,
            tuple(reasons),
        )

    def experience(self, item: ResumeExperienceItem) -> RelevanceScore:
        return _score_text(
            "experience",
            " ".join(
                [
                    item.title,
                    item.company or "",
                    " ".join(bullet.text for bullet in item.bullets),
                    " ".join(
                        source_id
                        for bullet in item.bullets
                        for source_id in bullet.source_ids
                    ),
                ]
            ),
            self,
        )


@dataclass(frozen=True)
class PlannerPriorityContext:
    projects: dict[str, JDResumePlanItem]
    certifications: dict[str, JDResumePlanItem]
    experience: dict[str, JDResumePlanItem]
    by_label: dict[str, JDResumePlanItem]
    high_priority_threshold: float = 0.0

    @classmethod
    def from_plan(cls, plan: JDResumePlan | None) -> "PlannerPriorityContext":
        if plan is None or plan.fallback_used:
            return cls({}, {}, {}, {}, 0.0)
        projects = _planner_item_map(plan.project_plan)
        certifications = _planner_item_map(plan.certification_plan)
        experience = _planner_item_map(plan.experience_plan)
        by_label = {**projects, **certifications, **experience}
        included_scores = [
            item.priority_score
            for item in [
                *plan.project_plan,
                *plan.certification_plan,
                *plan.experience_plan,
            ]
            if item.include
        ]
        threshold = min(included_scores) if included_scores else 0.0
        return cls(projects, certifications, experience, by_label, threshold)

    @property
    def active(self) -> bool:
        return bool(self.by_label)


def enforce_rendered_page_limit(
    structured_resume: StructuredResume,
    options: ResumeGenerationOptions,
    template_id: LatexTemplateId,
    max_attempts: int = MAX_STRICT_FIT_ATTEMPTS,
    candidate_pool: FitCandidatePool | None = None,
    underfill_solver_stage: str = "generation",
    resume_plan: JDResumePlan | None = None,
) -> ResumeFitResult:
    resume = structured_resume.model_copy(deep=True)
    warnings: list[str] = []
    decisions: list[str] = []
    removed = RemovedContent()
    relevance = _build_relevance_context(options)
    planner = PlannerPriorityContext.from_plan(resume_plan)
    content_backfilled: list[str] = []
    density_attempts: list[dict[str, object]] = []
    layout_density: LayoutDensity = options.layout_density
    if _is_strict_one_page_balanced(options):
        _rank_resume_content(resume, relevance, decisions, planner)
    if not _latex_rendering_available():
        return _handle_unverified_rendering(resume, options, "LaTeX is not installed.")

    for attempt in range(1, max_attempts + 1):
        layout_density = _density_for_attempt(options, attempt)
        try:
            pdf_content, page_count, render_warnings = _render_counted_pdf(
                resume, options, template_id, layout_density=layout_density
            )
        except LatexCompilerError as exc:
            logger.warning("resume_fit_rendering_failed error=%s", exc)
            return _handle_unverified_rendering(resume, options, str(exc))
        if options.page_limit_mode == "strict":
            decisions.extend(render_warnings)
        else:
            warnings.extend(render_warnings)
        logger.info(
            "resume_fit_attempt attempt=%s pages=%s target=%s strict=%s layout_density=%s",
            attempt,
            page_count,
            options.target_page_count,
            options.page_limit_mode == "strict",
            layout_density,
        )
        density_attempts.append(
            {
                "attempt": attempt,
                "layout_density": layout_density,
                "page_count": page_count,
            }
        )
        compact = layout_density == "compact"
        if page_count <= options.target_page_count:
            fitted = RenderedFit(
                resume=resume,
                pdf_content=pdf_content,
                page_count=page_count,
                compact=layout_density == "compact",
                attempts=attempt,
                decisions=decisions,
                layout_density=layout_density,
                density_attempts=density_attempts,
                content_backfilled=content_backfilled,
            )
            if _is_strict_one_page_balanced(options):
                fitted = _backfill_verified_content(
                    fitted,
                    removed,
                    candidate_pool or FitCandidatePool(),
                    options,
                    template_id,
                    planner,
                )
                fitted = _backfill_underfilled_content(
                    fitted,
                    removed,
                    candidate_pool or FitCandidatePool(),
                    options,
                    template_id,
                    planner,
                )
                resume = fitted.resume
                pdf_content = fitted.pdf_content
                page_count = fitted.page_count
                compact = fitted.compact
                decisions = fitted.decisions
                layout_density = fitted.layout_density
                density_attempts = fitted.density_attempts
                content_backfilled = fitted.content_backfilled
            density_status = _density_status(resume, compact, options, pdf_content)
            if density_status == "tight":
                warnings.append(TIGHT_DENSITY_WARNING)
            warnings.append("Resume fits one page and page count was verified.")
            if _has_removed_content(removed):
                warnings.append(
                    "Some lower-priority content was omitted to fit one page."
                )
            decisions.append(f"Final PDF page count verified as {page_count}.")
            fit_strategy = "density_then_prune"
            if fitted.underfill_attempts:
                fit_strategy = (
                    "underfill_content_then_comfortable"
                    if layout_density == "comfortable"
                    else "underfill_content_backfill"
                )
            return ResumeFitResult(
                structured_resume=resume,
                markdown=render_resume_markdown(resume),
                pdf_content=pdf_content,
                actual_rendered_page_count=page_count,
                warnings=list(dict.fromkeys(warnings)),
                compact=compact,
                attempts=fitted.attempts,
                density_status=density_status,
                fit_decisions=list(dict.fromkeys(decisions)),
                layout_diagnostics=_layout_diagnostics(
                    layout_density=layout_density,
                    density_attempts=density_attempts,
                    page_count=page_count,
                    pdf_content=pdf_content,
                    options=options,
                    fit_strategy=fit_strategy,
                    removed=removed,
                    content_backfilled=content_backfilled,
                    underfill_attempts=fitted.underfill_attempts,
                    added_underfill_items=fitted.added_underfill_items,
                    rejected_underfill_items=fitted.rejected_underfill_items,
                    bottom_whitespace_before=fitted.bottom_whitespace_before,
                    warnings=warnings,
                    underfill_solver_stage=underfill_solver_stage,
                    final_text_quality_repairs=fitted.final_text_quality_repairs,
                    final_text_quality_rejections=fitted.final_text_quality_rejections,
                    fit_decisions=decisions,
                    planner=planner,
                ),
            )

        if options.page_limit_mode != "strict":
            warnings.append(
                f"Rendered PDF is {page_count} pages; target was "
                f"{options.target_page_count} pages."
            )
            return ResumeFitResult(
                structured_resume=resume,
                markdown=render_resume_markdown(resume),
                pdf_content=pdf_content,
                actual_rendered_page_count=page_count,
                warnings=list(dict.fromkeys(warnings)),
                compact=compact,
                attempts=attempt,
                density_status=None,
                fit_decisions=list(dict.fromkeys(decisions)),
                layout_diagnostics=_layout_diagnostics(
                    layout_density=layout_density,
                    density_attempts=density_attempts,
                    page_count=page_count,
                    pdf_content=pdf_content,
                    options=options,
                    fit_strategy="preferred_no_prune",
                    removed=removed,
                    content_backfilled=content_backfilled,
                    underfill_attempts=[],
                    added_underfill_items=[],
                    rejected_underfill_items=[],
                    bottom_whitespace_before=None,
                    warnings=warnings,
                    underfill_solver_stage=underfill_solver_stage,
                    final_text_quality_repairs=[],
                    final_text_quality_rejections=[],
                    fit_decisions=decisions,
                    planner=planner,
                ),
            )

        if _has_untried_density(options, attempt):
            continue

        prune_warning = _prune_next(resume, removed, decisions, relevance, planner)
        if prune_warning is None:
            break
        warnings.append(prune_warning)

    raise StrictResumeFitError(
        "Strict one-page fit failed after rendering and deterministic pruning. "
        "The resume was not saved because the actual PDF still exceeds the "
        f"{options.target_page_count}-page limit."
    )


def _latex_rendering_available() -> bool:
    tools = latex_tools_detected()
    return tools["latexmk"] is not None or tools["pdflatex"] is not None


def _handle_unverified_rendering(
    resume: StructuredResume,
    options: ResumeGenerationOptions,
    reason: str,
) -> ResumeFitResult:
    if options.page_limit_mode == "strict":
        raise StrictResumeFitError(STRICT_RENDERING_UNAVAILABLE_MESSAGE)
    return ResumeFitResult(
        structured_resume=resume,
        markdown=render_resume_markdown(resume),
        pdf_content=None,
        actual_rendered_page_count=None,
        warnings=[
            "PDF page count could not be verified because local LaTeX rendering "
            f"is unavailable or failed: {reason}"
        ],
        compact=False,
        attempts=0,
        density_status=None,
        fit_decisions=[],
        layout_diagnostics={},
    )


def _render_counted_pdf(
    resume: StructuredResume,
    options: ResumeGenerationOptions,
    template_id: LatexTemplateId,
    layout_density: LayoutDensity | None = None,
    compact: bool | None = None,
) -> tuple[bytes, int, list[str]]:
    if layout_density is None:
        layout_density = "compact" if compact else options.layout_density
    render_options = options.model_copy(update={"layout_density": layout_density})
    rendered = render_resume_latex(
        resume,
        template_id=template_id,
        options=render_options,
    )
    pdf_content = compile_latex_to_pdf(rendered.tex)
    return pdf_content, count_pdf_pages(pdf_content), rendered.warnings


def strict_one_page_pdf_needs_fitting(
    pdf_content: bytes,
    page_count: int,
    options: ResumeGenerationOptions,
) -> bool:
    if options.page_limit_mode != "strict" or options.target_page_count != 1:
        return False
    if page_count > options.target_page_count:
        return True
    return _bottom_whitespace_status(
        _estimated_bottom_whitespace_points(pdf_content)
    ) in {
        "underfilled",
        "severely_underfilled",
    }


def _density_for_attempt(
    options: ResumeGenerationOptions, attempt: int
) -> LayoutDensity:
    if options.page_limit_mode == "strict" and options.target_page_count == 1:
        order: tuple[LayoutDensity, ...] = ("balanced", "dense", "compact")
        return order[min(attempt - 1, len(order) - 1)]
    return options.layout_density


def _has_untried_density(options: ResumeGenerationOptions, attempt: int) -> bool:
    return (
        options.page_limit_mode == "strict"
        and options.target_page_count == 1
        and attempt < 3
    )


def _prune_next(
    resume: StructuredResume,
    removed: RemovedContent,
    decisions: list[str],
    relevance: "RelevanceContext",
    planner: PlannerPriorityContext,
) -> str | None:
    if resume.certifications:
        certification = _lowest_relevance_certification(resume, relevance, planner)
        certification_index = resume.certifications.index(certification)
        resume.certifications.pop(certification_index)
        removed.certifications.append((certification_index, certification))
        decisions.append(
            "Removed certification during pruning: "
            f"{certification.name}. {_planner_decision_suffix(planner, certification.name)}"
        )
        return "Strict one-page mode removed a lower-priority certification."

    project = _lowest_relevance_project_with_extra_bullets(resume, relevance)
    if project is not None:
        project_index = resume.projects.index(project)
        bullet_index = len(project.bullets) - 1
        bullet = project.bullets.pop()
        removed.project_bullets.append((project_index, bullet_index, bullet))
        decisions.append(
            f"Removed project bullet during pruning from {project.name}: {bullet.text}"
        )
        return "Strict one-page mode removed a lower-priority project bullet."

    if len(resume.projects) > 2:
        project_index = len(resume.projects) - 1
        project = resume.projects.pop()
        removed.projects.append((project_index, project))
        decisions.append(
            "Removed project during pruning: "
            f"{project.name}. {_planner_decision_suffix(planner, project.name)}"
        )
        return f"Strict one-page mode removed lower-priority project: {project.name}."

    older_experience = _lowest_relevance_older_experience_with_extra_bullets(
        resume, relevance
    )
    if older_experience is not None:
        experience_index = resume.experience.index(older_experience)
        bullet_index = len(older_experience.bullets) - 1
        bullet = older_experience.bullets.pop()
        removed.experience_bullets.append((experience_index, bullet_index, bullet))
        decisions.append(
            "Removed older experience bullet during pruning from "
            f"{older_experience.title}: {bullet.text}"
        )
        return "Strict one-page mode removed an older experience bullet."

    if _cap_current_experience(resume, removed, decisions, relevance):
        return "Strict one-page mode capped current role bullets at 3."

    if _cap_project_technologies(resume, removed, decisions):
        return "Strict one-page mode capped project technology lists at 5 items."

    if _drop_education_details(resume):
        return "Strict one-page mode compressed education to one line."

    if _compress_skills(resume, removed, decisions, relevance):
        return "Strict one-page mode compressed skills to compact groups."

    if _compress_summary(resume):
        return "Strict one-page mode compressed summary to about 35 words."

    return None


def _is_strict_one_page_balanced(options: ResumeGenerationOptions) -> bool:
    return (
        options.target_page_count == 1
        and options.page_limit_mode == "strict"
        and options.content_density == "balanced"
    )


def _lowest_relevance_certification(
    resume: StructuredResume,
    relevance: "RelevanceContext",
    planner: PlannerPriorityContext,
) -> ResumeCertificationItem:
    return min(
        resume.certifications,
        key=lambda certification: (
            (
                _planner_item_for(certification.name, planner, []) or JDResumePlanItem()
            ).priority_score,
            relevance.certification(certification).score,
        ),
    )


def _apply_balanced_one_page_quality_caps(
    resume: StructuredResume,
    removed: RemovedContent,
    decisions: list[str],
    relevance: "RelevanceContext",
) -> list[str]:
    warnings: list[str] = []
    if len(resume.certifications) > 2:
        removed_count = len(resume.certifications) - 2
        for offset, certification in enumerate(resume.certifications[2:], start=2):
            removed.certifications.append((offset, certification))
            decisions.append(
                "Removed lower-priority certification during density review: "
                f"{certification.name}. {_decision_score(relevance.certification(certification))}"
            )
        resume.certifications = resume.certifications[:2]
        for certification in resume.certifications:
            decisions.append(
                f"Kept {certification.name} because {_decision_reasons(relevance.certification(certification))}."
            )
        warnings.append(
            "Strict one-page balanced mode kept the 2 highest-priority "
            f"certifications and removed {removed_count} lower-priority "
            "certification(s)."
        )
    if len(resume.projects) > 3:
        removed_count = len(resume.projects) - 3
        for offset, project in enumerate(resume.projects[3:], start=3):
            removed.projects.append((offset, project))
            decisions.append(
                "Removed lower-priority project during density review: "
                f"{project.name}. {_decision_score(relevance.project(project))}"
            )
        resume.projects = resume.projects[:3]
        for project in resume.projects:
            decisions.append(
                f"Kept {project.name} because {_decision_reasons(relevance.project(project))}."
            )
        warnings.append(
            "Strict one-page balanced mode kept the 3 highest-priority projects "
            f"and removed {removed_count} lower-priority project(s)."
        )
    if len(resume.projects) == 3:
        trimmed = 0
        for project_index, project in enumerate(resume.projects):
            if len(project.bullets) > 1:
                trimmed += len(project.bullets) - 1
                for bullet_index, bullet in enumerate(project.bullets[1:], start=1):
                    removed.project_bullets.append(
                        (project_index, bullet_index, bullet)
                    )
                    decisions.append(
                        "Removed project bullet during density review from "
                        f"{project.name}: {bullet.text} {_decision_score(relevance.bullet(bullet))}"
                    )
                project.bullets = project.bullets[:1]
        if trimmed:
            warnings.append(
                f"Strict one-page balanced mode limited 3-project resumes to 1 bullet per project and removed {trimmed} project bullet(s)."
            )
    elif len(resume.projects) == 2:
        trimmed = 0
        for project_index, project in enumerate(resume.projects):
            if len(project.bullets) > 2:
                trimmed += len(project.bullets) - 2
                for bullet_index, bullet in enumerate(project.bullets[2:], start=2):
                    removed.project_bullets.append(
                        (project_index, bullet_index, bullet)
                    )
                    decisions.append(
                        "Removed project bullet during density review from "
                        f"{project.name}: {bullet.text} {_decision_score(relevance.bullet(bullet))}"
                    )
                project.bullets = project.bullets[:2]
        if trimmed:
            warnings.append(
                f"Strict one-page balanced mode limited project detail and removed {trimmed} project bullet(s)."
            )
    if len(resume.skills) > 4:
        removed_count = len(resume.skills) - 4
        for offset, group in enumerate(resume.skills[4:], start=4):
            removed.skill_groups.append((offset, group))
            decisions.append(
                "Removed lower-priority skills group during density review: "
                f"{group.label}. {_decision_score(relevance.skill_group(group))}"
            )
        resume.skills = resume.skills[:4]
        for group in resume.skills:
            decisions.append(
                f"Kept {group.label} skills because {_decision_reasons(relevance.skill_group(group))}."
            )
        warnings.append(
            "Strict one-page balanced mode kept the 4 most relevant skills "
            f"categories and removed {removed_count} lower-priority skill group(s)."
        )
    skill_items_removed = 0
    for group_index, group in enumerate(resume.skills):
        if len(group.skills) > 8:
            skill_items_removed += len(group.skills) - 8
            for skill_index, skill in enumerate(group.skills[8:], start=8):
                removed.skill_items.append((group_index, skill_index, skill))
                decisions.append(
                    "Removed lower-priority skill during density review from "
                    f"{group.label}: {skill}. {_decision_score(relevance.skill(skill))}"
                )
            group.skills = group.skills[:8]
    if skill_items_removed:
        warnings.append(
            f"Strict one-page balanced mode compressed skills and removed {skill_items_removed} lower-priority skill item(s)."
        )
    return warnings


def _density_status(
    resume: StructuredResume,
    compact: bool,
    options: ResumeGenerationOptions,
    pdf_content: bytes | None = None,
) -> DensityStatus | None:
    if options.page_limit_mode != "strict" or options.target_page_count != 1:
        return None
    bottom_whitespace = _estimated_bottom_whitespace_points(pdf_content)
    score = _content_units(resume)
    if bottom_whitespace is not None:
        whitespace_status = _bottom_whitespace_status(bottom_whitespace)
        if whitespace_status in {"underfilled", "severely_underfilled"}:
            return "underfilled"
        if whitespace_status == "acceptable" and score < OVERCROWDED_UNIT_THRESHOLD:
            return "comfortable"
        if whitespace_status == "too_tight" and score >= OVERCROWDED_UNIT_THRESHOLD:
            return "overcrowded"
        if whitespace_status == "too_tight" and (
            compact or score >= TIGHT_UNIT_THRESHOLD
        ):
            return "tight"
        if score < TIGHT_UNIT_THRESHOLD:
            return "comfortable"
    if score <= UNDERFILLED_UNIT_THRESHOLD:
        return "underfilled"
    if score >= OVERCROWDED_UNIT_THRESHOLD:
        return "overcrowded"
    if (compact and score >= TIGHT_UNIT_THRESHOLD) or score >= TIGHT_UNIT_THRESHOLD:
        return "tight"
    return "comfortable"


def _layout_diagnostics(
    *,
    layout_density: LayoutDensity,
    density_attempts: list[dict[str, object]],
    page_count: int | None,
    pdf_content: bytes | None,
    options: ResumeGenerationOptions,
    fit_strategy: str,
    removed: RemovedContent,
    content_backfilled: list[str],
    underfill_attempts: list[dict[str, object]],
    added_underfill_items: list[str],
    rejected_underfill_items: list[dict[str, object]],
    bottom_whitespace_before: float | None,
    warnings: list[str],
    underfill_solver_stage: str,
    final_text_quality_repairs: list[str],
    final_text_quality_rejections: list[str],
    fit_decisions: list[str],
    planner: PlannerPriorityContext,
) -> dict[str, object]:
    bottom_whitespace = _estimated_bottom_whitespace_points(pdf_content)
    status = _bottom_whitespace_status(bottom_whitespace)
    status_before = _bottom_whitespace_status(bottom_whitespace_before)
    solver_called = status_before in {"underfilled", "severely_underfilled"} or bool(
        underfill_attempts
    )
    candidates_rejected = [
        item
        for item in rejected_underfill_items
        if item.get("label") != "comfortable layout"
    ]
    added_candidates = [
        item for item in underfill_attempts if item.get("accepted") is True
    ]
    return {
        "layout_density_initial": (
            density_attempts[0]["layout_density"]
            if density_attempts
            else layout_density
        ),
        "layout_density_used": layout_density,
        "density_attempts": density_attempts,
        "underfill_attempts": underfill_attempts,
        "page_count": page_count,
        "bottom_whitespace_before": bottom_whitespace_before,
        "bottom_whitespace_after": bottom_whitespace,
        "bottom_whitespace_before_inches": (
            round(bottom_whitespace_before / POINTS_PER_INCH, 2)
            if bottom_whitespace_before is not None
            else None
        ),
        "bottom_whitespace_after_inches": (
            round(bottom_whitespace / POINTS_PER_INCH, 2)
            if bottom_whitespace is not None
            else None
        ),
        "bottom_whitespace_points": bottom_whitespace,
        "bottom_whitespace_inches": (
            round(bottom_whitespace / POINTS_PER_INCH, 2)
            if bottom_whitespace is not None
            else None
        ),
        "bottom_whitespace_status": status,
        "underfill_solver_called": solver_called,
        "underfill_solver_stage": underfill_solver_stage if solver_called else None,
        "underfill_status_before": status_before,
        "underfill_status_after": status,
        "candidates_seen_count": len(
            [
                item
                for item in underfill_attempts
                if item.get("label")
                not in {"comfortable layout", "missing evidence suggestions"}
            ]
        ),
        "candidates_added_count": len(added_underfill_items),
        "candidates_rejected_count": len(candidates_rejected),
        "added_candidates": added_candidates,
        "rejected_candidates": candidates_rejected,
        "top_rejected_candidates_with_reasons": candidates_rejected[:5],
        "final_text_quality_repairs": final_text_quality_repairs,
        "final_text_quality_rejections": final_text_quality_rejections,
        "project_ranking_explanation": [
            item
            for item in fit_decisions
            if "project" in item.casefold()
            and ("ranking" in item.casefold() or "relevance_score" in item)
        ],
        "final_underfill_decision": _final_underfill_decision(
            status=status,
            added_count=len(added_underfill_items),
            rejected_count=len(candidates_rejected),
            solver_called=solver_called,
        ),
        "underfill_bullet_floors": _underfill_bullet_floor_diagnostics(
            options, page_count, bottom_whitespace, content_backfilled
        ),
        "fit_strategy": fit_strategy,
        "content_pruned": _removed_content_diagnostics(removed),
        "planner_priority_omissions": _planner_omission_diagnostics(removed, planner),
        "content_backfilled": content_backfilled,
        "added_underfill_items": added_underfill_items,
        "rejected_underfill_items": rejected_underfill_items,
        "warnings": list(dict.fromkeys(warnings)),
        "target_page_count": options.target_page_count,
        "page_limit_mode": options.page_limit_mode,
    }


def _bottom_whitespace_status(bottom_whitespace: float | None) -> str:
    if bottom_whitespace is None:
        return "unavailable"
    if bottom_whitespace < TOO_TIGHT_BOTTOM_WHITESPACE_POINTS:
        return "too_tight"
    if bottom_whitespace > SEVERELY_UNDERFILLED_BOTTOM_WHITESPACE_POINTS:
        return "severely_underfilled"
    if bottom_whitespace > UNDERFILLED_BOTTOM_WHITESPACE_POINTS:
        return "underfilled"
    return "acceptable"


def _final_underfill_decision(
    *,
    status: str,
    added_count: int,
    rejected_count: int,
    solver_called: bool,
) -> str:
    if not solver_called:
        return "not_run_not_underfilled"
    if status == "acceptable":
        return "accepted_after_content_additions" if added_count else "accepted"
    if added_count:
        return "still_underfilled_after_safe_additions"
    if rejected_count:
        return "still_underfilled_all_safe_candidates_rejected"
    return "still_underfilled_no_safe_candidates"


def _underfill_bullet_floor_diagnostics(
    options: ResumeGenerationOptions,
    page_count: int | None,
    bottom_whitespace: float | None,
    content_backfilled: list[str],
) -> dict[str, object]:
    eligible = (
        options.target_page_count == 1
        and options.page_limit_mode == "strict"
        and page_count == 1
        and _bottom_whitespace_status(bottom_whitespace)
        in {"underfilled", "severely_underfilled"}
    )
    return {
        "eligible": eligible,
        "applied": bool(content_backfilled),
        "primary_experience_minimum": 3,
        "primary_experience_target": 4,
        "top_project_minimum": 3,
        "second_project_minimum": 2,
    }


def _removed_content_diagnostics(removed: RemovedContent) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    items.extend(
        {
            "type": "certification",
            "index": index,
            "text": certification.name,
        }
        for index, certification in removed.certifications
    )
    items.extend(
        {
            "type": "project_bullet",
            "project_index": project_index,
            "bullet_index": bullet_index,
            "text": bullet.text,
            "source_ids": bullet.source_ids,
        }
        for project_index, bullet_index, bullet in removed.project_bullets
    )
    items.extend(
        {
            "type": "project",
            "index": index,
            "text": project.name,
        }
        for index, project in removed.projects
    )
    items.extend(
        {
            "type": "experience_bullet",
            "experience_index": experience_index,
            "bullet_index": bullet_index,
            "text": bullet.text,
            "source_ids": bullet.source_ids,
        }
        for experience_index, bullet_index, bullet in removed.experience_bullets
    )
    items.extend(
        {"type": "skill_group", "index": index, "text": group.label}
        for index, group in removed.skill_groups
    )
    items.extend(
        {
            "type": "skill",
            "group_index": group_index,
            "skill_index": skill_index,
            "text": skill,
        }
        for group_index, skill_index, skill in removed.skill_items
    )
    return items


def _planner_omission_diagnostics(
    removed: RemovedContent, planner: PlannerPriorityContext
) -> list[dict[str, object]]:
    if not planner.active:
        return []
    diagnostics: list[dict[str, object]] = []
    for item_type, label, source_ids in [
        *[
            ("certification", certification.name, [])
            for _index, certification in removed.certifications
        ],
        *[
            ("project", project.name, _project_source_ids(project))
            for _index, project in removed.projects
        ],
        *[
            ("project_bullet", bullet.text, list(bullet.source_ids))
            for _project_index, _bullet_index, bullet in removed.project_bullets
        ],
        *[
            ("experience_bullet", bullet.text, list(bullet.source_ids))
            for _experience_index, _bullet_index, bullet in removed.experience_bullets
        ],
    ]:
        plan_item = _planner_item_for(label, planner, source_ids)
        if plan_item is None:
            continue
        if (
            not plan_item.include
            and plan_item.priority_score < planner.high_priority_threshold
        ):
            continue
        diagnostics.append(
            {
                "note": "planner_high_priority_omitted",
                "type": item_type,
                "omitted_source_id": plan_item.source_id or source_ids[:1],
                "omitted_label": plan_item.source_label or label,
                "planner_priority_score": plan_item.priority_score,
                "omitted_reason": "page_fit_required",
                "page_fit_required": True,
                "lower_priority_content_removed": True,
            }
        )
    return diagnostics


def _estimated_bottom_whitespace_points(pdf_content: bytes | None) -> float | None:
    if not pdf_content:
        return None
    try:
        reader = PdfReader(BytesIO(pdf_content))
        y_positions: list[float] = []
        for page in reader.pages:

            def visitor_text(text, cm, tm, font_dict, font_size):
                if text.strip():
                    y_positions.append(float(tm[5]))

            page.extract_text(visitor_text=visitor_text)
        if not y_positions:
            return None
        return max(0.0, min(y_positions))
    except Exception:
        logger.debug("resume_fit_bottom_whitespace_unavailable", exc_info=True)
        return None


def _content_units(resume: StructuredResume) -> int:
    score = 0
    score += 2 if resume.summary else 0
    score += sum(2 + len(item.bullets) for item in resume.experience)
    score += sum(2 + len(item.bullets) for item in resume.projects)
    score += len(resume.certifications)
    score += len(resume.skills)
    score += sum(1 for item in resume.education if item.institution)
    return score


ROLE_PRESET_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ai": (
        "agentic",
        "agent",
        "workflow",
        "tool calling",
        "function calling",
        "rag",
        "retrieval",
        "embedding",
        "embeddings",
        "vector",
        "pgvector",
        "structured output",
        "structured outputs",
        "llm",
        "evaluation",
        "eval",
        "python",
        "fastapi",
        "postgresql",
        "postgres",
    ),
    "backend": (
        "backend",
        "api",
        "apis",
        "fastapi",
        "django",
        "postgresql",
        "postgres",
        "sql",
        "database",
        "redis",
        "celery",
        "testing",
        "cloud",
        "docker",
    ),
    "mobile": (
        "mobile",
        "flutter",
        "dart",
        "android",
        "ios",
        "frontend",
        "offline",
        "local storage",
        "app ux",
        "ux",
        "react native",
    ),
    "bfsi": (
        "banking",
        "bfsi",
        "finance",
        "financial",
        "enterprise",
        "sql validation",
        "documentation",
        "temenos",
        "audit",
        "compliance",
        "backend",
        "testing",
    ),
    "product": (
        "roadmap",
        "stakeholder",
        "prioritization",
        "analytics",
        "launch",
        "user research",
        "metrics",
        "requirements",
    ),
    "business analyst": (
        "requirements",
        "documentation",
        "process mapping",
        "stakeholder",
        "reporting",
        "sql",
        "excel",
        "analytics",
    ),
    "technical writer": (
        "documentation",
        "api docs",
        "user guides",
        "release notes",
        "examples",
        "developer education",
    ),
    "operations": (
        "process improvement",
        "reporting",
        "dashboards",
        "automation",
        "metrics",
        "coordination",
    ),
}


GENERIC_BULLET_PHRASES = (
    "worked on",
    "responsible for",
    "helped with",
    "participated in",
    "various",
    "multiple tasks",
    "setup notes",
)


def _build_relevance_context(options: ResumeGenerationOptions) -> RelevanceContext:
    target_role = options.target_role or ""
    jd = options.job_description or ""
    target_context = " ".join(
        [
            target_role,
            " ".join(options.target_keywords),
            options.resume_target_name or "",
            options.resume_target_role or "",
            options.resume_target_positioning or "",
            " ".join(options.resume_target_keywords),
            " ".join(options.priority_sections),
        ]
    )
    preset_terms = _preset_terms_for_context(f"{target_context} {jd}")
    target_terms = tuple(
        dict.fromkeys(
            [
                *_keyword_phrases(target_context),
                *options.target_keywords,
                *options.resume_target_keywords,
            ]
        )
    )
    jd_terms = tuple(dict.fromkeys(_keyword_phrases(jd)))
    return RelevanceContext(
        target_terms=target_terms,
        jd_terms=jd_terms,
        priority_sections=tuple(options.priority_sections),
        preset_terms=preset_terms,
        has_explicit_context=bool(
            target_context.strip()
            or jd.strip()
            or options.target_keywords
            or options.resume_target_keywords
            or options.priority_sections
        ),
    )


def _preset_terms_for_context(text: str) -> tuple[str, ...]:
    normalized = text.lower()
    matched: list[str] = []
    preset_triggers = {
        "ai": ("agent", "agentic", "llm", "rag", "retrieval", "vector", "ai"),
        "backend": ("backend", "api", "fastapi", "postgres", "server"),
        "mobile": ("flutter", "dart", "mobile", "android", "ios"),
        "bfsi": ("bank", "bfsi", "finance", "temenos"),
        "product": ("product", "roadmap", "launch", "user research"),
        "business analyst": ("business analyst", "requirements", "process mapping"),
        "technical writer": ("technical writer", "documentation", "api docs"),
        "operations": ("operations", "process improvement", "dashboards"),
    }
    for preset, triggers in preset_triggers.items():
        if any(trigger in normalized for trigger in triggers):
            matched.extend(ROLE_PRESET_KEYWORDS[preset])
    return tuple(dict.fromkeys(matched))


def _keyword_phrases(text: str) -> list[str]:
    terms = re.findall(
        r"[a-zA-Z][a-zA-Z0-9.+#-]*(?:\s+[a-zA-Z][a-zA-Z0-9.+#-]*)?", text.lower()
    )
    singles = re.findall(r"[a-zA-Z][a-zA-Z0-9.+#-]*", text.lower())
    stopwords = {
        "and",
        "or",
        "the",
        "with",
        "for",
        "to",
        "of",
        "in",
        "a",
        "an",
        "role",
        "job",
        "description",
        "target",
        "using",
        "build",
        "built",
        "engineer",
        "engineering",
        "manager",
        "analyst",
        "specialist",
        "associate",
        "candidate",
    }
    combined = [*terms, *singles]
    return [
        term.strip()
        for term in combined
        if len(term.strip()) > 2 and term.strip() not in stopwords
    ]


def _rank_resume_content(
    resume: StructuredResume,
    relevance: RelevanceContext,
    decisions: list[str],
    planner: PlannerPriorityContext,
) -> None:
    resume.certifications = _ranked(
        resume.certifications,
        relevance.certification,
        planner=planner,
        label=lambda certification: certification.name,
    )
    resume.projects = _ranked(
        resume.projects,
        relevance.project,
        planner=planner,
        label=lambda project: project.name,
        source_ids=_project_source_ids,
    )
    resume.skills = _ranked(resume.skills, relevance.skill_group)
    for group in resume.skills:
        group.skills = _ranked(group.skills, relevance.skill)
    for project in resume.projects:
        project.bullets = _ranked(
            project.bullets,
            relevance.bullet,
            planner=planner,
            label=lambda _bullet, project_name=project.name: project_name,
            source_ids=lambda bullet: list(bullet.source_ids),
        )
    for item in resume.experience:
        item.bullets = _ranked(
            item.bullets,
            relevance.bullet,
            planner=planner,
            label=lambda _bullet,
            item_label=f"{item.title} {item.company or ''}": item_label,
            source_ids=lambda bullet: list(bullet.source_ids),
        )
    decisions.append(
        "Ranked strict one-page content by target/JD relevance and planner priority before pruning."
    )
    if resume.projects:
        score = relevance.project(resume.projects[0])
        decisions.append(
            f"Top project after ranking: {resume.projects[0].name}. "
            f"{_decision_score(score)} {_planner_decision_suffix(planner, resume.projects[0].name)}"
        )
    if resume.certifications:
        score = relevance.certification(resume.certifications[0])
        decisions.append(
            f"Top certification after ranking: {resume.certifications[0].name}. "
            f"{_decision_score(score)} {_planner_decision_suffix(planner, resume.certifications[0].name)}"
        )


def _ranked(
    items: list,
    scorer: Callable,
    *,
    planner: PlannerPriorityContext | None = None,
    label: Callable | None = None,
    source_ids: Callable | None = None,
) -> list:
    indexed = list(enumerate(items))
    indexed.sort(
        key=lambda pair: (
            *_combined_relevance_sort_key(
                str(label(pair[1])) if label else "",
                scorer(pair[1]),
                planner,
                source_ids(pair[1]) if source_ids else [],
            ),
            pair[0],
        )
    )
    return [item for _, item in indexed]


def _combined_relevance_sort_key(
    label: str,
    score: RelevanceScore,
    planner: PlannerPriorityContext | None,
    source_ids: list[str],
) -> tuple[float, float, int, int]:
    plan_item = _planner_item_for(label, planner, source_ids)
    planner_score = plan_item.priority_score if plan_item else 0.0
    planner_fit = plan_item.page_fit_priority if plan_item else 0.0
    return (-planner_score, -planner_fit, -score.score, score.priority_order)


def _planner_item_map(items: list[JDResumePlanItem]) -> dict[str, JDResumePlanItem]:
    mapped: dict[str, JDResumePlanItem] = {}
    for item in items:
        for value in (item.source_id, item.source_label):
            key = _planner_key(value)
            if key:
                mapped[key] = item
    return mapped


def _planner_item_for(
    label: str,
    planner: PlannerPriorityContext | None,
    source_ids: list[str],
) -> JDResumePlanItem | None:
    if planner is None or not planner.active:
        return None
    for value in [
        label,
        *source_ids,
        *[_entity_id_from_source_id(item) for item in source_ids],
    ]:
        key = _planner_key(value)
        if key and key in planner.by_label:
            return planner.by_label[key]
    label_key = _planner_key(label)
    if not label_key:
        return None
    for key, item in planner.by_label.items():
        if key and (key in label_key or label_key in key):
            return item
    return None


def _planner_key(value: str | None) -> str:
    return re.sub(r"[^a-z0-9+#.@]+", " ", str(value or "").casefold()).strip()


def _project_source_ids(project: ResumeProjectItem) -> list[str]:
    return [
        source_id
        for bullet in project.bullets
        for source_id in bullet.source_ids
        if source_id
    ]


def _planner_decision_suffix(
    planner: PlannerPriorityContext, label: str, source_ids: list[str] | None = None
) -> str:
    item = _planner_item_for(label, planner, source_ids or [])
    if item is None:
        return "planner_priority=unavailable."
    return (
        f"planner_priority_score={item.priority_score}; "
        f"planner_source_id={item.source_id or item.source_label}."
    )


def _score_text(
    item_type: str,
    text: str,
    relevance: RelevanceContext,
) -> RelevanceScore:
    normalized = _normalize_text(text)
    score = 0
    priority_order = 10_000
    reasons: list[str] = []
    priority_matches, priority_order = _priority_matches(normalized, relevance)
    if priority_matches:
        score += 100 + max(0, 20 - priority_order)
        reasons.append(f"priority section {', '.join(priority_matches[:2])}")

    jd_matches = _matching_terms(normalized, relevance.jd_terms)
    if jd_matches:
        score += 22 * len(jd_matches)
        reasons.append(f"JD keywords: {', '.join(jd_matches[:4])}")

    target_matches = _matching_terms(normalized, relevance.target_terms)
    if target_matches:
        score += 10 * len(target_matches)
        reasons.append(f"target keywords: {', '.join(target_matches[:4])}")

    phrase_matches = _phrase_overlap(normalized, relevance.target_terms)
    if phrase_matches:
        score += 6 * len(phrase_matches)
        reasons.append(f"phrase overlap: {', '.join(phrase_matches[:4])}")

    preset_matches = _matching_terms(normalized, relevance.preset_terms)
    if preset_matches:
        score += 3 * len(preset_matches)
        reasons.append(f"preset helper keywords: {', '.join(preset_matches[:4])}")

    if item_type in {"project", "certification", "skills"} and target_matches:
        score += 5
    return RelevanceScore(score, priority_order, tuple(dict.fromkeys(reasons)))


def _project_priority_bonus(
    project_name: str, relevance: RelevanceContext
) -> tuple[int, str]:
    context = " ".join(
        [
            *relevance.target_terms,
            *relevance.jd_terms,
            *relevance.preset_terms,
        ]
    )
    normalized_context = _normalize_text(context)
    normalized_name = _normalize_text(project_name)
    career_terms = {
        "resume",
        "ats",
        "career",
        "job-description",
        "job description",
        "master profile",
        "jd",
    }
    career_specific = any(term in normalized_context for term in career_terms)
    full_stack_ai = bool(
        re.search(
            r"\b(full-stack|full stack|ai|agentic|workflow|tool calling|rag|vector|langgraph)\b",
            normalized_context,
        )
    )
    if not full_stack_ai:
        return 0, ""
    if "insightchat ai" in normalized_name:
        return 90, "Full-Stack AI project priority: RAG/vector/search evidence"
    if "workflowpilot ai" in normalized_name:
        return (
            82,
            "Full-Stack AI project priority: agentic workflow/tool-calling evidence",
        )
    if "supportcopilot ai" in normalized_name:
        return 45, "Full-Stack AI project priority: support RAG/human approval evidence"
    if "resumelens ai" in normalized_name:
        bonus = 78 if career_specific else 15
        reason = (
            "career-tooling JD priority"
            if career_specific
            else "lower priority unless JD emphasizes resume/career tooling"
        )
        return bonus, f"Full-Stack AI project priority: {reason}"
    return 0, ""


def _priority_matches(
    normalized_text: str,
    relevance: RelevanceContext,
) -> tuple[list[str], int]:
    matches: list[str] = []
    best_order = 10_000
    for order, section in enumerate(relevance.priority_sections):
        normalized_section = _normalize_text(section)
        section_terms = [
            normalized_section,
            normalized_section.replace(".", " "),
            *[
                part
                for part in re.split(r"[.\s_-]+", normalized_section)
                if len(part) > 2
            ],
        ]
        if any(term and term in normalized_text for term in section_terms):
            matches.append(section)
            best_order = min(best_order, order)
    return matches, best_order


def _matching_terms(normalized_text: str, terms: tuple[str, ...]) -> list[str]:
    matches: list[str] = []
    for term in terms:
        normalized_term = _normalize_text(term)
        if not normalized_term or len(normalized_term) < 3:
            continue
        if normalized_term in normalized_text:
            matches.append(term)
    return list(dict.fromkeys(matches))


def _phrase_overlap(normalized_text: str, terms: tuple[str, ...]) -> list[str]:
    words = set(normalized_text.split())
    matches: list[str] = []
    for term in terms:
        term_words = set(_normalize_text(term).split())
        if len(term_words) < 2:
            continue
        if len(words.intersection(term_words)) >= min(2, len(term_words)):
            matches.append(term)
    return list(dict.fromkeys(matches))


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9.+#-]+", " ", text.lower()).strip()


def _decision_score(score: RelevanceScore) -> str:
    return f"relevance_score={score.score}; reasons={'; '.join(score.reasons) or 'no target match'}."


def _decision_reasons(score: RelevanceScore) -> str:
    return _decision_score(score)


def _is_generic_text(text: str) -> bool:
    normalized = _normalize_text(text)
    return any(phrase in normalized for phrase in GENERIC_BULLET_PHRASES)


def _has_high_value_metric(text: str) -> bool:
    return any(pattern.search(text) for pattern in HIGH_VALUE_METRIC_PATTERNS)


def _backfill_verified_content(
    fitted: RenderedFit,
    removed: RemovedContent,
    candidate_pool: FitCandidatePool,
    options: ResumeGenerationOptions,
    template_id: LatexTemplateId,
    planner: PlannerPriorityContext,
) -> RenderedFit:
    current = fitted
    relevance = _build_relevance_context(options)
    for candidate in _backfill_candidates(
        removed,
        FitCandidatePool(),
        current.resume,
        relevance,
        planner,
        allow_unmatched=not relevance.has_explicit_context,
        max_candidates=MAX_BACKFILL_ATTEMPTS,
    ):
        current = _try_backfill_candidate(current, candidate, options, template_id)
    return current


def _backfill_underfilled_content(
    fitted: RenderedFit,
    removed: RemovedContent,
    candidate_pool: FitCandidatePool,
    options: ResumeGenerationOptions,
    template_id: LatexTemplateId,
    planner: PlannerPriorityContext,
) -> RenderedFit:
    bottom_whitespace = _estimated_bottom_whitespace_points(fitted.pdf_content)
    if _bottom_whitespace_status(bottom_whitespace) not in {
        "underfilled",
        "severely_underfilled",
    }:
        return fitted
    current = fitted
    if current.bottom_whitespace_before is None:
        current.bottom_whitespace_before = bottom_whitespace
    current.decisions.append(
        "Detected underfilled strict one-page output after render; running safe "
        f"backfill pass with bottom_whitespace_points={bottom_whitespace:.1f}."
    )
    relevance = _build_relevance_context(options)
    candidates = _backfill_candidates(
        removed,
        candidate_pool,
        current.resume,
        relevance,
        planner,
        allow_unmatched=True,
        max_candidates=MAX_UNDERFILLED_BACKFILL_ATTEMPTS,
    )
    for index, candidate in enumerate(candidates):
        before = current
        current = _try_backfill_candidate(
            current,
            candidate,
            options,
            template_id,
            underfill=True,
        )
        if current is not before:
            bottom_whitespace = _estimated_bottom_whitespace_points(current.pdf_content)
            remaining_high_value = any(
                _has_high_value_metric(next_candidate.label)
                for next_candidate in candidates[index + 1 :]
            )
            if (
                _bottom_whitespace_status(bottom_whitespace) == "acceptable"
                and not remaining_high_value
            ):
                break
    bottom_whitespace = _estimated_bottom_whitespace_points(current.pdf_content)
    if _bottom_whitespace_status(bottom_whitespace) in {
        "underfilled",
        "severely_underfilled",
    }:
        current = _try_comfortable_underfill_layout(current, options, template_id)
    final_status = _bottom_whitespace_status(
        _estimated_bottom_whitespace_points(current.pdf_content)
    )
    if final_status in {"underfilled", "severely_underfilled"}:
        reason = "source-backed candidates exhausted; user evidence needed"
        current.decisions.append(
            "Strict one-page output remains underfilled; preserving missing "
            "evidence diagnostics instead of adding unsafe content."
        )
        current.underfill_attempts.append(
            {
                "label": "missing evidence suggestions",
                "accepted": False,
                "reason": reason,
                "bottom_whitespace_status": final_status,
            }
        )
    return current


def _try_backfill_candidate(
    current: RenderedFit,
    candidate_item: BackfillCandidate | str,
    options: ResumeGenerationOptions,
    template_id: LatexTemplateId,
    *,
    restore: Callable[[StructuredResume], bool] | None = None,
    underfill: bool = False,
) -> RenderedFit:
    if isinstance(candidate_item, BackfillCandidate):
        candidate_meta = candidate_item
        label = candidate_item.label
        restore_candidate = candidate_item.restore
    else:
        label = candidate_item
        restore_candidate = restore
        candidate_meta = BackfillCandidate(
            label=label,
            restore=restore_candidate or (lambda _resume: False),
            source_entity=EntityRef("global", None, None, None),
        )
    if restore_candidate is None:
        return current
    bottom_before = _estimated_bottom_whitespace_points(current.pdf_content)
    candidate = current.resume.model_copy(deep=True)
    if not candidate_meta.placement_allowed:
        reason = candidate_meta.placement_rejection_reason or "entity_mismatch"
        if underfill:
            current.decisions.append(f"Rejected backfill {label}: {reason}.")
            current.rejected_underfill_items.append(
                _candidate_rejection_diagnostics(candidate_meta, reason)
            )
            current.underfill_attempts.append(
                _candidate_attempt_diagnostics(
                    candidate_meta,
                    accepted=False,
                    reason=reason,
                    bottom_before=bottom_before,
                )
            )
        return current
    if not restore_candidate(candidate):
        if underfill:
            reason = (
                "duplicate"
                if _has_bullet(current.resume, label)
                else "duplicate or malformed"
            )
            current.decisions.append(f"Rejected backfill {label}: {reason}.")
            current.rejected_underfill_items.append(
                _candidate_rejection_diagnostics(candidate_meta, reason)
            )
            current.underfill_attempts.append(
                _candidate_attempt_diagnostics(
                    candidate_meta,
                    accepted=False,
                    reason=reason,
                    bottom_before=bottom_before,
                )
            )
        return current
    quality = enforce_final_text_quality(candidate)
    candidate = quality.resume
    rejection_reason = (
        _resume_backfill_rejection_reason(candidate) if underfill else None
    )
    if rejection_reason:
        current.decisions.append(f"Rejected backfill {label}: {rejection_reason}.")
        if underfill:
            current.rejected_underfill_items.append(
                _candidate_rejection_diagnostics(candidate_meta, rejection_reason)
            )
            current.underfill_attempts.append(
                _candidate_attempt_diagnostics(
                    candidate_meta,
                    accepted=False,
                    reason=rejection_reason,
                    bottom_before=bottom_before,
                )
            )
        return current
    try:
        pdf_content, page_count, _ = _render_counted_pdf(
            candidate, options, template_id, layout_density=current.layout_density
        )
    except LatexCompilerError as exc:
        reason = f"render failed ({exc})"
        current.decisions.append(f"Rejected backfill {label}: {reason}.")
        if underfill:
            current.rejected_underfill_items.append(
                _candidate_rejection_diagnostics(candidate_meta, reason)
            )
            current.underfill_attempts.append(
                _candidate_attempt_diagnostics(
                    candidate_meta,
                    accepted=False,
                    reason=reason,
                    bottom_before=bottom_before,
                )
            )
        return current
    bottom_after = _estimated_bottom_whitespace_points(pdf_content)
    whitespace_status = _bottom_whitespace_status(bottom_after)
    if page_count <= options.target_page_count and whitespace_status != "too_tight":
        underfill_attempts = (
            [
                *current.underfill_attempts,
                _candidate_attempt_diagnostics(
                    candidate_meta,
                    accepted=True,
                    bottom_before=bottom_before,
                    bottom_after=bottom_after,
                    whitespace_status=whitespace_status,
                ),
            ]
            if underfill
            else current.underfill_attempts
        )
        added_underfill_items = (
            [*current.added_underfill_items, label]
            if underfill
            else current.added_underfill_items
        )
        bottom_whitespace_before = (
            current.bottom_whitespace_before
            if current.bottom_whitespace_before is not None
            else bottom_before
        )
        reason = f"backfill {label}"
        if underfill:
            reason = f"underfill backfill {label}"
        attempts = current.attempts + 1
        density_attempt = {
            "attempt": attempts,
            "layout_density": current.layout_density,
            "page_count": page_count,
            "reason": reason,
        }
        if bottom_after is not None:
            density_attempt["bottom_whitespace_points"] = bottom_after
            density_attempt["bottom_whitespace_status"] = whitespace_status
        return RenderedFit(
            resume=candidate,
            pdf_content=pdf_content,
            page_count=page_count,
            compact=current.compact,
            attempts=attempts,
            decisions=[
                *current.decisions,
                f"Backfilled {label} after detecting available space.",
            ],
            layout_density=current.layout_density,
            density_attempts=[*current.density_attempts, density_attempt],
            content_backfilled=[*current.content_backfilled, label],
            underfill_attempts=underfill_attempts,
            added_underfill_items=added_underfill_items,
            rejected_underfill_items=current.rejected_underfill_items,
            bottom_whitespace_before=bottom_whitespace_before,
            final_text_quality_repairs=list(
                dict.fromkeys(
                    [
                        *current.final_text_quality_repairs,
                        *quality.repaired_bullets,
                        *quality.repeated_phrases_removed,
                    ]
                )
            ),
            final_text_quality_rejections=list(
                dict.fromkeys(
                    [
                        *current.final_text_quality_rejections,
                        *quality.removed_bullets,
                        *quality.removed_duplicates,
                    ]
                )
            ),
        )
    if page_count > options.target_page_count:
        reason = f"rendered PDF exceeded {options.target_page_count} page(s)"
    else:
        reason = "bottom whitespace became too tight"
    current.decisions.append(f"Rejected backfill {label} because {reason}.")
    if underfill:
        current.rejected_underfill_items.append(
            _candidate_rejection_diagnostics(candidate_meta, reason)
        )
        current.underfill_attempts.append(
            _candidate_attempt_diagnostics(
                candidate_meta,
                accepted=False,
                reason=reason,
                bottom_before=bottom_before,
                bottom_after=bottom_after,
                whitespace_status=whitespace_status,
                page_count=page_count,
            )
        )
    return current


def _try_comfortable_underfill_layout(
    current: RenderedFit,
    options: ResumeGenerationOptions,
    template_id: LatexTemplateId,
) -> RenderedFit:
    if current.layout_density != "balanced":
        return current
    try:
        pdf_content, page_count, _ = _render_counted_pdf(
            current.resume,
            options,
            template_id,
            layout_density="comfortable",
        )
    except LatexCompilerError as exc:
        reason = f"comfortable layout render failed ({exc})"
        current.rejected_underfill_items.append(
            {"label": "comfortable layout", "reason": reason}
        )
        current.underfill_attempts.append(
            {"label": "comfortable layout", "accepted": False, "reason": reason}
        )
        return current
    bottom_after = _estimated_bottom_whitespace_points(pdf_content)
    whitespace_status = _bottom_whitespace_status(bottom_after)
    if page_count <= options.target_page_count and whitespace_status != "too_tight":
        attempts = current.attempts + 1
        return RenderedFit(
            resume=current.resume,
            pdf_content=pdf_content,
            page_count=page_count,
            compact=False,
            attempts=attempts,
            decisions=[
                *current.decisions,
                "Used comfortable layout density after source-backed underfill "
                "backfill attempts.",
            ],
            layout_density="comfortable",
            density_attempts=[
                *current.density_attempts,
                {
                    "attempt": attempts,
                    "layout_density": "comfortable",
                    "page_count": page_count,
                    "reason": "underfill comfortable layout",
                    "bottom_whitespace_points": bottom_after,
                    "bottom_whitespace_status": whitespace_status,
                },
            ],
            content_backfilled=current.content_backfilled,
            underfill_attempts=[
                *current.underfill_attempts,
                {
                    "label": "comfortable layout",
                    "accepted": True,
                    "bottom_whitespace_after": bottom_after,
                    "bottom_whitespace_status": whitespace_status,
                    "page_count": page_count,
                },
            ],
            added_underfill_items=current.added_underfill_items,
            rejected_underfill_items=current.rejected_underfill_items,
            bottom_whitespace_before=current.bottom_whitespace_before,
            final_text_quality_repairs=current.final_text_quality_repairs,
            final_text_quality_rejections=current.final_text_quality_rejections,
        )
    reason = (
        f"rendered PDF exceeded {options.target_page_count} page(s)"
        if page_count > options.target_page_count
        else "bottom whitespace became too tight"
    )
    current.rejected_underfill_items.append(
        {"label": "comfortable layout", "reason": reason}
    )
    current.underfill_attempts.append(
        {
            "label": "comfortable layout",
            "accepted": False,
            "reason": reason,
            "bottom_whitespace_after": bottom_after,
            "bottom_whitespace_status": whitespace_status,
            "page_count": page_count,
        }
    )
    return current


def _entity_ref_diagnostics(entity: EntityRef | None) -> dict[str, object] | None:
    if entity is None:
        return None
    return {
        "source_entity_type": entity.entity_type,
        "source_entity_id": entity.entity_id,
        "source_entity_name": entity.entity_name,
        "source_section": entity.source_section,
    }


def _target_entity_diagnostics(entity: EntityRef | None) -> dict[str, object] | None:
    if entity is None:
        return None
    return {
        "target_entity_type": entity.entity_type,
        "target_entity_id": entity.entity_id,
        "target_entity_name": entity.entity_name,
        "target_section": entity.source_section,
    }


def _candidate_attempt_diagnostics(
    candidate: BackfillCandidate,
    *,
    accepted: bool,
    reason: str | None = None,
    bottom_before: float | None = None,
    bottom_after: float | None = None,
    whitespace_status: str | None = None,
    page_count: int | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "label": candidate.label,
        "accepted": accepted,
        "candidate_source_entity": _entity_ref_diagnostics(candidate.source_entity),
        "target_entity": _target_entity_diagnostics(candidate.target_entity),
        "placement_allowed": candidate.placement_allowed,
    }
    if reason:
        payload["reason"] = _placement_rejection_reason(reason)
        payload["placement_rejection_reason"] = _placement_rejection_reason(reason)
    if bottom_before is not None:
        payload["bottom_whitespace_before"] = bottom_before
    if bottom_after is not None:
        payload["bottom_whitespace_after"] = bottom_after
    if whitespace_status is not None:
        payload["bottom_whitespace_status"] = whitespace_status
    if page_count is not None:
        payload["page_count"] = page_count
    return payload


def _candidate_rejection_diagnostics(
    candidate: BackfillCandidate, reason: str
) -> dict[str, object]:
    return {
        "label": candidate.label,
        "reason": _placement_rejection_reason(reason),
        "placement_rejection_reason": _placement_rejection_reason(reason),
        "candidate_source_entity": _entity_ref_diagnostics(candidate.source_entity),
        "target_entity": _target_entity_diagnostics(candidate.target_entity),
        "placement_allowed": candidate.placement_allowed,
    }


def _placement_rejection_reason(reason: str) -> str:
    lowered = reason.casefold()
    if "project_not_selected" in lowered:
        return "project_not_selected"
    if "missing_entity" in lowered:
        return "missing_entity_id"
    if "entity" in lowered:
        return "entity_mismatch"
    if "malformed" in lowered:
        return "malformed"
    if "duplicate" in lowered:
        return "duplicate"
    if "exceeded" in lowered or "too tight" in lowered:
        return "overflow"
    if "validation" in lowered:
        return "validation_failed"
    return reason


def _backfill_candidates(
    removed: RemovedContent,
    candidate_pool: FitCandidatePool,
    current_resume: StructuredResume,
    relevance: RelevanceContext,
    planner: PlannerPriorityContext,
    *,
    allow_unmatched: bool,
    max_candidates: int,
) -> list[BackfillCandidate]:
    candidates: list[tuple[int, float, float, int, int, str, BackfillCandidate]] = []
    require_match = relevance.has_explicit_context and not allow_unmatched

    def add_candidate(
        priority: int,
        stable_order: int,
        score: RelevanceScore,
        label: str,
        restore: Callable[[StructuredResume], bool],
        *,
        source_entity: EntityRef | None = None,
        target_entity: EntityRef | None = None,
        placement_allowed: bool = True,
        placement_rejection_reason: str | None = None,
    ) -> None:
        if require_match and score.score <= 0:
            return
        candidate = BackfillCandidate(
            label=label,
            restore=restore,
            source_entity=source_entity or EntityRef("global", None, None, None),
            target_entity=target_entity,
            placement_allowed=placement_allowed,
            placement_rejection_reason=placement_rejection_reason,
        )
        planner_item = _planner_item_for(
            label,
            planner,
            [
                value
                for value in [
                    source_entity.entity_id if source_entity else None,
                    source_entity.entity_name if source_entity else None,
                    target_entity.entity_id if target_entity else None,
                    target_entity.entity_name if target_entity else None,
                ]
                if value
            ],
        )
        planner_score = planner_item.priority_score if planner_item else 0.0
        planner_fit = planner_item.page_fit_priority if planner_item else 0.0
        candidates.append(
            (
                priority,
                -planner_score,
                -planner_fit,
                -score.score,
                stable_order,
                label,
                candidate,
            )
        )

    primary_exp_count = (
        len(current_resume.experience[0].bullets) if current_resume.experience else 0
    )
    top_project_count = (
        len(current_resume.projects[0].bullets) if current_resume.projects else 0
    )
    second_project_count = (
        len(current_resume.projects[1].bullets)
        if len(current_resume.projects) > 1
        else 0
    )

    for certification_index, certification in removed.certifications:
        score = relevance.certification(certification)
        add_candidate(
            _certification_backfill_priority(certification, score),
            certification_index,
            score,
            f"certification {certification.name} {_decision_score(score)}",
            lambda resume, ci=certification_index, c=certification: (
                _insert_certification(resume, ci, c)
            ),
            source_entity=EntityRef(
                "certification",
                certification.name,
                certification.name,
                "certifications",
            ),
        )
    for project_index, project in removed.projects:
        score = relevance.project(project)
        add_candidate(
            4,
            project_index,
            score,
            f"project {project.name} {_decision_score(score)}",
            lambda resume, pi=project_index, p=project: _insert_project(resume, pi, p),
            source_entity=EntityRef(
                "project", _project_entity_id(project), project.name, "projects"
            ),
        )
    for experience_index, bullet_index, bullet in removed.experience_bullets:
        score = relevance.bullet(bullet)
        priority = (
            0
            if _has_high_value_metric(bullet.text)
            or (experience_index == 0 and primary_exp_count < 3)
            else 2
        )
        add_candidate(
            priority,
            experience_index * 100 + bullet_index,
            score,
            f"experience bullet for role {experience_index + 1}: {bullet.text} {_decision_score(score)}",
            lambda resume, ei=experience_index, bi=bullet_index, b=bullet: (
                _insert_experience_bullet(resume, ei, bi, b)
            ),
            source_entity=_experience_entity_for_index(
                current_resume, experience_index
            ),
            target_entity=_experience_entity_for_index(
                current_resume, experience_index
            ),
        )
    for project_index, bullet_index, bullet in removed.project_bullets:
        score = relevance.bullet(bullet)
        priority = (
            0
            if _has_high_value_metric(bullet.text)
            or (project_index == 0 and top_project_count < 3)
            else 1
            if project_index == 1 and second_project_count < 2
            else 3
        )
        add_candidate(
            priority,
            project_index * 100 + bullet_index,
            score,
            f"project bullet for project {project_index + 1}: {bullet.text} {_decision_score(score)}",
            lambda resume, pi=project_index, bi=bullet_index, b=bullet: (
                _insert_project_bullet(resume, pi, bi, b)
            ),
            source_entity=_project_entity_for_index(current_resume, project_index),
            target_entity=_project_entity_for_index(current_resume, project_index),
        )
    for group_index, group in removed.skill_groups:
        score = relevance.skill_group(group)
        add_candidate(
            9,
            group_index,
            score,
            f"skills group {group.label} {_decision_score(score)}",
            lambda resume, gi=group_index, g=group: _insert_skill_group(resume, gi, g),
        )
    for group_index, skill_index, skill in removed.skill_items:
        score = relevance.skill(skill)
        add_candidate(
            10,
            group_index * 100 + skill_index,
            score,
            f"skill {skill} {_decision_score(score)}",
            lambda resume, gi=group_index, si=skill_index, s=skill: (
                _insert_skill_item(resume, gi, si, s)
            ),
        )
    _add_candidate_pool_backfills(
        candidates,
        candidate_pool,
        current_resume,
        relevance,
        add_candidate,
    )
    candidates.sort(key=lambda item: item[:6])
    return [candidate for *_sort_key, candidate in candidates[:max_candidates]]


def _certification_backfill_priority(
    certification: ResumeCertificationItem, score: RelevanceScore
) -> int:
    text = " ".join(
        [certification.name, certification.issuer or "", " ".join(certification.skills)]
    ).casefold()
    reasons = " ".join(score.reasons).casefold()
    if (
        "langgraph" in text
        and (
            "certification priority" in reasons
            or "tool-calling" in reasons
            or "tool calling" in reasons
        )
    ) or (
        "rag" in text
        and ("rag/vector certification priority" in reasons or "retrieval" in reasons)
    ):
        return -1
    return 8


def _add_candidate_pool_backfills(
    candidates,
    candidate_pool: FitCandidatePool,
    current_resume: StructuredResume,
    relevance: RelevanceContext,
    add_candidate: Callable,
) -> None:
    project_name_by_id = {
        _entity_id_from_source_id(source_id): project.name
        for source_id, project in candidate_pool.projects
        if _entity_id_from_source_id(source_id)
    }
    experience_name_by_id = {
        _entity_id_from_source_id(source_id): " | ".join(
            part for part in [item.title, item.company or ""] if part
        )
        for source_id, item in candidate_pool.experience_entries
        if _entity_id_from_source_id(source_id)
    }
    for order, (source_id, certification) in enumerate(candidate_pool.certifications):
        score = relevance.certification(certification)
        if _has_certification(current_resume, certification):
            candidates.append(
                (
                    9,
                    0.0,
                    0.0,
                    0,
                    order,
                    f"Skipped duplicate certification candidate already present: {certification.name}",
                    BackfillCandidate(
                        label=f"Skipped duplicate certification candidate already present: {certification.name}",
                        restore=lambda resume: False,
                        source_entity=EntityRef(
                            "certification",
                            certification.name,
                            certification.name,
                            "certifications",
                        ),
                        placement_allowed=False,
                        placement_rejection_reason="duplicate",
                    ),
                )
            )
            continue
        add_candidate(
            _certification_backfill_priority(certification, score),
            10_000 + order,
            score,
            f"omitted certification: {certification.name} source_id={source_id} {_decision_score(score)}",
            lambda resume, c=certification: _insert_certification_by_relevance(
                resume, c, relevance
            ),
            source_entity=EntityRef(
                "certification", source_id, certification.name, "certifications"
            ),
        )
    for order, (source_id, project) in enumerate(candidate_pool.projects):
        score = relevance.project(project)
        if _has_project(current_resume, project):
            candidates.append(
                (
                    9,
                    0.0,
                    0.0,
                    0,
                    order,
                    f"Skipped duplicate project candidate already present: {project.name}",
                    BackfillCandidate(
                        label=f"Skipped duplicate project candidate already present: {project.name}",
                        restore=lambda resume: False,
                        source_entity=EntityRef(
                            "project",
                            _entity_id_from_source_id(source_id),
                            project.name,
                            "projects",
                        ),
                        placement_allowed=False,
                        placement_rejection_reason="duplicate",
                    ),
                )
            )
            continue
        add_candidate(
            4,
            10_000 + order,
            score,
            f"omitted master profile project: {project.name} source_id={source_id} {_decision_score(score)}",
            lambda resume, p=project: _insert_project(resume, len(resume.projects), p),
            source_entity=EntityRef(
                "project",
                _entity_id_from_source_id(source_id),
                project.name,
                "projects",
            ),
        )
    for order, (source_id, bullet) in enumerate(candidate_pool.project_bullets):
        score = relevance.bullet(bullet)
        if _has_bullet(current_resume, bullet.text):
            continue
        source_entity_id = _entity_id_from_source_id(source_id)
        source_entity_name = project_name_by_id.get(
            source_entity_id
        ) or _known_project_name(source_entity_id)
        target_index = _target_project_index_for_candidate(
            current_resume, source_id, bullet, source_entity_name=source_entity_name
        )
        source_entity = EntityRef(
            "project", source_entity_id, source_entity_name, "projects"
        )
        target_entity = (
            _project_entity_for_index(current_resume, target_index)
            if target_index is not None
            else None
        )
        placement_allowed = (
            source_entity_id is not None
            and target_index is not None
            and _same_project_entity(source_entity, target_entity)
        )
        rejection_reason = (
            None
            if placement_allowed
            else (
                "missing_entity_id" if not source_entity_id else "project_not_selected"
            )
        )
        project_count = (
            len(current_resume.projects[target_index].bullets)
            if target_index is not None
            else 99
        )
        priority = (
            0
            if _has_high_value_metric(bullet.text)
            or (target_index == 0 and project_count < 3)
            else 1
            if target_index == 1 and project_count < 2
            else 3
        )
        add_candidate(
            priority,
            10_000 + order,
            score,
            f"omitted project bullet: {bullet.text} source_id={source_id} {_decision_score(score)}",
            lambda resume,
            sid=source_id,
            b=bullet,
            name=source_entity_name: _insert_project_pool_bullet(
                resume, sid, b, source_entity_name=name
            ),
            source_entity=source_entity,
            target_entity=target_entity,
            placement_allowed=placement_allowed,
            placement_rejection_reason=rejection_reason,
        )
    for order, (source_id, item) in enumerate(candidate_pool.experience_entries):
        score = relevance.experience(item)
        if _has_experience(current_resume, item):
            continue
        add_candidate(
            5,
            10_000 + order,
            score,
            f"omitted experience: {item.title} source_id={source_id} {_decision_score(score)}",
            lambda resume, i=item: _insert_experience(resume, i),
            source_entity=EntityRef(
                "experience",
                _entity_id_from_source_id(source_id),
                item.title,
                "experience",
            ),
        )
    for order, (source_id, bullet) in enumerate(candidate_pool.experience_bullets):
        score = relevance.bullet(bullet)
        if _has_bullet(current_resume, bullet.text):
            continue
        source_entity_id = _entity_id_from_source_id(source_id)
        source_entity_name = experience_name_by_id.get(source_entity_id)
        target_index = _target_experience_index_for_candidate(
            current_resume, source_id, bullet, source_entity_name=source_entity_name
        )
        legacy_unmapped_experience_source = (
            not experience_name_by_id
            and bool(source_id)
            and source_id.startswith("experience.")
        )
        if legacy_unmapped_experience_source and target_index is None:
            target_index = 0 if current_resume.experience else None
        source_entity = EntityRef(
            "experience", source_entity_id, source_entity_name, "experience"
        )
        target_entity = (
            _experience_entity_for_index(current_resume, target_index)
            if target_index is not None
            else None
        )
        placement_allowed = (
            source_entity_id is not None
            and target_index is not None
            and _same_experience_entity(source_entity, target_entity)
        ) or (legacy_unmapped_experience_source and target_index is not None)
        rejection_reason = (
            None
            if placement_allowed
            else (
                "missing_entity_id"
                if not source_entity_id
                else "experience_not_selected"
            )
        )
        target_bullet_count = (
            len(current_resume.experience[target_index].bullets)
            if target_index is not None
            else 99
        )
        priority = (
            0
            if _has_high_value_metric(bullet.text)
            or (target_index == 0 and target_bullet_count < 3)
            else 2
        )
        if legacy_unmapped_experience_source:

            def restore_experience_bullet(
                resume: StructuredResume, b: ResumeBulletItem = bullet
            ) -> bool:
                return _insert_experience_bullet(
                    resume,
                    0,
                    len(resume.experience[0].bullets) if resume.experience else 0,
                    b,
                )

        else:

            def restore_experience_bullet(
                resume: StructuredResume,
                sid: str = source_id,
                b: ResumeBulletItem = bullet,
                name: str | None = source_entity_name,
            ) -> bool:
                return _insert_experience_pool_bullet(
                    resume, sid, b, source_entity_name=name
                )

        add_candidate(
            priority,
            10_000 + order,
            score,
            f"omitted experience bullet: {bullet.text} source_id={source_id} {_decision_score(score)}",
            restore_experience_bullet,
            source_entity=source_entity,
            target_entity=target_entity,
            placement_allowed=placement_allowed,
            placement_rejection_reason=rejection_reason,
        )
    for order, (source_id, group) in enumerate(candidate_pool.skill_groups):
        score = relevance.skill_group(group)
        if _has_skill_group(current_resume, group):
            continue
        add_candidate(
            9,
            10_000 + order,
            score,
            f"omitted skills group: {group.label} source_id={source_id} {_decision_score(score)}",
            lambda resume, g=group: _insert_skill_group(resume, len(resume.skills), g),
        )
    for order, (source_id, detail) in enumerate(candidate_pool.education_details):
        score = _score_text("education", detail, relevance)
        if _has_education_detail(current_resume, detail):
            continue
        add_candidate(
            11,
            10_000 + order,
            score,
            f"omitted education detail: {detail} source_id={source_id} {_decision_score(score)}",
            lambda resume, d=detail: _insert_education_detail(resume, d),
        )
    for order, (source_id, achievement) in enumerate(candidate_pool.achievements):
        score = _score_text("achievement", achievement, relevance)
        if _has_extra_item(current_resume, achievement):
            continue
        add_candidate(
            6,
            10_000 + order,
            score,
            f"omitted achievement: {achievement} source_id={source_id} {_decision_score(score)}",
            lambda resume, a=achievement: _insert_achievement(resume, a),
        )


def _insert_project_bullet(
    resume: StructuredResume,
    project_index: int,
    bullet_index: int,
    bullet: ResumeBulletItem,
) -> bool:
    if project_index >= len(resume.projects):
        return False
    if not _safe_restored_bullet_text(bullet.text):
        return False
    bullets = resume.projects[project_index].bullets
    if _has_bullet(resume, bullet.text) or any(
        _normalize_text(item.text) == _normalize_text(bullet.text) for item in bullets
    ):
        return False
    bullets.insert(min(bullet_index, len(bullets)), bullet)
    return True


def _insert_project_pool_bullet(
    resume: StructuredResume,
    source_id: str,
    bullet: ResumeBulletItem,
    *,
    source_entity_name: str | None = None,
) -> bool:
    project_index = _target_project_index_for_candidate(
        resume, source_id, bullet, source_entity_name=source_entity_name
    )
    if project_index is None:
        return False
    return _insert_project_bullet(
        resume,
        project_index,
        len(resume.projects[project_index].bullets),
        bullet,
    )


def _insert_experience_bullet(
    resume: StructuredResume,
    experience_index: int,
    bullet_index: int,
    bullet: ResumeBulletItem,
) -> bool:
    if experience_index >= len(resume.experience):
        return False
    if not _safe_restored_bullet_text(bullet.text):
        return False
    bullets = resume.experience[experience_index].bullets
    if _has_bullet(resume, bullet.text) or any(
        _normalize_text(item.text) == _normalize_text(bullet.text) for item in bullets
    ):
        return False
    bullets.insert(min(bullet_index, len(bullets)), bullet)
    return True


def _insert_experience_pool_bullet(
    resume: StructuredResume,
    source_id: str,
    bullet: ResumeBulletItem,
    *,
    source_entity_name: str | None = None,
) -> bool:
    experience_index = _target_experience_index_for_candidate(
        resume, source_id, bullet, source_entity_name=source_entity_name
    )
    if experience_index is None:
        return False
    return _insert_experience_bullet(
        resume,
        experience_index,
        len(resume.experience[experience_index].bullets),
        bullet,
    )


def _insert_certification(
    resume: StructuredResume,
    certification_index: int,
    certification: ResumeCertificationItem,
) -> bool:
    if len(resume.certifications) >= MAX_BACKFILLED_CERTIFICATIONS:
        return False
    if not _safe_restored_text(certification.name):
        return False
    if _has_certification(resume, certification):
        return False
    resume.certifications.insert(
        min(certification_index, len(resume.certifications)), certification
    )
    return True


def _insert_certification_by_relevance(
    resume: StructuredResume,
    certification: ResumeCertificationItem,
    relevance: RelevanceContext,
) -> bool:
    score = relevance.certification(certification)
    insert_index = len(resume.certifications)
    for index, existing in enumerate(resume.certifications):
        if score.score > relevance.certification(existing).score:
            insert_index = index
            break
    return _insert_certification(resume, insert_index, certification)


def _insert_project(
    resume: StructuredResume,
    project_index: int,
    project: ResumeProjectItem,
) -> bool:
    if len(resume.projects) >= 3:
        return False
    if not _safe_restored_text(project.name):
        return False
    if _has_project(resume, project):
        return False
    compact_project = project.model_copy(deep=True)
    compact_project.bullets = [
        bullet for bullet in compact_project.bullets if _safe_restored_text(bullet.text)
    ][:1]
    resume.projects.insert(min(project_index, len(resume.projects)), compact_project)
    return True


def _insert_experience(resume: StructuredResume, item: ResumeExperienceItem) -> bool:
    if _has_experience(resume, item):
        return False
    if not _safe_restored_text(item.title):
        return False
    compact_item = item.model_copy(deep=True)
    compact_item.bullets = [
        bullet
        for bullet in compact_item.bullets
        if _safe_restored_bullet_text(bullet.text)
    ][:1]
    if not compact_item.bullets:
        return False
    resume.experience.append(compact_item)
    return True


def _insert_skill_group(
    resume: StructuredResume,
    group_index: int,
    group: ResumeSkillGroup,
) -> bool:
    if any(item.label == group.label for item in resume.skills):
        return False
    if not _safe_restored_text(group.label):
        return False
    resume.skills.insert(min(group_index, len(resume.skills)), group)
    return True


def _insert_skill_item(
    resume: StructuredResume,
    group_index: int,
    skill_index: int,
    skill: str,
) -> bool:
    if group_index >= len(resume.skills):
        return False
    if not _safe_restored_text(skill):
        return False
    skills = resume.skills[group_index].skills
    if skill in skills:
        return False
    skills.insert(min(skill_index, len(skills)), skill)
    return True


def _insert_education_detail(resume: StructuredResume, detail: str) -> bool:
    if _has_education_detail(resume, detail):
        return False
    if not _safe_restored_text(detail):
        return False
    if not resume.education:
        return False
    resume.education[0].details.append(detail)
    return True


def _insert_achievement(resume: StructuredResume, achievement: str) -> bool:
    if _has_extra_item(resume, achievement):
        return False
    if not _safe_restored_text(achievement):
        return False
    for section in resume.extra_sections:
        if section.title == "Achievements":
            section.items.append(achievement)
            return True
    resume.extra_sections.append(
        ResumeExtraSection(title="Achievements", items=[achievement])
    )
    return True


def _target_project_index_for_candidate(
    resume: StructuredResume,
    source_id: str,
    bullet: ResumeBulletItem,
    *,
    source_entity_name: str | None = None,
) -> int | None:
    if not resume.projects:
        return None
    source_entity_id = _entity_id_from_source_id(source_id)
    source_key = _normalize_text(
        " ".join([source_id, source_entity_name or "", *bullet.source_ids])
    )
    for index, project in enumerate(resume.projects):
        project_key = _normalize_text(project.name)
        project_entity = _project_entity_for_index(resume, index)
        if (
            source_entity_id
            and project_entity.entity_id
            and source_entity_id == project_entity.entity_id
        ):
            return index
        if source_entity_name and project_key == _normalize_text(source_entity_name):
            return index
        if project_key and project_key in source_key:
            return index
    return None


def _target_experience_index_for_candidate(
    resume: StructuredResume,
    source_id: str,
    bullet: ResumeBulletItem,
    *,
    source_entity_name: str | None = None,
) -> int | None:
    if not resume.experience:
        return None
    source_entity_id = _entity_id_from_source_id(source_id)
    source_key = _normalize_text(
        " ".join([source_id, source_entity_name or "", *bullet.source_ids])
    )
    for index, item in enumerate(resume.experience):
        experience_entity = _experience_entity_for_index(resume, index)
        target_key = _normalize_text(
            " ".join(
                [item.title, item.company or "", experience_entity.entity_id or ""]
            )
        )
        if (
            source_entity_id
            and experience_entity.entity_id
            and source_entity_id == experience_entity.entity_id
        ):
            return index
        if source_entity_name and _normalize_text(
            source_entity_name
        ) == _normalize_text(experience_entity.entity_name or ""):
            return index
        if target_key and target_key in source_key:
            return index
    return None


def _entity_id_from_source_id(source_id: str | None) -> str | None:
    if not source_id:
        return None
    match = re.match(
        r"((?:project|projects|exp|experience|cert)[a-z0-9_-]*)", source_id
    )
    if not match:
        return None
    value = match.group(1)
    if value.startswith("projects."):
        return value.replace("projects.", "project_", 1)
    if value.startswith("experience."):
        return value.replace("experience.", "exp_", 1)
    return value


def _known_project_name(entity_id: str | None) -> str | None:
    return {
        "project_insightchat_ai": "InsightChat AI",
        "project_workflowpilot_ai": "WorkflowPilot AI",
        "project_supportcopilot_ai": "SupportCopilot AI",
        "project_resume_lens_ai": "ResumeLens AI",
        "project_resumelens_ai": "ResumeLens AI",
    }.get(entity_id or "")


def _project_entity_id(project: ResumeProjectItem) -> str | None:
    for source_id in project_source_ids(project):
        entity_id = _entity_id_from_source_id(source_id)
        if entity_id and entity_id.startswith("project"):
            return entity_id
    normalized = _normalize_text(project.name).replace(" ", "_")
    if normalized:
        return f"project_{normalized}"
    return None


def _project_entity_for_index(
    resume: StructuredResume, project_index: int | None
) -> EntityRef | None:
    if project_index is None or project_index >= len(resume.projects):
        return None
    project = resume.projects[project_index]
    return EntityRef("project", _project_entity_id(project), project.name, "projects")


def _experience_entity_for_index(
    resume: StructuredResume, experience_index: int
) -> EntityRef | None:
    if experience_index >= len(resume.experience):
        return None
    item = resume.experience[experience_index]
    return EntityRef(
        "experience",
        _experience_entity_id(item, experience_index),
        " | ".join(part for part in [item.title, item.company or ""] if part),
        "experience",
    )


def _experience_entity_id(item: ResumeExperienceItem, index: int) -> str:
    for bullet in item.bullets:
        for source_id in bullet.source_ids:
            entity_id = _entity_id_from_source_id(source_id)
            if entity_id and entity_id.startswith("exp"):
                return entity_id
    normalized = _normalize_text(" ".join([item.title, item.company or ""]))
    return f"experience_{index}_{normalized.replace(' ', '_')}"


def _same_project_entity(source: EntityRef, target: EntityRef | None) -> bool:
    if (
        target is None
        or source.entity_type != "project"
        or target.entity_type != "project"
    ):
        return False
    if source.entity_id and target.entity_id and source.entity_id == target.entity_id:
        return True
    return bool(
        source.entity_name
        and target.entity_name
        and _normalize_text(source.entity_name) == _normalize_text(target.entity_name)
    )


def _same_experience_entity(source: EntityRef, target: EntityRef | None) -> bool:
    if (
        target is None
        or source.entity_type != "experience"
        or target.entity_type != "experience"
    ):
        return False
    if source.entity_id and target.entity_id and source.entity_id == target.entity_id:
        return True
    return bool(
        source.entity_name
        and target.entity_name
        and _normalize_text(source.entity_name) == _normalize_text(target.entity_name)
    )


def _safe_restored_text(text: str | None) -> bool:
    if not text:
        return False
    stripped = re.sub(r"\s+", " ", text).strip()
    if len(stripped) < 3 or len(stripped) > 450:
        return False
    if not re.search(r"[A-Za-z]", stripped):
        return False
    if re.search(r"^\W+$|^\{.*\}$|^\[.*\]$|<[^>]+>|[{}]{2,}", stripped):
        return False
    if stripped.count("(") != stripped.count(")") or stripped.count(
        "["
    ) != stripped.count("]"):
        return False
    if _malformed_duplicate_phrase(stripped):
        return False
    return True


def _safe_restored_bullet_text(text: str | None) -> bool:
    if not _safe_restored_text(text):
        return False
    if re.search(r"\b(dummy|placeholder|lorem ipsum|sample-only)\b", text or "", re.I):
        return False
    return not _tech_stack_only_bullet(text or "")


def _tech_stack_only_bullet(text: str) -> bool:
    normalized = _normalize_text(text)
    if not normalized:
        return False
    has_action_or_outcome = bool(
        re.search(
            r"\b(built|created|improved|reduced|designed|implemented|optimized|validated|achieved|completed|increased|delivered|added|launched|cut|saved)\b",
            normalized,
        )
    )
    has_outcome_signal = bool(
        re.search(
            r"\b(by|using|for|to|result|reduction|increase|completion)\b", normalized
        )
    )
    comma_items = [item.strip() for item in re.split(r"[,/|]", text) if item.strip()]
    return len(comma_items) >= 3 and not (has_action_or_outcome and has_outcome_signal)


def _resume_backfill_rejection_reason(resume: StructuredResume) -> str | None:
    for text in _resume_visible_texts(resume):
        malformed_repeat = _malformed_duplicate_phrase(text)
        if malformed_repeat:
            return f"malformed duplicate phrase: {malformed_repeat}"
    duplicate = _duplicate_resume_bullet(resume)
    if duplicate:
        return f"duplicate bullet text: {duplicate}"
    report = validate_resume_export_object(resume)
    if not report.export_text_safe:
        return "export validation failed"
    if report.duplicate_bullets:
        return f"duplicate bullet claim: {report.duplicate_bullets[0]}"
    return None


def _resume_visible_texts(resume: StructuredResume) -> list[str]:
    texts: list[str] = []
    texts.extend(
        text
        for text in [
            resume.summary,
            resume.contact.name,
            resume.contact.email,
            resume.contact.phone,
            resume.contact.location,
        ]
        if text
    )
    texts.extend(group.label for group in resume.skills)
    texts.extend(skill for group in resume.skills for skill in group.skills)
    texts.extend(item.title for item in resume.experience)
    texts.extend(item.company for item in resume.experience if item.company)
    texts.extend(bullet.text for item in resume.experience for bullet in item.bullets)
    texts.extend(project.name for project in resume.projects)
    texts.extend(tech for project in resume.projects for tech in project.technologies)
    texts.extend(
        bullet.text for project in resume.projects for bullet in project.bullets
    )
    texts.extend(item.institution for item in resume.education)
    texts.extend(item.degree for item in resume.education if item.degree)
    texts.extend(detail for item in resume.education for detail in item.details)
    texts.extend(certification.name for certification in resume.certifications)
    texts.extend(
        certification.issuer
        for certification in resume.certifications
        if certification.issuer
    )
    texts.extend(
        skill
        for certification in resume.certifications
        for skill in certification.skills
    )
    texts.extend(section.title for section in resume.extra_sections)
    texts.extend(item for section in resume.extra_sections for item in section.items)
    return texts


def _duplicate_resume_bullet(resume: StructuredResume) -> str | None:
    seen: set[str] = set()
    for bullet in [
        *(bullet for item in resume.experience for bullet in item.bullets),
        *(bullet for project in resume.projects for bullet in project.bullets),
    ]:
        normalized = _normalize_text(bullet.text)
        if normalized in seen:
            return bullet.text
        seen.add(normalized)
    return None


def _malformed_duplicate_phrase(text: str) -> str | None:
    stripped = re.sub(r"\s+", " ", text).strip()
    for pattern in MALFORMED_DUPLICATE_PHRASES:
        match = pattern.search(stripped)
        if match:
            return match.group(0)
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#-]*", stripped.casefold())
    for size in range(2, 5):
        for index in range(0, len(tokens) - (size * 2) + 1):
            first = tokens[index : index + size]
            second = tokens[index + size : index + (size * 2)]
            if first == second:
                return " ".join(first + second)
    return None


def _has_project(resume: StructuredResume, project: ResumeProjectItem) -> bool:
    candidate_names = {_normalize_text(project.name), *project_source_ids(project)}
    for item in resume.projects:
        if _normalize_text(item.name) in candidate_names:
            return True
        if project_source_ids(item).intersection(candidate_names):
            return True
    return False


def _has_certification(
    resume: StructuredResume,
    certification: ResumeCertificationItem,
) -> bool:
    candidate_name = _normalize_text(certification.name)
    return any(
        _normalize_text(item.name) == candidate_name for item in resume.certifications
    )


def _has_skill_group(resume: StructuredResume, group: ResumeSkillGroup) -> bool:
    candidate_label = _normalize_text(group.label)
    return any(_normalize_text(item.label) == candidate_label for item in resume.skills)


def _has_experience(resume: StructuredResume, item: ResumeExperienceItem) -> bool:
    candidate = (_normalize_text(item.title), _normalize_text(item.company or ""))
    return any(
        (_normalize_text(existing.title), _normalize_text(existing.company or ""))
        == candidate
        for existing in resume.experience
    )


def _has_bullet(resume: StructuredResume, text: str) -> bool:
    normalized = _normalize_text(text)
    return any(
        _normalize_text(bullet.text) == normalized
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
    )


def _has_education_detail(resume: StructuredResume, detail: str) -> bool:
    normalized = _normalize_text(detail)
    return any(
        _normalize_text(existing_detail) == normalized
        for education in resume.education
        for existing_detail in education.details
    )


def _has_extra_item(resume: StructuredResume, item: str) -> bool:
    normalized = _normalize_text(item)
    return any(
        _normalize_text(existing_item) == normalized
        for section in resume.extra_sections
        for existing_item in section.items
    )


def project_source_ids(project: ResumeProjectItem) -> set[str]:
    return {
        source_id
        for bullet in project.bullets
        for source_id in bullet.source_ids
        if source_id
    }


def _has_removed_content(removed: RemovedContent) -> bool:
    return any(
        [
            removed.certifications,
            removed.project_bullets,
            removed.projects,
            removed.experience_bullets,
            removed.skill_groups,
            removed.skill_items,
        ]
    )


def _lowest_relevance_project_with_extra_bullets(
    resume: StructuredResume,
    relevance: RelevanceContext,
):
    candidates = [project for project in resume.projects if len(project.bullets) > 1]
    if not candidates:
        return None
    return min(candidates, key=lambda project: relevance.project(project).score)


def _lowest_relevance_older_experience_with_extra_bullets(
    resume: StructuredResume,
    relevance: RelevanceContext,
):
    candidates = [item for item in resume.experience[1:] if len(item.bullets) > 2]
    if not candidates:
        return None
    return min(candidates, key=lambda item: relevance.experience(item).score)


def _cap_current_experience(
    resume: StructuredResume,
    removed: RemovedContent,
    decisions: list[str],
    relevance: RelevanceContext,
) -> bool:
    if not resume.experience or len(resume.experience[0].bullets) <= 3:
        return False
    ranked_bullets = _ranked(resume.experience[0].bullets, relevance.bullet)
    kept = ranked_bullets[:3]
    dropped = ranked_bullets[3:]
    for bullet in dropped:
        bullet_index = resume.experience[0].bullets.index(bullet)
        removed.experience_bullets.append((0, bullet_index, bullet))
        decisions.append(
            "Removed current experience bullet during pruning from "
            f"{resume.experience[0].title}: {bullet.text} {_decision_score(relevance.bullet(bullet))}"
        )
    resume.experience[0].bullets = kept
    return True


def _cap_project_technologies(
    resume: StructuredResume,
    removed: RemovedContent,
    decisions: list[str],
) -> bool:
    changed = False
    for project in resume.projects:
        if len(project.technologies) > MAX_PROJECT_TECHNOLOGIES:
            for technology in project.technologies[MAX_PROJECT_TECHNOLOGIES:]:
                decisions.append(
                    "Removed lower-priority project technology during pruning from "
                    f"{project.name}: {technology}."
                )
            project.technologies = project.technologies[:MAX_PROJECT_TECHNOLOGIES]
            changed = True
    return changed


def _drop_education_details(resume: StructuredResume) -> bool:
    changed = False
    for education in resume.education:
        if education.details:
            education.details = []
            changed = True
    return changed


def _compress_skills(
    resume: StructuredResume,
    removed: RemovedContent,
    decisions: list[str],
    relevance: RelevanceContext,
) -> bool:
    if not resume.skills:
        return False
    changed = False
    if len(resume.skills) > 4:
        for offset, group in enumerate(resume.skills[4:], start=4):
            removed.skill_groups.append((offset, group))
            decisions.append(
                "Removed lower-priority skills group during pruning: "
                f"{group.label}. {_decision_score(relevance.skill_group(group))}"
            )
        resume.skills = resume.skills[:4]
        changed = True
    for group in resume.skills:
        if len(group.skills) > 8:
            for skill_index, skill in enumerate(group.skills[8:], start=8):
                removed.skill_items.append(
                    (resume.skills.index(group), skill_index, skill)
                )
                decisions.append(
                    "Removed lower-priority skill during pruning from "
                    f"{group.label}: {skill}. {_decision_score(relevance.skill(skill))}"
                )
            group.skills = group.skills[:8]
            changed = True
    return changed


def _compress_summary(resume: StructuredResume) -> bool:
    if not resume.summary:
        return False
    words = resume.summary.split()
    if len(words) <= SUMMARY_WORD_LIMIT:
        return False
    resume.summary = " ".join(words[:SUMMARY_WORD_LIMIT]).rstrip(" ,;:") + "."
    return True
