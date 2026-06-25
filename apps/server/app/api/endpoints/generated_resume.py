import logging
import hashlib
import json
from typing import Any
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)

from app.ai.base import AIProviderError
from app.core.logging import file_summary, text_summary
from app.schemas.generated_resume import (
    GenerateResumeRequest,
    GeneratedResumeVersion,
    LatexTemplateId,
    ResumeGenerationOptions,
    ResumeTemplateUploadResponse,
    ResumeVersionSummary,
    StructuredResume,
)
from app.schemas.job_target import (
    GenerateFromJDBatchRequest,
    GenerateFromJDBatchResponse,
    GenerateFromJDBatchResult,
    GenerateFromJDRequest,
    GenerateFromJDResponse,
    JDAnalysis,
    JDResumeGenerationSettings,
    JobTarget,
    ResumeGuardrailReport,
    ResumeExportTextReport,
    ResumeReviewLoopResult,
    ReviewDiagnosis,
)
from app.services.ai_service import AIService
from app.services.jd_analysis_service import JDAnalysisService
from app.services.jd_resume_generator import (
    collect_jd_bullet_rewrite_jobs,
    generate_jd_specific_resume,
)
from app.services.jd_provider_rewriter import (
    precompute_bullet_rewrite_outputs,
    provider_rewrite_report_from_statuses,
)
from app.services.job_target_store import JobTargetStore, JobTargetStoreError
from app.services.master_profile_store import (
    MasterProfileError,
    MasterProfileStore,
    master_profile_to_source_text,
)
from app.schemas.master_profile import MasterProfile
from app.services.ai_jd_analyzer import AIJDAnalyzer
from app.services.ai_resume_critic import (
    compact_resume_critic_diagnostics,
    critique_resume,
)
from app.services.ai_resume_planner import (
    apply_plan_to_selected_content,
    build_jd_resume_plan,
    fallback_jd_resume_plan,
    compact_plan_diagnostics,
)
from app.services.fit_candidate_pool import build_fit_candidate_pool
from app.services.resume_evidence_cards import extract_evidence_cards
from app.services.semantic_evidence_retriever import (
    compact_evidence_retrieval_diagnostics,
    retrieve_relevant_evidence,
)
from app.services.resume_export import (
    DOCX_MEDIA_TYPE,
    MARKDOWN_MEDIA_TYPE,
    PDF_MEDIA_TYPE,
    ResumeExportError,
    build_export_filename,
    export_resume_docx,
    export_resume_markdown,
    export_resume_pdf,
    export_resume_tex,
    provider_model_label,
)
from app.services.resume_excellence_editor import edit_resume_for_excellence
from app.services.resume_fit import StrictResumeFitError, enforce_rendered_page_limit
from app.services.resume_final_text_quality import enforce_final_text_quality
from app.services.resume_generation_validator import validate_generated_resume
from app.services.resume_guardrail_service import apply_resume_output_guardrails
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_missing_evidence import apply_render_aware_content_fill
from app.services.resume_export_text_validator import (
    export_score_cap,
    validate_resume_export_object,
)
from app.services.resume_review_service import (
    ResumeReviewInput,
    diagnosis_from_review_loop,
    run_resume_review_loop,
)
from app.services.resume_section_boundaries import apply_section_evidence_boundaries
from app.services.resume_template_store import ResumeTemplateError, ResumeTemplateStore
from app.services.resume_version_store import ResumeVersionStore
from app.services.profile_relevance import select_relevant_profile_content

router = APIRouter()
logger = logging.getLogger(__name__)
JD_QUALITY_PIPELINE_VERSION = "jd-quality-v3"
GENERAL_GENERATION_PIPELINE_VERSION = "general-v1"


def get_resume_version_store() -> ResumeVersionStore:
    return ResumeVersionStore()


def get_resume_template_store() -> ResumeTemplateStore:
    return ResumeTemplateStore()


def get_master_profile_store() -> MasterProfileStore:
    return MasterProfileStore()


def get_job_target_store() -> JobTargetStore:
    return JobTargetStore()


@router.post("/generate-resume", response_model=GeneratedResumeVersion)
async def generate_resume(
    payload: GenerateResumeRequest,
    store: ResumeVersionStore = Depends(get_resume_version_store),
    template_store: ResumeTemplateStore = Depends(get_resume_template_store),
    profile_store: MasterProfileStore = Depends(get_master_profile_store),
) -> GeneratedResumeVersion:
    service = AIService()
    options = payload.generation_options()
    fit_candidate_pool = None
    template = None
    loaded_profile: MasterProfile | None = None
    final_ats_score: float | None = None
    logger.info(
        "generate_resume_started provider=%s source=%s template_id=%s latex=%s "
        "target_role=%s resume=%s job=%s options=%s",
        payload.provider,
        "master_profile" if payload.use_master_profile else "resume_text",
        payload.template_id,
        payload.latex_template_id,
        bool(payload.target_role),
        text_summary(payload.resume_text),
        text_summary(payload.job_description),
        options.model_dump(mode="json"),
    )
    if payload.template_id:
        try:
            template = template_store.get_template(payload.template_id)
        except FileNotFoundError as exc:
            logger.warning(
                "generate_resume_template_missing template_id=%s", payload.template_id
            )
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    if payload.use_master_profile:
        try:
            profile = profile_store.load_profile()
            loaded_profile = profile
        except MasterProfileError as exc:
            logger.warning("generate_resume_master_profile_failed error=%s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        source_text = master_profile_to_source_text(profile)
        source_filename = "master_profile.json"
        generation_source = "master_profile"
        fit_candidate_pool = build_fit_candidate_pool(profile)
        options = options.model_copy(
            update=_profile_target_options(profile, payload.target_role)
        )
    else:
        source_text = payload.resume_text or ""
        source_filename = payload.source_filename
        generation_source = "resume_text"

    target_context = _build_target_context(payload.target_role, payload.job_description)
    target_role = payload.target_role or _infer_target_role(target_context)
    actual_rendered_page_count = None
    density_status = None
    fit_decisions: list[str] = []
    layout_diagnostics: dict[str, Any] = {}
    content_fill_diagnostics: dict[str, Any] = {}
    logger.info(
        "generate_resume_context_ready source=%s source_chars=%s target_role=%s "
        "target_chars=%s",
        generation_source,
        len(source_text),
        bool(target_role),
        len(target_context),
    )

    try:
        provider = service.get_provider(payload.provider)
        analysis = await provider.analyze_resume(
            resume_text=source_text,
            job_description=target_context,
        )
        logger.info(
            "generate_resume_analysis_ready provider=%s score=%s matched=%s missing=%s",
            provider.name,
            analysis.overall_score,
            len(analysis.matched_keywords),
            len(analysis.missing_keywords),
        )
        generated = await provider.generate_resume(
            resume_text=source_text,
            job_description=target_context,
            analysis=analysis,
            options=options,
        )
        logger.info(
            "generate_resume_provider_result markdown_chars=%s structured=%s "
            "warnings=%s length_warnings=%s",
            len(generated.generated_resume_markdown),
            bool(generated.structured_resume),
            len(generated.warnings),
            len(generated.length_warnings),
        )
        generated = validate_generated_resume(
            generated,
            source_resume=source_text,
            options=options,
        )
        if generated.structured_resume:
            if loaded_profile:
                guardrail_analysis = JDAnalysisService().analyze(
                    title=target_role or "",
                    company="",
                    job_description=target_context,
                )
                guardrail_selected = select_relevant_profile_content(
                    loaded_profile, guardrail_analysis
                )
                guardrail = apply_resume_output_guardrails(
                    final_resume=generated.structured_resume,
                    initial_resume=None,
                    master_profile=loaded_profile,
                    selected_profile_content=guardrail_selected,
                    jd_analysis=guardrail_analysis,
                    settings=JDResumeGenerationSettings(
                        target_page_count=options.target_page_count,
                        page_limit_mode=options.page_limit_mode,
                        content_density=options.content_density,
                        layout_density=options.layout_density,
                    ),
                    review_loop=None,
                )
                scored_guardrail_report = _guardrail_report_with_score(
                    guardrail.guardrail_report,
                    analysis.overall_score,
                )
                final_ats_score = scored_guardrail_report.final_score
                generated.structured_resume = guardrail.final_resume
                generated.generated_resume_markdown = render_resume_markdown(
                    guardrail.final_resume
                )
                generated.warnings = list(
                    dict.fromkeys(
                        [
                            *generated.warnings,
                            *scored_guardrail_report.warnings,
                            *scored_guardrail_report.unresolved_guardrail_issues,
                        ]
                    )
                )
                generated.length_warnings = list(
                    dict.fromkeys(
                        [
                            *generated.length_warnings,
                            *scored_guardrail_report.warnings,
                        ]
                    )
                )
            if loaded_profile:
                excellence = edit_resume_for_excellence(
                    generated.structured_resume,
                    profile=loaded_profile,
                    analysis=guardrail_analysis
                    if "guardrail_analysis" in locals()
                    else None,
                    selected=guardrail_selected
                    if "guardrail_selected" in locals()
                    else None,
                    settings=options,
                    target_role=target_role,
                    job_description=target_context,
                )
                generated.structured_resume = excellence.resume
                generated.generated_resume_markdown = excellence.markdown
                generated.warnings = list(
                    dict.fromkeys([*generated.warnings, *excellence.resume.warnings])
                )
                fill = apply_render_aware_content_fill(
                    generated.structured_resume,
                    profile=loaded_profile,
                    jd_analysis=guardrail_analysis
                    if "guardrail_analysis" in locals()
                    else None,
                    selected=guardrail_selected
                    if "guardrail_selected" in locals()
                    else None,
                    job_description=target_context,
                )
                content_fill_diagnostics = fill.diagnostics()
                generated.structured_resume = fill.resume
                generated.generated_resume_markdown = render_resume_markdown(
                    fill.resume
                )
                if fill.restored_evidence:
                    generated.warnings = list(
                        dict.fromkeys(
                            [
                                *generated.warnings,
                                "Restored source-backed evidence to use available one-page space.",
                            ]
                        )
                    )
            final_quality = enforce_final_text_quality(generated.structured_resume)
            generated.structured_resume = final_quality.resume
            generated.generated_resume_markdown = render_resume_markdown(
                final_quality.resume
            )
            if loaded_profile:
                guardrail = apply_resume_output_guardrails(
                    final_resume=generated.structured_resume,
                    initial_resume=None,
                    master_profile=loaded_profile,
                    selected_profile_content=guardrail_selected
                    if "guardrail_selected" in locals()
                    else None,
                    jd_analysis=guardrail_analysis
                    if "guardrail_analysis" in locals()
                    else None,
                    settings=JDResumeGenerationSettings(
                        target_page_count=options.target_page_count,
                        page_limit_mode=options.page_limit_mode,
                        content_density=options.content_density,
                        layout_density=options.layout_density,
                    ),
                    review_loop=None,
                )
                scored_guardrail_report = _guardrail_report_with_score(
                    guardrail.guardrail_report,
                    final_ats_score or analysis.overall_score,
                )
                final_ats_score = scored_guardrail_report.final_score
                generated.structured_resume = guardrail.final_resume
                generated.generated_resume_markdown = render_resume_markdown(
                    guardrail.final_resume
                )
            final_boundary_quality = enforce_final_text_quality(
                generated.structured_resume
            )
            generated.structured_resume = final_boundary_quality.resume
            generated.generated_resume_markdown = render_resume_markdown(
                final_boundary_quality.resume
            )
            fit_options = options.model_copy(
                update={
                    "target_role": target_role,
                    "job_description": target_context,
                }
            )
            fit_result = enforce_rendered_page_limit(
                generated.structured_resume,
                fit_options,
                payload.latex_template_id,
                candidate_pool=fit_candidate_pool,
                underfill_solver_stage="final_quality",
            )
            generated.structured_resume = fit_result.structured_resume
            generated.generated_resume_markdown = fit_result.markdown
            actual_rendered_page_count = fit_result.actual_rendered_page_count
            density_status = fit_result.density_status
            fit_decisions = fit_result.fit_decisions
            layout_diagnostics = fit_result.layout_diagnostics
            layout_diagnostics["final_text_quality_repairs"] = list(
                dict.fromkeys(
                    [
                        *layout_diagnostics.get("final_text_quality_repairs", []),
                        *final_boundary_quality.repaired_bullets,
                        *final_boundary_quality.repeated_phrases_removed,
                    ]
                )
            )
            layout_diagnostics["final_text_quality_rejections"] = list(
                dict.fromkeys(
                    [
                        *layout_diagnostics.get("final_text_quality_rejections", []),
                        *final_boundary_quality.removed_bullets,
                        *final_boundary_quality.removed_duplicates,
                    ]
                )
            )
            generated.length_warnings = list(
                dict.fromkeys([*generated.length_warnings, *fit_result.warnings])
            )
            generated.warnings = list(
                dict.fromkeys([*generated.warnings, *fit_result.warnings])
            )
            logger.info(
                "generate_resume_fit_finished pages=%s attempts=%s compact=%s underfill_status=%s",
                fit_result.actual_rendered_page_count,
                fit_result.attempts,
                fit_result.compact,
                fit_result.layout_diagnostics.get("bottom_whitespace_status"),
            )
            export_report = validate_resume_export_object(generated.structured_resume)
            if loaded_profile:
                critic_analysis = (
                    guardrail_analysis
                    if "guardrail_analysis" in locals()
                    else JDAnalysisService().analyze(
                        title=target_role or "",
                        company="",
                        job_description=target_context,
                    )
                )
                await _attach_resume_critic_diagnostics(
                    resume=generated.structured_resume,
                    profile=loaded_profile,
                    jd_analysis=critic_analysis,
                    rubric=None,
                    resume_plan=None,
                    evidence_retrieval=retrieve_relevant_evidence(
                        evidence_cards=extract_evidence_cards(loaded_profile),
                        analysis=critic_analysis,
                        rubric=None,
                    ),
                    ai_generation_diagnostics=None,
                    layout_diagnostics=layout_diagnostics,
                    settings=JDResumeGenerationSettings(
                        target_page_count=options.target_page_count,
                        page_limit_mode=options.page_limit_mode,
                        content_density=options.content_density,
                        layout_density=options.layout_density,
                    ),
                    provider=provider,
                )
            cap, cap_reason = export_score_cap(export_report)
            if cap is not None:
                final_ats_score = min(final_ats_score or analysis.overall_score, cap)
            generated.warnings = list(
                dict.fromkeys(
                    [
                        *generated.warnings,
                        *export_report.suggested_user_actions,
                        *export_report.parseability_warnings,
                        *[
                            f"Repaired malformed final bullet: {item}"
                            for item in final_quality.repaired_bullets
                        ],
                        *[
                            f"Repaired final text before fit: {item}"
                            for item in final_boundary_quality.repaired_bullets
                        ],
                        *[
                            f"Removed malformed final bullet: {item}"
                            for item in final_quality.removed_bullets
                        ],
                        *[
                            f"Removed malformed final text before fit: {item}"
                            for item in final_boundary_quality.removed_bullets
                        ],
                        *[
                            f"Malformed final bullet remains: {item}"
                            for item in final_quality.remaining_malformed
                        ],
                        *([cap_reason] if cap_reason else []),
                    ]
                )
            )
        elif options.target_page_count == 1 and options.page_limit_mode == "strict":
            raise StrictResumeFitError(
                "Strict one-page fit requires structured resume output so the "
                "actual rendered PDF page count can be validated."
            )
    except StrictResumeFitError as exc:
        logger.warning("generate_resume_strict_fit_failed error=%s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        logger.warning("generate_resume_rejected error=%s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except AIProviderError as exc:
        logger.exception("generate_resume_provider_failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    version = GeneratedResumeVersion(
        title=_build_title(source_filename, analysis.matched_keywords),
        source_filename=source_filename,
        source=generation_source,
        target_role=target_role,
        provider=provider.name,
        model=provider.model_name or None,
        generation_fingerprint=_generation_fingerprint(
            {
                "pipeline": GENERAL_GENERATION_PIPELINE_VERSION,
                "source": generation_source,
                "source_hash": _stable_hash(source_text),
                "job_hash": _stable_hash(target_context),
                "provider": provider.name,
                "model": provider.model_name or "",
                "target_role": target_role or "",
                "options": options.model_dump(mode="json"),
                "latex_template_id": payload.latex_template_id,
                "template_id": payload.template_id or "",
            }
        ),
        generation_pipeline_version=GENERAL_GENERATION_PIPELINE_VERSION,
        original_resume_text=source_text,
        job_description=target_context,
        generated_resume_markdown=generated.generated_resume_markdown,
        structured_resume=generated.structured_resume,
        analysis_summary=analysis.summary,
        ats_score=final_ats_score or analysis.overall_score,
        matched_keywords=analysis.matched_keywords,
        missing_keywords=analysis.missing_keywords,
        warnings=generated.warnings,
        target_page_count=options.target_page_count,
        page_limit_mode=options.page_limit_mode,
        content_density=options.content_density,
        layout_density=options.layout_density,
        rewrite_strategy=options.rewrite_strategy,
        formatting_source="docx_template" if template else "default",
        template_id=template.template_id if template else None,
        template_name=template.template_name if template else None,
        latex_template_id=payload.latex_template_id,
        template_type="docx_template" if template else "built_in_latex",
        length_warnings=generated.length_warnings,
        actual_rendered_page_count=actual_rendered_page_count,
        density_status=density_status,
        fit_decisions=fit_decisions,
        layout_diagnostics=layout_diagnostics,
        layout_usage_report=content_fill_diagnostics.get("layout_usage_report", {}),
        missing_evidence_candidates=content_fill_diagnostics.get(
            "missing_evidence_candidates", []
        ),
        restored_evidence=content_fill_diagnostics.get("restored_evidence", []),
        removed_restored_items=content_fill_diagnostics.get(
            "removed_restored_items", []
        ),
        content_fill_status=content_fill_diagnostics.get("content_fill_status"),
    )
    saved = store.save_resume_version(version)
    logger.info(
        "generate_resume_finished version_id=%s provider=%s score=%s title=%s",
        saved.id,
        saved.provider,
        saved.ats_score,
        saved.title,
    )
    return saved


@router.post("/resumes/generate-from-jd", response_model=GenerateFromJDResponse)
async def generate_resume_from_jd(
    payload: GenerateFromJDRequest,
    store: ResumeVersionStore = Depends(get_resume_version_store),
    profile_store: MasterProfileStore = Depends(get_master_profile_store),
    target_store: JobTargetStore = Depends(get_job_target_store),
) -> GenerateFromJDResponse:
    profile, target = _load_jd_generation_context(
        payload.master_profile_id, payload.job_target_id, profile_store, target_store
    )
    return await _generate_reviewed_jd_resume(
        master_profile_id=payload.master_profile_id,
        profile=profile,
        target=target,
        settings=payload.settings,
        store=store,
    )


@router.post(
    "/resumes/generate-from-jd-batch", response_model=GenerateFromJDBatchResponse
)
async def generate_resume_from_jd_batch(
    payload: GenerateFromJDBatchRequest,
    store: ResumeVersionStore = Depends(get_resume_version_store),
    profile_store: MasterProfileStore = Depends(get_master_profile_store),
    target_store: JobTargetStore = Depends(get_job_target_store),
) -> GenerateFromJDBatchResponse:
    profile, target = _load_jd_generation_context(
        payload.master_profile_id, payload.job_target_id, profile_store, target_store
    )
    results: list[GenerateFromJDBatchResult] = []
    for provider_mode in payload.provider_modes:
        provider_name, model_name = _provider_metadata_for_mode(provider_mode)
        label = provider_model_label(provider_name, model_name)
        settings = payload.settings.model_copy(update={"provider": provider_mode})
        try:
            generated = await _generate_reviewed_jd_resume(
                master_profile_id=payload.master_profile_id,
                profile=profile,
                target=target,
                settings=settings,
                store=store,
            )
            status_label = _batch_status_from_provider_report(
                generated.provider_rewrite_report
            )
            results.append(
                GenerateFromJDBatchResult(
                    provider_mode=provider_mode,
                    provider_label=label,
                    status=status_label,
                    resume_version=generated.resume_version,
                    review_diagnosis=generated.review_diagnosis,
                    guardrail_report=generated.guardrail_report,
                    export_text_report=generated.export_text_report,
                    provider_rewrite_report=generated.provider_rewrite_report,
                )
            )
        except Exception as exc:  # pragma: no cover - logged and shaped for clients
            logger.exception(
                "generate_resume_from_jd_batch_provider_failed provider_mode=%s",
                provider_mode,
            )
            results.append(
                GenerateFromJDBatchResult(
                    provider_mode=provider_mode,
                    provider_label=label,
                    status="failed",
                    error=str(exc),
                )
            )
    return GenerateFromJDBatchResponse(batch_id=uuid4().hex, results=results)


def _load_jd_generation_context(
    master_profile_id: str,
    job_target_id: str,
    profile_store: MasterProfileStore,
    target_store: JobTargetStore,
) -> tuple[MasterProfile, JobTarget]:
    if master_profile_id != "default":
        raise HTTPException(
            status_code=404,
            detail="Only the local default Master Profile is supported.",
        )
    try:
        profile = profile_store.load_profile()
        target = target_store.get_target(job_target_id)
    except MasterProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except JobTargetStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return profile, target


async def _generate_reviewed_jd_resume(
    *,
    master_profile_id: str,
    profile: MasterProfile,
    target: JobTarget,
    settings: JDResumeGenerationSettings,
    store: ResumeVersionStore,
) -> GenerateFromJDResponse:
    provider_name, model_name = _provider_metadata_for_mode(settings.provider)
    service = AIService()
    provider, missing_configuration_reason = _provider_for_jd_rewrite(
        service, settings.provider
    )
    analyzer_result = await AIJDAnalyzer(JDAnalysisService()).analyze(
        title=target.title,
        company=target.company,
        job_description=target.raw_job_description,
        provider=provider,
    )
    analysis = analyzer_result.analysis
    evidence_cards = extract_evidence_cards(profile)
    evidence_retrieval = retrieve_relevant_evidence(
        evidence_cards=evidence_cards,
        analysis=analysis,
        rubric=analyzer_result.jd_scoring_rubric,
    )
    selected = select_relevant_profile_content(
        profile,
        analysis,
        rubric=analyzer_result.jd_scoring_rubric,
        evidence_retrieval=evidence_retrieval,
    )
    try:
        resume_plan = build_jd_resume_plan(
            profile=profile,
            analysis=analysis,
            rubric=analyzer_result.jd_scoring_rubric,
            selected=selected,
            evidence_cards=evidence_cards,
            settings=settings,
            evidence_retrieval=evidence_retrieval,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("jd_resume_planner_fallback reason=%s", exc)
        resume_plan = fallback_jd_resume_plan(
            analysis=analysis,
            rubric=analyzer_result.jd_scoring_rubric,
            reason=f"Planner failed; used deterministic selection: {exc}",
        )
    selected_for_generation = apply_plan_to_selected_content(
        profile, selected, resume_plan
    )
    rewrite_jobs = collect_jd_bullet_rewrite_jobs(
        profile=profile,
        target=target,
        analysis=analysis,
        selected=selected_for_generation,
        settings=settings,
        jd_scoring_rubric=analyzer_result.jd_scoring_rubric,
        resume_plan=resume_plan,
    )
    precomputed = await precompute_bullet_rewrite_outputs(
        jobs=rewrite_jobs,
        provider=provider,
        missing_configuration_reason=missing_configuration_reason,
    )
    ai_bullet_status_by_key = dict(precomputed.ai_bullet_status_by_key)
    ai_bullet_diagnostics_by_key = dict(precomputed.ai_bullet_diagnostics_by_key)
    version = generate_jd_specific_resume(
        profile=profile,
        target=target,
        analysis=analysis,
        selected=selected_for_generation,
        settings=settings,
        llm_outputs_by_key=precomputed.llm_outputs_by_key,
        ai_bullet_status_by_key=ai_bullet_status_by_key,
        ai_bullet_diagnostics_by_key=ai_bullet_diagnostics_by_key,
        resume_plan=resume_plan,
    )
    provider_rewrite_report = provider_rewrite_report_from_statuses(
        initial_report=precomputed.report,
        ai_bullet_status_by_key=ai_bullet_status_by_key,
        ai_bullet_diagnostics_by_key=ai_bullet_diagnostics_by_key,
        provider_name=provider_name,
        model_name=model_name,
        total_bullet_jobs=len(rewrite_jobs),
        late_provider_rewrite_skipped=bool(precomputed.llm_outputs_by_key),
    )
    version = version.model_copy(
        update={
            "provider": provider_name,
            "model": model_name or JD_QUALITY_PIPELINE_VERSION,
            "generation_fingerprint": _generation_fingerprint(
                {
                    "pipeline": JD_QUALITY_PIPELINE_VERSION,
                    "master_profile_id": master_profile_id,
                    "profile_hash": _stable_hash(profile.model_dump_json()),
                    "job_target_id": target.id,
                    "jd_hash": _stable_hash(target.raw_job_description),
                    "provider": provider_name,
                    "model": model_name or JD_QUALITY_PIPELINE_VERSION,
                    "settings": settings.model_dump(mode="json"),
                }
            ),
            "generation_pipeline_version": JD_QUALITY_PIPELINE_VERSION,
        }
    )
    if version.structured_resume is None:
        raise HTTPException(
            status_code=500,
            detail="JD-specific resume generation did not produce structured output.",
        )
    review_loop = run_resume_review_loop(
        ResumeReviewInput(
            generated_resume_draft=version.structured_resume,
            master_profile=profile,
            jd_analysis=analysis,
            selected_profile_content=selected_for_generation,
            settings=settings,
            job_target=target,
        )
    )
    excellence = edit_resume_for_excellence(
        review_loop.final_resume,
        profile=profile,
        analysis=analysis,
        selected=selected_for_generation,
        settings=settings,
        target=target,
        job_description=target.raw_job_description,
        resume_plan=resume_plan,
    )
    fill = apply_render_aware_content_fill(
        excellence.resume,
        profile=profile,
        jd_analysis=analysis,
        selected=selected_for_generation,
        job_description=target.raw_job_description,
        resume_plan=resume_plan,
    )
    final_quality = enforce_final_text_quality(fill.resume)
    review_loop = review_loop.model_copy(update={"final_resume": final_quality.resume})
    guardrail = apply_resume_output_guardrails(
        final_resume=review_loop.final_resume,
        initial_resume=review_loop.initial_resume,
        master_profile=profile,
        selected_profile_content=selected_for_generation,
        jd_analysis=analysis,
        settings=settings,
        review_loop=review_loop,
    )
    guardrail_report = _guardrail_report_with_score(
        guardrail.guardrail_report,
        review_loop.final_scores.overall_score,
    )
    guardrail_quality = enforce_final_text_quality(guardrail.final_resume)
    try:
        fit_result = enforce_rendered_page_limit(
            guardrail_quality.resume,
            _jd_fit_options(settings, target, analysis),
            version.latex_template_id,
            candidate_pool=build_fit_candidate_pool(profile),
            underfill_solver_stage="jd_generation",
            resume_plan=resume_plan,
        )
    except StrictResumeFitError as exc:
        logger.warning("generate_resume_from_jd_strict_fit_failed error=%s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    boundary = apply_section_evidence_boundaries(
        fit_result.structured_resume, profile=profile
    )
    final_resume = boundary.resume
    if boundary.removed_bullets:
        fit_result.layout_diagnostics["section_boundary_removed_bullets"] = [
            item.__dict__ for item in boundary.removed_bullets
        ]
    if provider_rewrite_report.section_boundary_rejected_count:
        fit_result.layout_diagnostics["section_boundary_rejected_bullets"] = (
            provider_rewrite_report.rejected_bullet_keys
        )
    fit_result.layout_diagnostics["ai_jd_analysis"] = analyzer_result.diagnostics
    fit_result.layout_diagnostics["jd_scoring_rubric"] = (
        analyzer_result.jd_scoring_rubric.model_dump()
    )
    fit_result.layout_diagnostics["jd_resume_plan"] = compact_plan_diagnostics(
        resume_plan
    )
    fit_result.layout_diagnostics["evidence_retrieval"] = (
        compact_evidence_retrieval_diagnostics(evidence_retrieval)
    )
    fit_result.layout_diagnostics["ai_primary_generation_report"] = (
        provider_rewrite_report.model_dump()
    )
    fit_result.layout_diagnostics["final_text_quality_repairs"] = list(
        dict.fromkeys(
            [
                *fit_result.layout_diagnostics.get("final_text_quality_repairs", []),
                *guardrail_quality.repaired_bullets,
                *guardrail_quality.repeated_phrases_removed,
            ]
        )
    )
    fit_result.layout_diagnostics["final_text_quality_rejections"] = list(
        dict.fromkeys(
            [
                *fit_result.layout_diagnostics.get("final_text_quality_rejections", []),
                *guardrail_quality.removed_bullets,
                *guardrail_quality.removed_duplicates,
                *[
                    f"Removed cross-section source placement from {item.section_label}: {item.bullet_text}"
                    for item in boundary.removed_bullets
                ],
            ]
        )
    )
    export_report = validate_resume_export_object(final_resume)
    await _attach_resume_critic_diagnostics(
        resume=final_resume,
        profile=profile,
        jd_analysis=analysis,
        rubric=analyzer_result.jd_scoring_rubric,
        resume_plan=resume_plan,
        evidence_retrieval=evidence_retrieval,
        ai_generation_diagnostics=provider_rewrite_report.model_dump(mode="json"),
        layout_diagnostics=fit_result.layout_diagnostics,
        settings=settings,
        provider=provider,
    )
    export_cap, export_cap_reason = export_score_cap(export_report)
    if export_cap is not None:
        guardrail_report = guardrail_report.model_copy(
            update={
                "final_score": min(
                    guardrail_report.final_score
                    or review_loop.final_scores.overall_score,
                    export_cap,
                ),
                "score_cap_reason": export_cap_reason,
                "application_ready": guardrail_report.application_ready
                and export_report.export_text_safe,
                "severity": "block"
                if not export_report.export_text_safe
                else guardrail_report.severity,
                "warnings": list(
                    dict.fromkeys(
                        [
                            *guardrail_report.warnings,
                            *export_report.suggested_user_actions,
                        ]
                    )
                ),
                "unresolved_guardrail_issues": list(
                    dict.fromkeys(
                        [
                            *guardrail_report.unresolved_guardrail_issues,
                            *export_report.corrupted_symbols,
                            *export_report.broken_metrics,
                            *export_report.malformed_fragments,
                            *export_report.jd_copy_leakage,
                            *export_report.empty_sections,
                        ]
                    )
                ),
            }
        )
    review_loop = _review_loop_with_guardrail(
        review_loop, final_resume, guardrail_report
    )
    diagnosis = _diagnosis_with_guardrail(
        diagnosis_from_review_loop(review_loop), guardrail_report
    )
    reviewed_version = version.model_copy(
        update={
            "structured_resume": final_resume,
            "generated_resume_markdown": render_resume_markdown(final_resume),
            "ats_score": diagnosis.overall_score,
            "warnings": list(
                dict.fromkeys(
                    [
                        *version.warnings,
                        *(
                            [
                                "Restored source-backed evidence to use available one-page space."
                            ]
                            if fill.restored_evidence
                            else []
                        ),
                        *review_loop.remaining_issues,
                        *guardrail_report.warnings,
                        *[
                            f"Removed cross-section source placement: {item.bullet_text}"
                            for item in boundary.removed_bullets
                        ],
                        *[
                            f"Repaired malformed final bullet: {item}"
                            for item in final_quality.repaired_bullets
                        ],
                        *[
                            f"Repaired final text before fit: {item}"
                            for item in guardrail_quality.repaired_bullets
                        ],
                        *[
                            f"Removed malformed final bullet: {item}"
                            for item in final_quality.removed_bullets
                        ],
                        *[
                            f"Removed malformed final text before fit: {item}"
                            for item in guardrail_quality.removed_bullets
                        ],
                    ]
                )
            ),
            **fill.diagnostics(),
            "actual_rendered_page_count": fit_result.actual_rendered_page_count,
            "density_status": fit_result.density_status,
            "fit_decisions": fit_result.fit_decisions,
            "layout_diagnostics": fit_result.layout_diagnostics,
            "length_warnings": list(
                dict.fromkeys([*version.length_warnings, *fit_result.warnings])
            ),
        }
    )
    saved = store.save_resume_version(reviewed_version)
    return GenerateFromJDResponse(
        resume_version=saved,
        jd_analysis=analysis,
        selected_profile_content=selected_for_generation,
        review_diagnosis=diagnosis,
        review_loop=review_loop,
        guardrail_report=guardrail_report,
        export_text_report=ResumeExportTextReport.model_validate(
            export_report.model_dump()
        ),
        provider_rewrite_report=provider_rewrite_report,
        ai_jd_analysis=analyzer_result.ai_jd_analysis,
        jd_scoring_rubric=analyzer_result.jd_scoring_rubric,
        jd_analysis_diagnostics=analyzer_result.diagnostics,
    )


async def _attach_resume_critic_diagnostics(
    *,
    resume: StructuredResume,
    profile: MasterProfile,
    jd_analysis: JDAnalysis,
    rubric: Any | None,
    resume_plan: Any | None,
    evidence_retrieval: Any | None,
    ai_generation_diagnostics: dict[str, Any] | None,
    layout_diagnostics: dict[str, Any],
    settings: JDResumeGenerationSettings,
    provider: Any | None,
) -> None:
    try:
        critic_report = await critique_resume(
            resume=resume,
            profile=profile,
            jd_analysis=jd_analysis,
            rubric=rubric,
            resume_plan=resume_plan,
            evidence_retrieval=evidence_retrieval,
            ai_generation_diagnostics=ai_generation_diagnostics,
            layout_diagnostics=layout_diagnostics,
            settings=settings,
            provider=provider,
        )
    except Exception as exc:  # pragma: no cover - defensive non-blocking fallback
        logger.warning("resume_critic_failed_nonblocking reason=%s", exc)
        layout_diagnostics["resume_critic_report"] = {
            "critic_version": "phase5-foundation-v1",
            "mode": "deterministic",
            "scores": None,
            "issues": [],
            "edit_suggestions": [],
            "auto_edits_applied": [],
            "auto_edit_pass_ran": False,
            "critic_fallback_used": True,
            "critic_failed_reason": str(exc)[:240],
            "summary": "Resume critic failed; generation continued.",
        }
        layout_diagnostics["resume_critic_summary"] = {
            "critic_version": "phase5-foundation-v1",
            "mode": "deterministic",
            "overall_score": None,
            "scores": None,
            "issue_count": 0,
            "blocking_issue_count": 0,
            "high_issue_count": 0,
            "issue_types": [],
            "safe_suggestion_count": 0,
            "auto_edit_pass_ran": False,
            "auto_edits_applied": [],
            "critic_fallback_used": True,
            "critic_failed_reason": str(exc)[:240],
            "summary": "Resume critic failed; generation continued.",
        }
        layout_diagnostics["resume_edit_suggestions"] = []
        layout_diagnostics["resume_critic_before_after"] = {
            "auto_edit_pass_ran": False,
            "auto_edits_applied": [],
            "behavior": "suggestions_only",
        }
        return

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


def _provider_for_jd_rewrite(
    service: AIService, provider_mode: str | None
) -> tuple[Any | None, str | None]:
    selected = provider_mode or service.default_provider
    provider = service.providers.get(selected)
    if provider is None:
        return None, f"Unknown AI provider '{selected}'."
    if provider.name in {"gemini", "deepseek"} and not provider.api_key:
        return provider, f"Missing API key/config for {provider.name}."
    return provider, None


def _jd_fit_options(
    settings: JDResumeGenerationSettings,
    target: JobTarget,
    analysis,
) -> ResumeGenerationOptions:
    return ResumeGenerationOptions(
        target_page_count=settings.target_page_count,
        page_limit_mode=settings.page_limit_mode,
        content_density=settings.content_density,
        layout_density=settings.layout_density,
        target_role=target.title or analysis.role_category,
        job_description=target.raw_job_description,
        target_keywords=list(
            dict.fromkeys(
                [
                    *analysis.required_skills,
                    *analysis.preferred_skills,
                    *analysis.tools_platforms_frameworks,
                    *analysis.domain_keywords,
                    *analysis.keywords,
                ]
            )
        ),
    )


def _batch_status_from_provider_report(
    report: Any | None,
) -> str:
    if report is None:
        return "success"
    if report.provider_rewrite_used:
        return "success"
    reason = (report.provider_rewrite_failed_reason or "").casefold()
    if "missing api key" in reason or "config" in reason:
        return "needs_configuration"
    return "success_with_fallback"


def _guardrail_report_with_score(
    report: ResumeGuardrailReport,
    pre_guardrail_score: float,
) -> ResumeGuardrailReport:
    cap, reason = _guardrail_score_cap(report)
    final_score = (
        min(pre_guardrail_score, cap) if cap is not None else pre_guardrail_score
    )
    return report.model_copy(
        update={
            "final_score": round(final_score, 1),
            "score_cap_reason": reason,
        }
    )


def _provider_metadata_for_mode(provider_mode: str | None) -> tuple[str, str | None]:
    if provider_mode == "deepseek_v4_flash":
        return "deepseek", "deepseek-v4-flash"
    if provider_mode == "deepseek_v4_pro":
        return "deepseek", "deepseek-v4-pro"
    if provider_mode == "deepseek":
        return "deepseek", None
    if provider_mode == "gemini":
        return "gemini", None
    if provider_mode == "mock":
        return "mock", None
    return "local-jd-v1", None


def _guardrail_score_cap(
    report: ResumeGuardrailReport,
) -> tuple[float | None, str | None]:
    unresolved = " ".join(report.unresolved_guardrail_issues).casefold()
    if "placeholder/demo content remains" in unresolved:
        return 70.0, "Placeholder/demo content remains in the final resume."
    if "unsupported generated metrics remain" in unresolved:
        return 72.0, "Unsupported generated metrics remain in the final resume."
    if "unsupported jd-only skills remain" in unresolved:
        return 75.0, "Unsupported skills remain in the final resume."
    if "duplicate or redundant bullets remain" in unresolved:
        return 82.0, "Duplicate or redundant bullets remain in the final resume."
    if "inflated style wording remains" in unresolved:
        return 85.0, "Inflated wording remains in the final resume."
    if not report.application_ready:
        return 70.0, "Final resume needs source review before applying."
    if report.unresolved_guardrail_issues:
        return 85.0, "Unresolved source-review issues remain."
    if report.placeholder_terms_found:
        return 85.0, "Placeholder/demo content was sanitized and should be reviewed."
    if report.unsupported_metrics:
        return 84.0, "Unsupported metrics were rewritten and need source review."
    if report.unsupported_skills or report.unsupported_tools:
        return 88.0, "Unsupported skills/tools were removed from the final resume."
    if report.style_adjustments or report.repeated_phrases_removed:
        return 88.0, "Final style cleanup was applied."
    return None, None


def _review_loop_with_guardrail(
    review_loop: ResumeReviewLoopResult,
    final_resume: StructuredResume,
    report: ResumeGuardrailReport,
) -> ResumeReviewLoopResult:
    if report.score_cap_reason is None:
        return review_loop.model_copy(update={"final_resume": final_resume})
    truthfulness_cap = report.final_score or review_loop.final_scores.truthfulness_score
    truthfulness_score = min(
        review_loop.final_scores.truthfulness_score, truthfulness_cap
    )
    overall_score = min(review_loop.final_scores.overall_score, truthfulness_cap)
    final_scores = review_loop.final_scores.model_copy(
        update={
            "truthfulness_score": truthfulness_score,
            "overall_score": overall_score,
        }
    )
    return review_loop.model_copy(
        update={
            "final_scores": final_scores,
            "final_resume": final_resume,
            "applied_changes": list(
                dict.fromkeys(
                    [
                        *review_loop.applied_changes,
                        *report.removed_or_rewritten_claims,
                    ]
                )
            ),
            "remaining_issues": list(
                dict.fromkeys(
                    [
                        *review_loop.remaining_issues,
                        *report.warnings,
                    ]
                )
            ),
            "suggested_next_actions": list(
                dict.fromkeys(
                    [
                        *review_loop.suggested_next_actions,
                        *report.suggested_user_actions,
                    ]
                )
            ),
        }
    )


def _diagnosis_with_guardrail(
    diagnosis: ReviewDiagnosis,
    report: ResumeGuardrailReport,
) -> ReviewDiagnosis:
    if report.score_cap_reason is None:
        return diagnosis
    truthfulness_cap = report.final_score or diagnosis.truthfulness_score
    truthfulness_score = min(diagnosis.truthfulness_score, truthfulness_cap)
    comments = [
        *diagnosis.comments,
        f"Final guardrail: {report.severity}; review source-backed warnings before applying.",
    ]
    return diagnosis.model_copy(
        update={
            "overall_score": min(diagnosis.overall_score, truthfulness_score),
            "truthfulness_score": truthfulness_score,
            "comments": comments,
            "weak_sections": list(
                dict.fromkeys(
                    [
                        *diagnosis.weak_sections,
                        *report.warnings,
                    ]
                )
            ),
            "suggested_next_actions": list(
                dict.fromkeys(
                    [
                        *diagnosis.suggested_next_actions,
                        *report.suggested_user_actions,
                    ]
                )
            ),
        }
    )


def _generation_fingerprint(parts: dict[str, Any]) -> str:
    rendered = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:24]


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


@router.post("/resume-templates", response_model=ResumeTemplateUploadResponse)
async def upload_resume_template(
    file: UploadFile = File(...),
    template_store: ResumeTemplateStore = Depends(get_resume_template_store),
) -> ResumeTemplateUploadResponse:
    logger.info(
        "resume_template_upload_started %s",
        file_summary(file.filename, file.content_type),
    )
    if file.content_type and file.content_type not in {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    }:
        logger.warning(
            "resume_template_upload_rejected reason=content_type %s",
            file_summary(file.filename, file.content_type),
        )
        raise HTTPException(
            status_code=400,
            detail="Only DOCX resume templates are supported.",
        )

    content = await file.read()
    logger.info(
        "resume_template_upload_read %s",
        file_summary(file.filename, file.content_type, len(content)),
    )
    try:
        template = template_store.save_template(
            filename=file.filename or "",
            content=content,
        )
    except ResumeTemplateError as exc:
        logger.warning("resume_template_upload_failed error=%s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info(
        "resume_template_upload_finished template_id=%s template_name=%s",
        template.template_id,
        template.template_name,
    )
    return ResumeTemplateUploadResponse(
        template_id=template.template_id,
        template_name=template.template_name,
        extracted_style_profile=template.extracted_style_profile,
    )


@router.get("/resume-versions", response_model=list[ResumeVersionSummary])
def list_resume_versions(
    store: ResumeVersionStore = Depends(get_resume_version_store),
) -> list[ResumeVersionSummary]:
    versions = store.list_resume_versions()
    logger.info("resume_versions_listed count=%s", len(versions))
    return versions


@router.get("/resume-versions/{version_id}", response_model=GeneratedResumeVersion)
def get_resume_version(
    version_id: str,
    store: ResumeVersionStore = Depends(get_resume_version_store),
) -> GeneratedResumeVersion:
    try:
        version = store.get_resume_version(version_id)
        logger.info("resume_version_loaded version_id=%s", version_id)
        return version
    except FileNotFoundError as exc:
        logger.warning("resume_version_missing version_id=%s", version_id)
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/resume-versions/{version_id}", status_code=204)
def delete_resume_version(
    version_id: str,
    store: ResumeVersionStore = Depends(get_resume_version_store),
) -> None:
    try:
        store.delete_resume_version(version_id)
        logger.info("resume_version_deleted version_id=%s", version_id)
    except FileNotFoundError as exc:
        logger.warning("resume_version_delete_missing version_id=%s", version_id)
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/resume-versions/{version_id}/export/markdown")
def export_markdown(
    version_id: str,
    store: ResumeVersionStore = Depends(get_resume_version_store),
) -> Response:
    version = _load_version_or_404(version_id, store)
    logger.info("resume_export_started version_id=%s format=markdown", version_id)
    content = export_resume_markdown(version)
    filename = build_export_filename(version, "md")
    logger.info(
        "resume_export_finished version_id=%s format=markdown bytes=%s",
        version_id,
        len(content),
    )
    return _download_response(
        content=content,
        media_type=MARKDOWN_MEDIA_TYPE,
        filename=filename,
    )


@router.get("/resume-versions/{version_id}/export/docx")
def export_docx(
    version_id: str,
    store: ResumeVersionStore = Depends(get_resume_version_store),
    template_store: ResumeTemplateStore = Depends(get_resume_template_store),
) -> Response:
    version = _load_version_or_404(version_id, store)
    logger.info("resume_export_started version_id=%s format=docx", version_id)
    style_profile = _load_style_profile(version, template_store)
    content = export_resume_docx(version, style_profile)
    filename = build_export_filename(version, "docx")
    logger.info(
        "resume_export_finished version_id=%s format=docx bytes=%s",
        version_id,
        len(content),
    )
    return _download_response(
        content=content,
        media_type=DOCX_MEDIA_TYPE,
        filename=filename,
    )


@router.get("/resume-versions/{version_id}/export/pdf")
def export_pdf(
    version_id: str,
    template: LatexTemplateId | None = None,
    store: ResumeVersionStore = Depends(get_resume_version_store),
    template_store: ResumeTemplateStore = Depends(get_resume_template_store),
) -> Response:
    version = _load_version_or_404(version_id, store)
    logger.info(
        "resume_export_started version_id=%s format=pdf template=%s",
        version_id,
        template,
    )
    style_profile = _load_style_profile(version, template_store)
    try:
        if template and version.structured_resume:
            version.latex_template_id = template
        result = export_resume_pdf(version, style_profile)
    except ResumeExportError as exc:
        logger.warning(
            "resume_export_failed version_id=%s format=pdf status=%s error=%s",
            version_id,
            exc.status_code,
            exc,
        )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    logger.info(
        "resume_export_finished version_id=%s format=pdf bytes=%s warnings=%s",
        version_id,
        len(result.content),
        len(result.warnings),
    )
    return _download_response(
        content=result.content,
        media_type=PDF_MEDIA_TYPE,
        filename=build_export_filename(version, "pdf"),
        warnings=result.warnings,
    )


@router.get("/resume-versions/{version_id}/export/tex")
def export_tex(
    version_id: str,
    template: LatexTemplateId = "jake_latex",
    store: ResumeVersionStore = Depends(get_resume_version_store),
) -> Response:
    version = _load_version_or_404(version_id, store)
    logger.info(
        "resume_export_started version_id=%s format=tex template=%s",
        version_id,
        template,
    )
    try:
        content, warnings = export_resume_tex(version, template)
    except ResumeExportError as exc:
        logger.warning(
            "resume_export_failed version_id=%s format=tex status=%s error=%s",
            version_id,
            exc.status_code,
            exc,
        )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    logger.info(
        "resume_export_finished version_id=%s format=tex bytes=%s warnings=%s",
        version_id,
        len(content),
        len(warnings),
    )
    return _download_response(
        content=content,
        media_type="text/plain; charset=utf-8",
        filename=build_export_filename(version, "tex"),
        warnings=warnings,
    )


def _build_title(source_filename: str | None, matched_keywords: list[str]) -> str:
    source = source_filename or "Resume"
    if matched_keywords:
        return f"{source} optimized for {matched_keywords[0]}"
    return f"{source} optimized draft"


def _infer_target_role(job_description: str) -> str | None:
    for line in job_description.splitlines():
        stripped = line.strip(" -#:\t")
        if 4 <= len(stripped) <= 80:
            return stripped
    return None


def _build_target_context(target_role: str | None, job_description: str) -> str:
    if target_role and job_description:
        return f"Target role: {target_role}\n\nJob description:\n{job_description}"
    if target_role:
        return f"Target role: {target_role}"
    if job_description:
        return job_description
    return (
        "Generic resume target\n"
        "Create a focused software engineering resume from "
        "the Master Profile. Do not include everything. Prioritize facts that are "
        "supported by both skills and experience or projects. Prefer recent roles, "
        "skills used in real project/work entries, measurable achievements, and "
        "reusable software engineering strengths. Omit low-evidence or optional "
        "profile notes unless they strengthen the resume."
    )


def _profile_target_options(
    profile: MasterProfile,
    target_role: str | None,
) -> dict[str, Any]:
    target = _select_resume_target(profile, target_role)
    if not target:
        return {}
    return {
        "resume_target_name": target.get("name"),
        "resume_target_role": target.get("role") or target.get("target_role"),
        "resume_target_positioning": target.get("positioning"),
        "resume_target_keywords": [
            str(item) for item in target.get("keywords", []) if str(item).strip()
        ],
        "priority_sections": [
            str(item)
            for item in target.get("priority_sections", [])
            if str(item).strip()
        ],
    }


def _select_resume_target(
    profile: MasterProfile,
    target_role: str | None,
) -> dict[str, Any] | None:
    dict_targets = [
        target for target in profile.resume_targets if isinstance(target, dict)
    ]
    if not dict_targets:
        return None
    if target_role:
        normalized_role = target_role.casefold()
        for target in dict_targets:
            haystack = " ".join(
                str(target.get(key) or "")
                for key in ["name", "role", "target_role", "positioning"]
            ).casefold()
            if normalized_role in haystack or haystack in normalized_role:
                return target
    return dict_targets[0]


def _load_version_or_404(
    version_id: str, store: ResumeVersionStore
) -> GeneratedResumeVersion:
    try:
        return store.get_resume_version(version_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _download_response(
    content: bytes,
    media_type: str,
    filename: str,
    warnings: list[str] | None = None,
) -> Response:
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    if warnings:
        headers["X-Resume-Warnings"] = " | ".join(warnings)
    return Response(
        content=content,
        media_type=media_type,
        headers=headers,
    )


def _load_style_profile(version: GeneratedResumeVersion, store: ResumeTemplateStore):
    if not version.template_id:
        return None
    try:
        return store.get_template(version.template_id).extracted_style_profile
    except FileNotFoundError:
        return None
