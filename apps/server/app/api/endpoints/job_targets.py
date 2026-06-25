from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException

from app.schemas.job_target import AnalyzeJDRequest, AnalyzeJDResponse, JobTarget
from app.services.ai_jd_analyzer import AIJDAnalyzer
from app.services.ai_service import AIService
from app.services.jd_analysis_service import JDAnalysisService
from app.services.job_target_store import JobTargetStore, JobTargetStoreError

router = APIRouter()


def get_job_target_store() -> JobTargetStore:
    return JobTargetStore()


@router.post("/analyze", response_model=AnalyzeJDResponse)
async def analyze_job_target(
    payload: AnalyzeJDRequest,
    store: JobTargetStore = Depends(get_job_target_store),
) -> AnalyzeJDResponse:
    ai_service = AIService()
    provider = ai_service.providers.get(ai_service.default_provider)
    analyzer_result = await AIJDAnalyzer(JDAnalysisService()).analyze(
        title=payload.title,
        company=payload.company,
        job_description=payload.job_description,
        provider=provider,
    )
    analysis = analyzer_result.analysis
    now = datetime.now(UTC)
    target = JobTarget(
        title=payload.title,
        company=payload.company,
        raw_job_description=payload.job_description,
        inferred_role_category=analysis.role_category,
        required_skills=analysis.required_skills,
        preferred_skills=analysis.preferred_skills,
        responsibilities=analysis.responsibilities,
        keywords=analysis.keywords,
        seniority_signal=analysis.seniority_signal,
        ai_jd_analysis=analyzer_result.ai_jd_analysis,
        jd_scoring_rubric=analyzer_result.jd_scoring_rubric,
        jd_analysis_diagnostics=analyzer_result.diagnostics,
        created_at=now,
        updated_at=now,
    )
    try:
        target = store.save_target(target)
    except JobTargetStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AnalyzeJDResponse(
        target=target,
        analysis=analysis,
        ai_jd_analysis=analyzer_result.ai_jd_analysis,
        jd_scoring_rubric=analyzer_result.jd_scoring_rubric,
        jd_analysis_diagnostics=analyzer_result.diagnostics,
    )
