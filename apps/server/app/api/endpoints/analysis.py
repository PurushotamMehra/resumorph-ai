import logging

from fastapi import APIRouter, HTTPException, status

from app.ai.base import AIProviderError
from app.core.logging import text_summary
from app.schemas.analysis import ResumeAnalysisRequest, ResumeAnalysisResult
from app.services.ai_service import AIService

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/analyze", response_model=ResumeAnalysisResult)
async def analyze_resume(payload: ResumeAnalysisRequest) -> ResumeAnalysisResult:
    service = AIService()
    logger.info(
        "analysis_started provider=%s resume=%s job=%s",
        payload.provider,
        text_summary(payload.resume_text),
        text_summary(payload.job_description),
    )
    try:
        provider = service.get_provider(payload.provider)
        result = await provider.analyze_resume(
            resume_text=payload.resume_text,
            job_description=payload.job_description,
        )
        logger.info(
            "analysis_finished provider=%s score=%s matched=%s missing=%s",
            provider.name,
            result.overall_score,
            len(result.matched_keywords),
            len(result.missing_keywords),
        )
        return result
    except ValueError as exc:
        logger.warning("analysis_rejected error=%s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except AIProviderError as exc:
        logger.exception("analysis_provider_failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
