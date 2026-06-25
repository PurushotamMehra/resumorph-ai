import logging

from fastapi import APIRouter

from app.core.logging import text_summary
from app.schemas.jobs import JobAnalyzeRequest, JobAnalyzeResponse

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/analyze", response_model=JobAnalyzeResponse)
def analyze_job(payload: JobAnalyzeRequest) -> JobAnalyzeResponse:
    logger.info(
        "job_analyze_started title_present=%s company_present=%s description=%s",
        bool(payload.title),
        bool(payload.company),
        text_summary(payload.description),
    )
    response = JobAnalyzeResponse(
        title=payload.title,
        company=payload.company,
        summary="Job analysis is stubbed.",
        keywords=["ownership", "python", "api design"],
        recommended_resume_focus=[
            "Highlight direct backend ownership.",
            "Mirror critical terminology from the job description.",
        ],
    )
    logger.info(
        "job_analyze_finished keywords=%s focus_items=%s",
        len(response.keywords),
        len(response.recommended_resume_focus),
    )
    return response
