import logging

from fastapi import APIRouter

from app.schemas.resume import (
    ResumeDiagnoseRequest,
    ResumeDiagnoseResponse,
    ResumeRewriteRequest,
    ResumeRewriteResponse,
    ResumeUploadRequest,
    ResumeUploadResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/upload", response_model=ResumeUploadResponse)
def upload_resume(payload: ResumeUploadRequest) -> ResumeUploadResponse:
    logger.info(
        "resume_upload_stub filename=%s content_base64_chars=%s",
        payload.filename,
        len(payload.content_base64),
    )
    return ResumeUploadResponse(
        resume_id="resume_stub_001",
        filename=payload.filename,
        parsed_sections=["summary", "experience", "skills"],
        message="Resume upload endpoint is stubbed. File parsing will be added next.",
    )


@router.post("/diagnose", response_model=ResumeDiagnoseResponse)
def diagnose_resume(payload: ResumeDiagnoseRequest) -> ResumeDiagnoseResponse:
    logger.info("resume_diagnose_started resume_id=%s", payload.resume_id)
    issues = [
        "Use more specific impact statements in recent experience.",
        "Quantified metrics are missing from 2 bullets.",
    ]
    response = ResumeDiagnoseResponse(
        resume_id=payload.resume_id,
        overall_score=72,
        summary="ATS diagnosis is currently stubbed.",
        issues=issues,
        suggestions=[
            "Add measurable outcomes where available.",
            "Tighten bullet verbs and remove repeated phrasing.",
        ],
    )
    logger.info(
        "resume_diagnose_finished resume_id=%s score=%s issues=%s suggestions=%s",
        response.resume_id,
        response.overall_score,
        len(response.issues),
        len(response.suggestions),
    )
    return response


@router.post("/rewrite-bullets", response_model=ResumeRewriteResponse)
def rewrite_bullets(payload: ResumeRewriteRequest) -> ResumeRewriteResponse:
    logger.info(
        "rewrite_bullets_started provider=%s bullet_count=%s",
        payload.provider,
        len(payload.bullets),
    )
    rewritten = [
        {
            "original": bullet,
            "rewritten": "Accomplished a clearer business outcome by documenting the impact and method used.",
            "needs_metric": True,
            "metric_questions": [
                "What measurable outcome did this work influence?",
                "How was success tracked for this effort?",
            ],
        }
        for bullet in payload.bullets
    ]
    response = ResumeRewriteResponse(
        provider=payload.provider,
        formula="Accomplished [X] as measured by [Y], by doing [Z].",
        rewritten_bullets=rewritten,
    )
    logger.info(
        "rewrite_bullets_finished provider=%s bullets=%s needs_metric=%s",
        response.provider,
        len(response.rewritten_bullets),
        sum(1 for bullet in response.rewritten_bullets if bullet.needs_metric),
    )
    return response
