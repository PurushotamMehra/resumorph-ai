import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.logging import file_summary
from app.schemas.extraction import ResumeExtractionResponse
from app.services.file_extraction import FileExtractionError, extract_resume_text

router = APIRouter()
logger = logging.getLogger(__name__)

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "application/octet-stream",
}


@router.post("/extract-resume", response_model=ResumeExtractionResponse)
async def extract_resume(file: UploadFile = File(...)) -> ResumeExtractionResponse:
    logger.info(
        "extract_resume_started %s",
        file_summary(file.filename, file.content_type),
    )
    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        logger.warning(
            "extract_resume_rejected reason=content_type %s",
            file_summary(file.filename, file.content_type),
        )
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX, and TXT resumes are supported.",
        )

    content = await file.read()
    logger.info(
        "extract_resume_read %s",
        file_summary(file.filename, file.content_type, len(content)),
    )
    try:
        result = extract_resume_text(filename=file.filename or "", content=content)
        logger.info(
            "extract_resume_finished filename=%s file_type=%s chars=%s warnings=%s",
            result.filename,
            result.file_type,
            result.character_count,
            len(result.warnings),
        )
        return result
    except FileExtractionError as exc:
        logger.warning(
            "extract_resume_failed status=%s error=%s",
            exc.status_code,
            exc,
        )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
