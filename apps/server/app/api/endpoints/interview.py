import logging

from fastapi import APIRouter

from app.core.logging import text_summary
from app.schemas.interview import (
    InterviewQuestionPackRequest,
    InterviewQuestionPackResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/question-pack", response_model=InterviewQuestionPackResponse)
def interview_question_pack(
    payload: InterviewQuestionPackRequest,
) -> InterviewQuestionPackResponse:
    logger.info(
        "interview_question_pack_started role_present=%s company_present=%s job=%s",
        bool(payload.role),
        bool(payload.company),
        text_summary(payload.job_description),
    )
    response = InterviewQuestionPackResponse(
        role=payload.role,
        company=payload.company,
        questions=[
            "Walk through a recent project where you improved a process with measurable impact.",
            "How do you tailor technical communication for recruiters versus hiring managers?",
        ],
        prep_notes=[
            "Prepare STAR stories with real metrics.",
            "Connect resume bullets directly to job requirements.",
        ],
    )
    logger.info(
        "interview_question_pack_finished questions=%s prep_notes=%s",
        len(response.questions),
        len(response.prep_notes),
    )
    return response
