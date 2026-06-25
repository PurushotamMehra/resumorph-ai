from pydantic import BaseModel


class InterviewQuestionPackRequest(BaseModel):
    role: str
    company: str
    job_description: str | None = None
    resume_id: str | None = None


class InterviewQuestionPackResponse(BaseModel):
    role: str
    company: str
    questions: list[str]
    prep_notes: list[str]
