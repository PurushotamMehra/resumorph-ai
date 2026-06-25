from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import AIProvider


class ResumeUploadRequest(BaseModel):
    filename: str = Field(..., examples=["resume.pdf"])
    content_base64: str

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        extension = Path(value).suffix.lower()
        if extension not in {".pdf", ".doc", ".docx"}:
            raise ValueError("Only PDF, DOC, and DOCX resumes are supported.")
        return value

    @field_validator("content_base64")
    @classmethod
    def validate_content_base64(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Resume file content must not be empty.")
        return value


class ResumeUploadResponse(BaseModel):
    resume_id: str
    filename: str
    parsed_sections: list[str]
    message: str


class ResumeDiagnoseRequest(BaseModel):
    resume_id: str
    target_job_description: str | None = None


class ResumeDiagnoseResponse(BaseModel):
    resume_id: str
    overall_score: int
    summary: str
    issues: list[str]
    suggestions: list[str]


class ResumeRewriteRequest(BaseModel):
    bullets: list[str]
    provider: AIProvider = "gemini"
    job_description: str | None = None


class RewrittenBullet(BaseModel):
    original: str
    rewritten: str
    needs_metric: bool
    metric_questions: list[str]


class ResumeRewriteResponse(BaseModel):
    provider: AIProvider
    formula: str
    rewritten_bullets: list[RewrittenBullet]
