from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.common import AIProvider


class ResumeAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_text: str = Field(..., min_length=20)
    job_description: str = Field(..., min_length=20)
    provider: AIProvider | None = None

    @field_validator("resume_text", "job_description")
    @classmethod
    def validate_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Text must not be empty.")
        return stripped


class ResumeAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_score: float = Field(..., ge=0, le=100)
    summary: str = Field(..., min_length=1)
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    weak_bullets: list[str] = Field(default_factory=list)
    rewritten_bullets: list[str] = Field(default_factory=list)
    profile_gaps: list[str] = Field(default_factory=list)
    ats_notes: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)
