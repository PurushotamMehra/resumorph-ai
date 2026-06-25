from pydantic import BaseModel, ConfigDict, Field


class ResumeExtractionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(..., min_length=1)
    file_type: str = Field(..., min_length=1)
    text: str
    character_count: int = Field(..., ge=0)
    warnings: list[str] = Field(default_factory=list)
