from pydantic import BaseModel


class JobAnalyzeRequest(BaseModel):
    title: str
    company: str
    description: str


class JobAnalyzeResponse(BaseModel):
    title: str
    company: str
    summary: str
    keywords: list[str]
    recommended_resume_focus: list[str]
