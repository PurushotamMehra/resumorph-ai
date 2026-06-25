from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.common import AIProvider

TargetPageCount = Literal[1, 2]
PageLimitMode = Literal["strict", "preferred"]
ContentDensity = Literal["concise", "balanced", "detailed"]
LayoutDensity = Literal["comfortable", "balanced", "dense", "compact"]
FormattingSource = Literal["default", "docx_template", "none"]
LatexTemplateId = Literal["jake_latex", "plain_latex"]
TemplateType = Literal["built_in_latex", "custom_latex_future", "docx_template"]
ResumeGenerationSource = Literal["resume_text", "master_profile"]
DensityStatus = Literal["underfilled", "comfortable", "tight", "overcrowded"]
RewriteStrategy = Literal[
    "preserve_original",
    "improve_weak_only",
    "aggressive_targeting",
    "strict_compression",
]


class ResumeLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    url: str | None = None


class ResumeContact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "[Your Name]"
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    links: list[ResumeLink] = Field(default_factory=list)


class ResumeSkillGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    skills: list[str] = Field(default_factory=list)


class ResumeBulletItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    source_evidence: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)
    needs_user_metric: bool = False


class ResumeExperienceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    company: str | None = None
    location: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    bullets: list[ResumeBulletItem] = Field(default_factory=list)


class ResumeProjectItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    project_type: str | None = None
    technologies: list[str] = Field(default_factory=list)
    links: list[ResumeLink] = Field(default_factory=list)
    start_date: str | None = None
    end_date: str | None = None
    bullets: list[ResumeBulletItem] = Field(default_factory=list)


class ResumeCertificationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    issuer: str | None = None
    date: str | None = None
    expiry: str | None = None
    credential_url: str | None = None
    skills: list[str] = Field(default_factory=list)


class ResumeEducationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    institution: str
    degree: str | None = None
    location: str | None = None
    graduation_date: str | None = None
    details: list[str] = Field(default_factory=list)


class ResumeExtraSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    items: list[str] = Field(default_factory=list)


class StructuredResume(BaseModel):
    model_config = ConfigDict(extra="forbid")

    header: ResumeContact = Field(default_factory=ResumeContact)
    contact: ResumeContact = Field(default_factory=ResumeContact)
    summary: str | None = None
    skills: list[ResumeSkillGroup] = Field(default_factory=list)
    experience: list[ResumeExperienceItem] = Field(default_factory=list)
    projects: list[ResumeProjectItem] = Field(default_factory=list)
    education: list[ResumeEducationItem] = Field(default_factory=list)
    certifications: list[ResumeCertificationItem] = Field(default_factory=list)
    extra_sections: list[ResumeExtraSection] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    human_readability_report: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def sync_header_and_contact(self) -> "StructuredResume":
        if self.header != ResumeContact() and self.contact == ResumeContact():
            self.contact = self.header
        elif self.contact != ResumeContact() and self.header == ResumeContact():
            self.header = self.contact
        return self


class ResumeGenerationOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_page_count: TargetPageCount = 1
    page_limit_mode: PageLimitMode = "strict"
    content_density: ContentDensity = "balanced"
    layout_density: LayoutDensity = "balanced"
    rewrite_strategy: RewriteStrategy = "improve_weak_only"
    target_role: str | None = None
    job_description: str = ""
    target_keywords: list[str] = Field(default_factory=list)
    priority_sections: list[str] = Field(default_factory=list)
    resume_target_name: str | None = None
    resume_target_role: str | None = None
    resume_target_positioning: str | None = None
    resume_target_keywords: list[str] = Field(default_factory=list)

    @field_validator("content_density")
    @classmethod
    def validate_density_with_page_limit(
        cls, value: ContentDensity, info
    ) -> ContentDensity:
        data = info.data
        if (
            value == "detailed"
            and data.get("target_page_count") == 1
            and data.get("page_limit_mode") == "strict"
        ):
            return "balanced"
        return value


class GenerateResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_text: str | None = None
    job_description: str = ""
    target_role: str | None = None
    use_master_profile: bool = False
    source_filename: str | None = None
    provider: AIProvider | None = None
    target_page_count: TargetPageCount = 1
    page_limit_mode: PageLimitMode = "strict"
    content_density: ContentDensity = "balanced"
    layout_density: LayoutDensity = "balanced"
    rewrite_strategy: RewriteStrategy = "improve_weak_only"
    template_id: str | None = None
    latex_template_id: LatexTemplateId = "jake_latex"

    @field_validator("resume_text", "target_role")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("job_description")
    @classmethod
    def validate_job_description(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_generation_source(self) -> "GenerateResumeRequest":
        if self.use_master_profile:
            return self
        if not self.resume_text or len(self.resume_text) < 20:
            raise ValueError("Resume text must be at least 20 characters.")
        if not self.target_role and (
            not self.job_description or len(self.job_description) < 20
        ):
            raise ValueError(
                "Job description must be at least 20 characters when no target role is provided."
            )
        return self

    @field_validator("source_filename")
    @classmethod
    def validate_source_filename(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("template_id")
    @classmethod
    def validate_template_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    def generation_options(self) -> ResumeGenerationOptions:
        return ResumeGenerationOptions(
            target_page_count=self.target_page_count,
            page_limit_mode=self.page_limit_mode,
            content_density=self.content_density,
            layout_density=self.layout_density,
            rewrite_strategy=self.rewrite_strategy,
            target_role=self.target_role,
            job_description=self.job_description,
        )


class GeneratedResumeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_resume_markdown: str = Field(..., min_length=20)
    structured_resume: StructuredResume | None = None
    warnings: list[str] = Field(default_factory=list)
    length_warnings: list[str] = Field(default_factory=list)


class GeneratedResumeVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: uuid4().hex)
    title: str
    source_filename: str | None = None
    source: ResumeGenerationSource = "resume_text"
    target_role: str | None = None
    provider: str
    model: str | None = None
    generation_fingerprint: str | None = None
    generation_pipeline_version: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    original_resume_text: str
    job_description: str
    generated_resume_markdown: str
    structured_resume: StructuredResume | None = None
    analysis_summary: str
    ats_score: float = Field(..., ge=0, le=100)
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    target_page_count: TargetPageCount = 1
    page_limit_mode: PageLimitMode = "strict"
    content_density: ContentDensity = "balanced"
    layout_density: LayoutDensity = "balanced"
    rewrite_strategy: RewriteStrategy = "improve_weak_only"
    formatting_source: FormattingSource = "default"
    template_id: str | None = None
    template_name: str | None = None
    latex_template_id: LatexTemplateId = "jake_latex"
    template_type: TemplateType = "built_in_latex"
    length_warnings: list[str] = Field(default_factory=list)
    actual_rendered_page_count: int | None = Field(default=None, ge=1)
    density_status: DensityStatus | None = None
    fit_decisions: list[str] = Field(default_factory=list)
    layout_diagnostics: dict[str, Any] = Field(default_factory=dict)
    layout_usage_report: dict[str, Any] = Field(default_factory=dict)
    missing_evidence_candidates: list[dict[str, Any]] = Field(default_factory=list)
    restored_evidence: list[dict[str, Any]] = Field(default_factory=list)
    removed_restored_items: list[dict[str, Any]] = Field(default_factory=list)
    content_fill_status: str | None = None


class ResumeVersionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    source_filename: str | None = None
    source: ResumeGenerationSource = "resume_text"
    target_role: str | None = None
    provider: str
    model: str | None = None
    generation_fingerprint: str | None = None
    generation_pipeline_version: str | None = None
    created_at: datetime
    ats_score: float = Field(..., ge=0, le=100)
    analysis_summary: str
    warnings: list[str] = Field(default_factory=list)
    target_page_count: TargetPageCount = 1
    page_limit_mode: PageLimitMode = "strict"
    content_density: ContentDensity = "balanced"
    layout_density: LayoutDensity = "balanced"
    rewrite_strategy: RewriteStrategy = "improve_weak_only"
    formatting_source: FormattingSource = "default"
    template_id: str | None = None
    template_name: str | None = None
    latex_template_id: LatexTemplateId = "jake_latex"
    template_type: TemplateType = "built_in_latex"
    length_warnings: list[str] = Field(default_factory=list)
    actual_rendered_page_count: int | None = Field(default=None, ge=1)
    density_status: DensityStatus | None = None
    fit_decisions: list[str] = Field(default_factory=list)
    layout_diagnostics: dict[str, Any] = Field(default_factory=dict)
    layout_usage_report: dict[str, Any] = Field(default_factory=dict)
    missing_evidence_candidates: list[dict[str, Any]] = Field(default_factory=list)
    restored_evidence: list[dict[str, Any]] = Field(default_factory=list)
    removed_restored_items: list[dict[str, Any]] = Field(default_factory=list)
    content_fill_status: str | None = None


class DocxTemplateStyleProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_margins_inches: dict[str, float | None] = Field(default_factory=dict)
    default_font_name: str | None = None
    default_font_size_pt: float | None = None
    heading_styles: dict[str, dict[str, str | float | None]] = Field(
        default_factory=dict
    )
    section_heading_examples: list[str] = Field(default_factory=list)
    uses_bullets: bool = False
    warnings: list[str] = Field(default_factory=list)


class ResumeTemplateMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_id: str = Field(default_factory=lambda: uuid4().hex)
    template_name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    extracted_style_profile: DocxTemplateStyleProfile


class ResumeTemplateUploadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_id: str
    template_name: str
    extracted_style_profile: DocxTemplateStyleProfile
