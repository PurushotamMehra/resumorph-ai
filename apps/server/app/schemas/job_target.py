from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.common import AIProvider
from app.schemas.generated_resume import (
    ContentDensity,
    GeneratedResumeVersion,
    LayoutDensity,
    PageLimitMode,
    StructuredResume,
    TargetPageCount,
)

RoleCategory = Literal[
    "software_engineer",
    "backend_engineer",
    "ai_engineer",
    "agentic_ai_engineer",
    "mobile_developer",
    "frontend_engineer",
    "full_stack_engineer",
    "devops_engineer",
    "data_engineer",
    "qa_automation_engineer",
    "cloud_engineer",
    "product_engineer",
    "product_manager",
    "unknown",
]
SenioritySignal = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
GuardrailSeverity = Literal["pass", "warning", "block"]


class JobTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: uuid4().hex)
    title: str = ""
    company: str = ""
    raw_job_description: str
    inferred_role_category: RoleCategory = "unknown"
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    seniority_signal: SenioritySignal = "unknown"
    ai_jd_analysis: AIJDAnalysis | None = None
    jd_scoring_rubric: JDResumeScoringRubric | None = None
    jd_analysis_diagnostics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("raw_job_description")
    @classmethod
    def validate_raw_job_description(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 20:
            raise ValueError("Job description must be at least 20 characters.")
        return stripped

    @field_validator("title", "company")
    @classmethod
    def strip_optional_text(cls, value: str) -> str:
        return value.strip()


class JDAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    tools_platforms_frameworks: list[str] = Field(default_factory=list)
    domain_keywords: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    role_category: RoleCategory = "unknown"
    seniority_signal: SenioritySignal = "unknown"


class AIJDAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role_title: str = ""
    role_category: RoleCategory = "unknown"
    seniority: SenioritySignal = "unknown"
    employment_type: str | None = None
    location_mode: str | None = None
    must_have_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    tools_and_frameworks: list[str] = Field(default_factory=list)
    programming_languages: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    cloud_devops: list[str] = Field(default_factory=list)
    frontend_skills: list[str] = Field(default_factory=list)
    backend_skills: list[str] = Field(default_factory=list)
    ai_or_data_skills: list[str] = Field(default_factory=list)
    testing_quality_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    domain_signals: list[str] = Field(default_factory=list)
    hidden_requirements: list[str] = Field(default_factory=list)
    deal_breakers: list[str] = Field(default_factory=list)
    keyword_clusters: dict[str, list[str]] = Field(default_factory=dict)
    ats_keywords: list[str] = Field(default_factory=list)
    resume_strategy: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)
    extraction_notes: list[str] = Field(default_factory=list)

    @field_validator(
        "role_title",
        "employment_type",
        "location_mode",
        mode="before",
    )
    @classmethod
    def strip_optional_string(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None


class JDResumeScoringRubric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_role: str = ""
    role_family: RoleCategory = "unknown"
    seniority_level: SenioritySignal = "unknown"
    scoring_weights: dict[str, float] = Field(default_factory=dict)
    required_keywords: list[str] = Field(default_factory=list)
    preferred_keywords: list[str] = Field(default_factory=list)
    high_value_keywords: list[str] = Field(default_factory=list)
    keyword_clusters: dict[str, list[str]] = Field(default_factory=dict)
    evidence_selection_strategy: list[str] = Field(default_factory=list)
    project_selection_strategy: list[str] = Field(default_factory=list)
    certification_selection_strategy: list[str] = Field(default_factory=list)
    summary_strategy: list[str] = Field(default_factory=list)
    skills_strategy: list[str] = Field(default_factory=list)
    experience_strategy: list[str] = Field(default_factory=list)
    underfill_strategy: list[str] = Field(default_factory=list)
    avoid_overfocus: list[str] = Field(default_factory=list)
    unsupported_or_missing_requirements: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)


class RankedEvidenceCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_card_id: str
    source_type: str = ""
    source_id: str = ""
    source_label: str = ""
    source_path: str = ""
    relevance_score: float = Field(default=0.0, ge=0)
    lexical_score: float = Field(default=0.0, ge=0)
    keyword_score: float = Field(default=0.0, ge=0)
    responsibility_score: float = Field(default=0.0, ge=0)
    metric_score: float = Field(default=0.0, ge=0)
    recency_score: float = Field(default=0.0, ge=0)
    source_quality_score: float = Field(default=0.0, ge=0)
    matched_terms: list[str] = Field(default_factory=list)
    reason: str = ""
    safe_for_sections: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)


class EvidenceRetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempted: bool = False
    used: bool = False
    retrieval_mode: str = "lexical"
    fallback_used: bool = False
    fallback_reason: str | None = None
    ranked_cards: list[RankedEvidenceCard] = Field(default_factory=list)
    matched_terms_summary: list[str] = Field(default_factory=list)


class JDResumePlanItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = ""
    source_label: str = ""
    priority_score: float = Field(default=0.0, ge=0)
    include: bool = False
    target_bullet_count: int = Field(default=0, ge=0, le=6)
    focus_keywords: list[str] = Field(default_factory=list)
    reason: str = ""
    page_fit_priority: float = Field(default=0.0, ge=0)
    prune_priority: float = Field(default=0.0, ge=0)


class JDResumePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_role: str = ""
    role_family: RoleCategory = "unknown"
    summary_strategy: str = ""
    skills_strategy: list[str] = Field(default_factory=list)
    experience_plan: list[JDResumePlanItem] = Field(default_factory=list)
    project_plan: list[JDResumePlanItem] = Field(default_factory=list)
    certification_plan: list[JDResumePlanItem] = Field(default_factory=list)
    bullet_budget: dict[str, int] = Field(default_factory=dict)
    must_include_keywords: list[str] = Field(default_factory=list)
    preferred_keywords: list[str] = Field(default_factory=list)
    evidence_priority_notes: list[str] = Field(default_factory=list)
    underfill_priority: list[str] = Field(default_factory=list)
    prune_priority: list[str] = Field(default_factory=list)
    avoid_overfocus: list[str] = Field(default_factory=list)
    unsupported_or_missing_requirements: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)
    fallback_used: bool = False


class AnalyzeJDRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = ""
    company: str = ""
    job_description: str

    @field_validator("job_description")
    @classmethod
    def validate_job_description(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 20:
            raise ValueError("Job description must be at least 20 characters.")
        return stripped

    @field_validator("title", "company")
    @classmethod
    def strip_optional_text(cls, value: str) -> str:
        return value.strip()


class AnalyzeJDResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: JobTarget
    analysis: JDAnalysis
    ai_jd_analysis: AIJDAnalysis | None = None
    jd_scoring_rubric: JDResumeScoringRubric | None = None
    jd_analysis_diagnostics: dict[str, Any] = Field(default_factory=dict)


class SelectedProfileContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selected_profile_facts: list[str] = Field(default_factory=list)
    selected_skills: list[str] = Field(default_factory=list)
    selected_experience: list[dict] = Field(default_factory=list)
    selected_projects: list[dict] = Field(default_factory=list)
    selected_education: list[dict] = Field(default_factory=list)
    selected_certifications: list[dict] = Field(default_factory=list)
    omitted_but_possible_items: list[str] = Field(default_factory=list)
    missing_or_weak_areas: list[str] = Field(default_factory=list)


class JDResumeGenerationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: AIProvider | None = None
    target_page_count: TargetPageCount = 1
    page_limit_mode: PageLimitMode = "strict"
    content_density: ContentDensity = "balanced"
    layout_density: LayoutDensity = "balanced"

    @field_validator("content_density")
    @classmethod
    def validate_density(cls, value: ContentDensity, info) -> ContentDensity:
        if (
            value == "detailed"
            and info.data.get("target_page_count") == 1
            and info.data.get("page_limit_mode") == "strict"
        ):
            return "balanced"
        return value


class GenerateFromJDRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    master_profile_id: str = "default"
    job_target_id: str
    settings: JDResumeGenerationSettings = Field(
        default_factory=JDResumeGenerationSettings
    )

    @field_validator("master_profile_id", "job_target_id")
    @classmethod
    def strip_ids(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("ID must not be empty.")
        return stripped


class GenerateFromJDBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    master_profile_id: str = "default"
    job_target_id: str
    provider_modes: list[AIProvider] = Field(min_length=1, max_length=8)
    settings: JDResumeGenerationSettings = Field(
        default_factory=JDResumeGenerationSettings
    )

    @field_validator("master_profile_id", "job_target_id")
    @classmethod
    def strip_ids(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("ID must not be empty.")
        return stripped

    @field_validator("provider_modes")
    @classmethod
    def dedupe_provider_modes(cls, value: list[AIProvider]) -> list[AIProvider]:
        deduped = list(dict.fromkeys(value))
        if not deduped:
            raise ValueError("At least one provider mode is required.")
        return deduped


class ReviewDiagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_score: float = Field(..., ge=0, le=100)
    jd_match_score: float = Field(..., ge=0, le=100)
    ats_readability_score: float = Field(..., ge=0, le=100)
    bullet_quality_score: float = Field(..., ge=0, le=100)
    truthfulness_score: float = Field(..., ge=0, le=100)
    page_fit_score: float = Field(..., ge=0, le=100)
    comments: list[str] = Field(default_factory=list)
    weak_sections: list[str] = Field(default_factory=list)
    suggested_next_actions: list[str] = Field(default_factory=list)


class ResumeReviewScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_score: float = Field(..., ge=0, le=100)
    ats_readability_score: float = Field(..., ge=0, le=100)
    jd_match_score: float = Field(..., ge=0, le=100)
    recruiter_score: float = Field(..., ge=0, le=100)
    technical_depth_score: float = Field(..., ge=0, le=100)
    bullet_quality_score: float = Field(..., ge=0, le=100)
    truthfulness_score: float = Field(..., ge=0, le=100)
    page_fit_score: float = Field(..., ge=0, le=100)


class ResumeReviewerReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str
    score: float = Field(..., ge=0, le=100)
    comments: list[str] = Field(default_factory=list)
    weak_sections: list[str] = Field(default_factory=list)
    specific_findings: list[str] = Field(default_factory=list)
    suggested_fixes: list[str] = Field(default_factory=list)


class ResumeReviewIteration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    iteration: int
    scores_before_rewrite: ResumeReviewScores
    changes_attempted: list[str] = Field(default_factory=list)
    scores_after_rewrite: ResumeReviewScores
    stop_reason: str | None = None


class ResumeReviewLoopResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_resume: StructuredResume
    final_resume: StructuredResume
    initial_scores: ResumeReviewScores
    final_scores: ResumeReviewScores
    reviewer_reports: list[ResumeReviewerReport] = Field(default_factory=list)
    weak_sections: list[str] = Field(default_factory=list)
    applied_changes: list[str] = Field(default_factory=list)
    iteration_history: list[ResumeReviewIteration] = Field(default_factory=list)
    remaining_issues: list[str] = Field(default_factory=list)
    suggested_next_actions: list[str] = Field(default_factory=list)


class ResumeGuardrailReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_ready: bool
    severity: GuardrailSeverity
    final_score: float | None = Field(default=None, ge=0, le=100)
    score_cap_reason: str | None = None
    placeholder_terms_found: list[str] = Field(default_factory=list)
    unsupported_metrics: list[str] = Field(default_factory=list)
    unsupported_skills: list[str] = Field(default_factory=list)
    unsupported_tools: list[str] = Field(default_factory=list)
    unsupported_certifications: list[str] = Field(default_factory=list)
    unsupported_companies_or_schools: list[str] = Field(default_factory=list)
    removed_or_rewritten_claims: list[str] = Field(default_factory=list)
    final_resume_issues: list[str] = Field(default_factory=list)
    resolved_generation_issues: list[str] = Field(default_factory=list)
    source_review_notes: list[str] = Field(default_factory=list)
    strongest_sections: list[str] = Field(default_factory=list)
    weakest_sections: list[str] = Field(default_factory=list)
    removed_duplicates: list[str] = Field(default_factory=list)
    repeated_phrases_removed: list[str] = Field(default_factory=list)
    rewritten_bullets: list[str] = Field(default_factory=list)
    fallback_bullets_used: list[str] = Field(default_factory=list)
    rejected_bullets: list[str] = Field(default_factory=list)
    bullet_validation_failures: list[str] = Field(default_factory=list)
    metric_label_fixes: list[str] = Field(default_factory=list)
    style_adjustments: list[str] = Field(default_factory=list)
    source_backed_claim_count: int = Field(default=0, ge=0)
    unresolved_guardrail_issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    suggested_user_actions: list[str] = Field(default_factory=list)


class ResumeExportTextReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    export_text_safe: bool
    severity: str
    corrupted_symbols: list[str] = Field(default_factory=list)
    malformed_fragments: list[str] = Field(default_factory=list)
    broken_metrics: list[str] = Field(default_factory=list)
    date_issues: list[str] = Field(default_factory=list)
    jd_copy_leakage: list[str] = Field(default_factory=list)
    empty_sections: list[str] = Field(default_factory=list)
    repeated_phrases: list[str] = Field(default_factory=list)
    duplicate_bullets: list[str] = Field(default_factory=list)
    parseability_warnings: list[str] = Field(default_factory=list)
    repair_actions: list[str] = Field(default_factory=list)
    suggested_user_actions: list[str] = Field(default_factory=list)


class ProviderRewriteReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_rewrite_attempted: bool = False
    provider_rewrite_used: bool = False
    provider_rewrite_failed_reason: str | None = None
    fallback_bullets_used: list[str] = Field(default_factory=list)
    rejected_bullets: list[str] = Field(default_factory=list)
    validation_failures: list[str] = Field(default_factory=list)
    ai_primary_attempted: bool = False
    ai_primary_used: bool = False
    provider_name: str | None = None
    model_name: str | None = None
    total_bullet_jobs: int = Field(default=0, ge=0)
    ai_primary_success_count: int = Field(default=0, ge=0)
    deterministic_fallback_count: int = Field(default=0, ge=0)
    provider_error_count: int = Field(default=0, ge=0)
    provider_timeout_count: int = Field(default=0, ge=0)
    invalid_json_count: int = Field(default=0, ge=0)
    validation_failed_count: int = Field(default=0, ge=0)
    section_boundary_rejected_count: int = Field(default=0, ge=0)
    fallback_bullet_keys: list[str] = Field(default_factory=list)
    rejected_bullet_keys: list[str] = Field(default_factory=list)
    late_provider_rewrite_skipped: bool = False


class GenerateFromJDResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_version: GeneratedResumeVersion
    jd_analysis: JDAnalysis
    selected_profile_content: SelectedProfileContent
    review_diagnosis: ReviewDiagnosis
    review_loop: ResumeReviewLoopResult | None = None
    guardrail_report: ResumeGuardrailReport | None = None
    export_text_report: ResumeExportTextReport | None = None
    provider_rewrite_report: ProviderRewriteReport | None = None
    ai_jd_analysis: AIJDAnalysis | None = None
    jd_scoring_rubric: JDResumeScoringRubric | None = None
    jd_analysis_diagnostics: dict[str, Any] = Field(default_factory=dict)


class GenerateFromJDBatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_mode: AIProvider
    provider_label: str
    status: Literal["success", "success_with_fallback", "needs_configuration", "failed"]
    resume_version: GeneratedResumeVersion | None = None
    review_diagnosis: ReviewDiagnosis | None = None
    guardrail_report: ResumeGuardrailReport | None = None
    export_text_report: ResumeExportTextReport | None = None
    provider_rewrite_report: ProviderRewriteReport | None = None
    error: str | None = None


class GenerateFromJDBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_id: str
    results: list[GenerateFromJDBatchResult]
