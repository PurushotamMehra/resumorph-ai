from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ResumeCriticSeverity = Literal["low", "medium", "high", "blocking"]
ResumeCriticIssueType = Literal[
    "missing_required_keyword",
    "weak_preferred_keyword_coverage",
    "weak_summary",
    "weak_project_selection",
    "duplicate_bullet",
    "vague_bullet",
    "metric_wording_risk",
    "unsupported_claim_risk",
    "source_boundary_risk",
    "overstuffed_section",
    "underused_page_space",
    "layout_risk",
    "weak_human_readability",
    "weak_technical_relevance",
]
ResumeEditAction = Literal[
    "add_supported_keyword",
    "shorten_summary",
    "remove_duplicate_bullet",
    "normalize_metric_wording",
    "remove_unsupported_phrase",
    "replace_project",
    "replace_certification",
    "manual_review",
]


class ResumeScoreBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_score: float = Field(default=100.0, ge=0, le=100)
    ats_match_score: float = Field(default=100.0, ge=0, le=100)
    ai_parser_fit_score: float = Field(default=100.0, ge=0, le=100)
    human_hr_readability_score: float = Field(default=100.0, ge=0, le=100)
    technical_hiring_manager_score: float = Field(default=100.0, ge=0, le=100)
    jd_keyword_coverage_score: float = Field(default=100.0, ge=0, le=100)
    project_selection_score: float = Field(default=100.0, ge=0, le=100)
    evidence_alignment_score: float = Field(default=100.0, ge=0, le=100)
    metric_correctness_score: float = Field(default=100.0, ge=0, le=100)
    bullet_quality_score: float = Field(default=100.0, ge=0, le=100)
    duplicate_repetition_score: float = Field(default=100.0, ge=0, le=100)
    layout_page_fit_score: float = Field(default=100.0, ge=0, le=100)
    source_boundary_score: float = Field(default=100.0, ge=0, le=100)


class ResumeCriticIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_type: ResumeCriticIssueType
    severity: ResumeCriticSeverity
    section: str = ""
    source_id: str | None = None
    source_path: str | None = None
    problem: str
    suggested_fix: str
    evidence_ids: list[str] = Field(default_factory=list)
    safe_to_auto_apply: bool = False


class ResumeEditSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ResumeEditAction
    section: str = ""
    source_id: str | None = None
    source_path: str | None = None
    current_text: str = ""
    suggested_text: str = ""
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)
    safe_to_auto_apply: bool = False


class ResumeCriticReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    critic_version: str = "phase5-foundation-v1"
    mode: Literal["deterministic", "deterministic_ai_assisted"] = "deterministic"
    scores: ResumeScoreBreakdown = Field(default_factory=ResumeScoreBreakdown)
    issues: list[ResumeCriticIssue] = Field(default_factory=list)
    edit_suggestions: list[ResumeEditSuggestion] = Field(default_factory=list)
    auto_edits_applied: list[str] = Field(default_factory=list)
    auto_edit_pass_ran: bool = False
    critic_fallback_used: bool = False
    critic_failed_reason: str | None = None
    summary: str = ""
