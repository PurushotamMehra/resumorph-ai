import asyncio
from typing import Any

from app.ai.base import BaseAIProvider
from app.schemas.generated_resume import (
    ResumeBulletItem,
    ResumeContact,
    ResumeExperienceItem,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.job_target import (
    EvidenceRetrievalResult,
    JDAnalysis,
    JDResumeGenerationSettings,
    JDResumePlan,
    JDResumePlanItem,
    JDResumeScoringRubric,
    JobTarget,
    SelectedProfileContent,
)
from app.schemas.master_profile import MasterProfile
from app.services.ai_resume_critic import (
    critique_resume,
    critique_resume_deterministic,
)
from app.services.jd_resume_generator import generate_jd_specific_resume
from app.services.resume_evidence_cards import extract_evidence_cards


class InvalidCriticProvider(BaseAIProvider):
    def __init__(self) -> None:
        super().__init__(api_key="test-key", model_name="critic-test")

    @property
    def name(self) -> str:
        return "test"

    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "not json"}}]}

    async def analyze_resume(self, resume_text: str, job_description: str):
        raise NotImplementedError

    async def generate_resume(
        self, resume_text, job_description, analysis=None, options=None
    ):
        raise NotImplementedError


def test_critic_produces_score_breakdown_for_resume() -> None:
    report = critique_resume_deterministic(
        resume=_resume(),
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"], preferred=["FastAPI"]),
        resume_plan=_plan(),
        evidence_retrieval=EvidenceRetrievalResult(
            attempted=True, used=True, ranked_cards=[]
        ),
        settings=JDResumeGenerationSettings(),
    )

    assert report.scores.overall_score >= 0
    assert report.scores.ats_match_score >= 0
    assert report.scores.source_boundary_score >= 0
    assert report.auto_edit_pass_ran is False
    assert report.auto_edits_applied == []


def test_missing_required_jd_keyword_is_flagged() -> None:
    report = critique_resume_deterministic(
        resume=_resume(),
        profile=_profile(),
        jd_analysis=_analysis(required=["Kubernetes"]),
        rubric=_rubric(required=["Kubernetes"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    assert any(
        issue.issue_type == "missing_required_keyword" and "Kubernetes" in issue.problem
        for issue in report.issues
    )


def test_duplicate_bullet_is_flagged() -> None:
    resume = _resume(
        bullets=[
            "Built Python FastAPI services with PostgreSQL.",
            "Built Python FastAPI services with PostgreSQL.",
        ]
    )

    report = critique_resume_deterministic(
        resume=resume,
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    assert any(issue.issue_type == "duplicate_bullet" for issue in report.issues)
    assert any(
        suggestion.action == "remove_duplicate_bullet"
        for suggestion in report.edit_suggestions
    )


def test_same_metric_outcome_method_bullets_are_flagged_as_duplicate() -> None:
    resume = _resume()
    resume.experience[0].bullets = [
        ResumeBulletItem(
            text="Reduced AI response latency by 27% through optimized retrieval filters, backend response assembly, and frontend streaming rendering.",
            source_ids=["exp_backend.achievement.1"],
        ),
        ResumeBulletItem(
            text="Reduced average AI response latency by 27% by optimizing retrieval filters, backend response assembly, and frontend streaming rendering.",
            source_ids=["exp_backend.candidate.1"],
        ),
    ]

    report = critique_resume_deterministic(
        resume=resume,
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    duplicate = next(
        issue for issue in report.issues if issue.issue_type == "duplicate_bullet"
    )
    assert duplicate.safe_to_auto_apply is True
    assert any(
        suggestion.action == "remove_duplicate_bullet"
        for suggestion in report.edit_suggestions
    )


def test_shared_technology_bullets_with_different_outcomes_are_not_duplicates() -> None:
    resume = _resume(
        bullets=[
            "Built Python FastAPI APIs with PostgreSQL for document ingestion workflows.",
            "Improved report generation throughput by 2.1x with Celery workers and PostgreSQL query tuning.",
        ]
    )

    report = critique_resume_deterministic(
        resume=resume,
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    assert not any(issue.issue_type == "duplicate_bullet" for issue in report.issues)


def test_same_project_workflow_bullets_with_shared_phrase_are_flagged() -> None:
    resume = _resume(
        project_bullets=[
            ResumeBulletItem(
                text="Built a workflow automation app with planner-executor orchestration, tool calling, task tracking, human approval checkpoints, and action history.",
                source_ids=["project_workflow"],
            ),
            ResumeBulletItem(
                text="Built a planner-executor workflow that decomposes user requests into steps, selects tools, executes actions, and returns structured results with human approval checkpoints.",
                source_ids=["project_workflow.candidate.1"],
            ),
        ]
    )

    report = critique_resume_deterministic(
        resume=resume,
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    assert any(
        issue.issue_type == "duplicate_bullet" and issue.section == "projects"
        for issue in report.issues
    )


def test_metric_wording_risk_is_flagged_for_label_drift() -> None:
    profile = _profile(
        project_impact=["Reduced feedback review effort by 22% through review UI."]
    )
    metric_card = next(
        card for card in extract_evidence_cards(profile) if "22%" in card.fact_text
    )
    resume = _resume(
        project_bullets=[
            ResumeBulletItem(
                text="Improved retrieval precision by 22% through review UI.",
                source_ids=[metric_card.id],
                source_evidence=[metric_card.fact_text],
            )
        ]
    )

    report = critique_resume_deterministic(
        resume=resume,
        profile=profile,
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    assert any(issue.issue_type == "metric_wording_risk" for issue in report.issues)
    assert any(
        suggestion.action == "normalize_metric_wording"
        for suggestion in report.edit_suggestions
    )


def test_high_priority_project_omitted_while_low_priority_included_is_flagged() -> None:
    report = critique_resume_deterministic(
        resume=_resume(project_name="Low Priority Project"),
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    assert any(issue.issue_type == "weak_project_selection" for issue in report.issues)
    assert any(
        suggestion.action == "replace_project"
        and suggestion.suggested_text == "High Priority Project"
        for suggestion in report.edit_suggestions
    )


def test_dense_low_unique_project_tail_is_flagged_without_hardcoded_names() -> None:
    resume = _resume_with_projects(
        [
            ResumeProjectItem(
                name="Primary API Platform",
                technologies=["Python", "FastAPI", "PostgreSQL"],
                bullets=[
                    ResumeBulletItem(text="Built Python FastAPI APIs with PostgreSQL."),
                    ResumeBulletItem(
                        text="Improved backend reliability for API workflows."
                    ),
                    ResumeBulletItem(text="Added admin reporting for API operations."),
                ],
            ),
            ResumeProjectItem(
                name="Workflow Automation",
                technologies=["Python", "Redis"],
                bullets=[
                    ResumeBulletItem(
                        text="Built Python workflow automation with Redis queues."
                    ),
                    ResumeBulletItem(
                        text="Validated task processing with failure handling."
                    ),
                ],
            ),
            ResumeProjectItem(
                name="Small Static Utility",
                technologies=["HTML"],
                bullets=[ResumeBulletItem(text="Built a static HTML utility page.")],
            ),
        ]
    )

    report = critique_resume_deterministic(
        resume=resume,
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"], preferred=["FastAPI", "PostgreSQL"]),
        resume_plan=None,
        settings=JDResumeGenerationSettings(),
    )

    assert any(issue.issue_type == "weak_project_selection" for issue in report.issues)


def test_awkward_summary_wording_is_flagged() -> None:
    resume = _resume().model_copy(
        update={
            "summary": "Backend Engineer. Hands-on experience to deliver Python APIs and reliable backend workflows."
        }
    )

    report = critique_resume_deterministic(
        resume=resume,
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    assert any(
        issue.issue_type == "weak_human_readability" and issue.section == "summary"
        for issue in report.issues
    )
    assert any(
        suggestion.section == "summary" and suggestion.action == "manual_review"
        for suggestion in report.edit_suggestions
    )


def test_unsupported_suspicious_claim_is_suggestion_only() -> None:
    resume = _resume(
        bullets=["Built production-grade platform at scale for millions of users."]
    )

    report = critique_resume_deterministic(
        resume=resume,
        profile=_profile(),
        jd_analysis=_analysis(),
        rubric=_rubric(required=["Python"]),
        resume_plan=_plan(),
        settings=JDResumeGenerationSettings(),
    )

    issue = next(
        issue for issue in report.issues if issue.issue_type == "unsupported_claim_risk"
    )
    assert issue.safe_to_auto_apply is False
    assert report.auto_edits_applied == []


def test_safe_edit_suggestions_are_persisted_in_generated_resume_diagnostics() -> None:
    profile = _profile(project_impact=["Built cache for job processing."]).model_copy(
        update={"projects": [], "extra_notes": ["Used Redis for job processing."]}
    )
    analysis = _analysis(required=["Redis"])
    selected = SelectedProfileContent(
        selected_skills=["Python"],
        selected_projects=[],
        selected_experience=[
            {
                "id": "exp_backend",
                "role": "Backend Engineer",
                "company": "ExampleCo",
                "achievements": ["Built Python APIs."],
                "tools": ["Python"],
            }
        ],
    )

    version = generate_jd_specific_resume(
        profile=profile,
        target=JobTarget(
            title="Backend Engineer",
            company="ExampleCo",
            raw_job_description="Backend role requiring Redis and Python services.",
        ),
        analysis=analysis,
        selected=selected,
        settings=JDResumeGenerationSettings(),
        jd_scoring_rubric=_rubric(required=["Redis"]),
        resume_plan=_plan(),
    )

    diagnostics = version.layout_diagnostics
    assert "resume_critic_report" in diagnostics
    assert "resume_edit_suggestions" in diagnostics
    assert any(
        item["action"] == "add_supported_keyword" and item["suggested_text"] == "Redis"
        for item in diagnostics["resume_edit_suggestions"]
    )


def test_ai_critic_fallback_keeps_deterministic_report_on_invalid_json() -> None:
    report = asyncio.run(
        critique_resume(
            resume=_resume(),
            profile=_profile(),
            jd_analysis=_analysis(required=["Kubernetes"]),
            rubric=_rubric(required=["Kubernetes"]),
            resume_plan=_plan(),
            settings=JDResumeGenerationSettings(),
            provider=InvalidCriticProvider(),
        )
    )

    assert report.critic_fallback_used is True
    assert report.critic_failed_reason
    assert any(
        issue.issue_type == "missing_required_keyword" for issue in report.issues
    )


def _profile(project_impact: list[str] | None = None) -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "personal": {"name": "Jane Candidate", "email": "jane@example.com"},
            "summary": "Backend engineer building Python APIs.",
            "skills": {
                "languages": ["Python"],
                "backend": ["FastAPI"],
                "databases": ["PostgreSQL"],
            },
            "experience": [
                {
                    "id": "exp_backend",
                    "company": "ExampleCo",
                    "role": "Backend Engineer",
                    "achievements": ["Built Python FastAPI services with PostgreSQL."],
                    "tools": ["Python", "FastAPI", "PostgreSQL"],
                }
            ],
            "projects": [
                {
                    "id": "project_high",
                    "name": "High Priority Project",
                    "description": "Python service with strong JD alignment.",
                    "tech_stack": ["Python", "FastAPI"],
                    "impact": project_impact
                    or ["Reduced feedback review effort by 22% through review UI."],
                },
                {
                    "id": "project_low",
                    "name": "Low Priority Project",
                    "description": "Lower priority utility.",
                    "tech_stack": ["HTML"],
                    "impact": ["Built a static page."],
                },
            ],
        }
    )


def _analysis(required: list[str] | None = None) -> JDAnalysis:
    return JDAnalysis(
        required_skills=required or ["Python"],
        preferred_skills=["FastAPI"],
        responsibilities=["Build backend services"],
        tools_platforms_frameworks=["PostgreSQL"],
        keywords=[*(required or ["Python"]), "FastAPI", "PostgreSQL"],
        role_category="backend_engineer",
    )


def _rubric(
    required: list[str], preferred: list[str] | None = None
) -> JDResumeScoringRubric:
    return JDResumeScoringRubric(
        target_role="Backend Engineer",
        role_family="backend_engineer",
        required_keywords=required,
        preferred_keywords=preferred or [],
        high_value_keywords=[*required, *(preferred or [])],
    )


def _plan() -> JDResumePlan:
    return JDResumePlan(
        target_role="Backend Engineer",
        role_family="backend_engineer",
        project_plan=[
            JDResumePlanItem(
                source_id="project_high",
                source_label="High Priority Project",
                priority_score=90,
                include=True,
                target_bullet_count=1,
            ),
            JDResumePlanItem(
                source_id="project_low",
                source_label="Low Priority Project",
                priority_score=20,
                include=False,
                target_bullet_count=1,
            ),
        ],
    )


def _resume(
    bullets: list[str] | None = None,
    project_name: str = "High Priority Project",
    project_bullets: list[ResumeBulletItem] | None = None,
) -> StructuredResume:
    return StructuredResume(
        contact=ResumeContact(name="Jane Candidate", email="jane@example.com"),
        summary="Backend Engineer with Python and FastAPI experience.",
        skills=[
            ResumeSkillGroup(label="Targeted Skills", skills=["Python", "FastAPI"])
        ],
        experience=[
            ResumeExperienceItem(
                title="Backend Engineer",
                company="ExampleCo",
                bullets=[
                    ResumeBulletItem(text=text)
                    for text in (
                        bullets or ["Built Python FastAPI services with PostgreSQL."]
                    )
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name=project_name,
                technologies=["Python"],
                bullets=project_bullets
                or [
                    ResumeBulletItem(
                        text="Built Python service with FastAPI and PostgreSQL."
                    )
                ],
            )
        ],
    )


def _resume_with_projects(projects: list[ResumeProjectItem]) -> StructuredResume:
    resume = _resume()
    return resume.model_copy(update={"projects": projects})
