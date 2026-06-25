from app.schemas.generated_resume import (
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeContact,
    ResumeEducationItem,
    ResumeExperienceItem,
    ResumeGenerationOptions,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.job_target import (
    JDAnalysis,
    JDResumeGenerationSettings,
    JDResumePlan,
    JDResumePlanItem,
    JobTarget,
)
from app.schemas.master_profile import MasterProfile
from app.services.jd_resume_generator import generate_jd_specific_resume
from app.services.resume_layout_usage import estimate_resume_layout_usage
from app.services.resume_missing_evidence import (
    MissingEvidenceCandidate,
    apply_render_aware_content_fill,
    build_missing_evidence_queue,
    _add_candidate_to_resume,
)
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.profile_relevance import select_relevant_profile_content
from tests.test_resume_excellence_editor import full_stack_profile


def _analysis() -> JDAnalysis:
    return JDAnalysis(
        required_skills=["React", "FastAPI", "RAG", "LangGraph", "AI guardrails"],
        preferred_skills=["tool calling", "retrieval evaluation", "feedback flows"],
        tools_platforms_frameworks=[
            "PostgreSQL",
            "pgvector",
            "Redis",
            "Docker",
        ],
        keywords=[
            "full-stack ai",
            "source grounding",
            "fallback handling",
            "workflow automation",
            "benchmark",
        ],
        role_category="ai_engineer",
    )


def _sparse_resume() -> StructuredResume:
    return StructuredResume(
        contact=ResumeContact(name="Ishaan Kulkarni", email="ishaan@example.com"),
        summary="Full-Stack AI Engineer building React, FastAPI, and RAG systems.",
        skills=[
            ResumeSkillGroup(
                label="Targeted Skills",
                skills=[
                    "React",
                    "TypeScript",
                    "Python",
                    "FastAPI",
                    "RAG",
                    "LangGraph",
                    "PostgreSQL",
                    "pgvector",
                    "Redis",
                    "Docker",
                ],
            )
        ],
        experience=[
            ResumeExperienceItem(
                title="Full-Stack AI Engineer",
                company="NovaLens AI",
                start_date="2025-04",
                end_date="Present",
                bullets=[
                    ResumeBulletItem(
                        text="Built React and FastAPI services for AI review workflows.",
                        source_evidence=[
                            "Built React, TypeScript, FastAPI, PostgreSQL, Redis, and Docker services for AI workflows."
                        ],
                    )
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="InsightChat AI",
                technologies=["React", "FastAPI", "PostgreSQL", "pgvector"],
                bullets=[
                    ResumeBulletItem(
                        text="Built document upload, chunking, pgvector search, streaming AI chat, and source citation panels.",
                        source_evidence=[
                            "Built document upload, chunking, pgvector search, streaming AI chat, source citation panels, feedback controls, and admin review workflows."
                        ],
                    )
                ],
            ),
            ResumeProjectItem(
                name="WorkflowPilot AI",
                technologies=["React", "FastAPI", "LangGraph", "PostgreSQL"],
                bullets=[
                    ResumeBulletItem(
                        text="Built dashboard review flows, structured outputs, tool calling, and human approval checkpoints.",
                        source_evidence=[
                            "Built dashboard review flows, structured outputs, tool calling, task tracking, human approval checkpoints, action history, and approval workflows."
                        ],
                    )
                ],
            ),
        ],
        education=[
            ResumeEducationItem(
                institution="Pune Institute of Computer Technology",
                degree="BE Computer Engineering",
                graduation_date="2026",
            )
        ],
        certifications=[
            ResumeCertificationItem(
                name="Building RAG Applications with Vector Databases",
                issuer="DeepLearning.AI",
                skills=["RAG", "Vector Search", "pgvector"],
            )
        ],
    )


def test_layout_usage_estimator_classifies_sparse_and_returns_sections() -> None:
    report = estimate_resume_layout_usage(_sparse_resume())

    assert report.content_fullness == "too_sparse"
    assert report.estimated_remaining_lines > 0
    assert report.section_line_counts["projects"] > 0
    assert report.section_line_counts["certifications"] > 0


def test_layout_usage_estimator_classifies_balanced_resume() -> None:
    resume = _sparse_resume()
    for project in resume.projects:
        project.bullets.append(
            ResumeBulletItem(
                text="Reduced repeated task setup time by 44% using reusable workflow templates, tool-call validation, and persisted user preferences."
            )
        )
        project.bullets.append(
            ResumeBulletItem(
                text="Achieved 81% benchmark task completion after adding workflow memory and validation checks for multi-step AI actions."
            )
        )
    resume.experience[0].bullets.extend(
        [
            ResumeBulletItem(
                text="Reduced unsupported AI answers by 38% by enforcing source citations and fallback handling."
            ),
            ResumeBulletItem(
                text="Increased user feedback submissions by 22% by adding clearer feedback controls and admin review routing."
            ),
        ]
    )

    report = estimate_resume_layout_usage(resume)

    assert report.content_fullness in {"balanced", "too_dense"}
    assert report.estimated_total_lines >= report.target_min_lines


def test_missing_evidence_queue_detects_strong_omitted_metrics_and_cert() -> None:
    candidates = build_missing_evidence_queue(
        profile=full_stack_profile(),
        resume=_sparse_resume(),
        jd_analysis=_analysis(),
        job_description="Full-Stack AI Engineer with RAG, fallback handling, LangGraph, tool calling, and feedback flows.",
    )
    text = "\n".join(candidate.text for candidate in candidates)

    assert "38%" in text
    assert "44%" in text
    assert "81%" in text
    assert any("LangGraph" in candidate.text for candidate in candidates)


def test_missing_evidence_queue_detects_feedback_metric_when_omitted() -> None:
    profile = full_stack_profile()
    profile.experience[0].achievements.append(
        "Increased user feedback submissions by 22% by adding clearer feedback controls and admin review routing."
    )

    candidates = build_missing_evidence_queue(
        profile=profile,
        resume=_sparse_resume(),
        jd_analysis=_analysis(),
        job_description="Full-Stack AI Engineer feedback flows admin review.",
    )

    assert any("22%" in candidate.text for candidate in candidates)


def test_underfill_missing_evidence_queue_uses_planner_priority_order() -> None:
    plan = JDResumePlan(
        project_plan=[
            JDResumePlanItem(
                source_id="insightchat",
                source_label="InsightChat AI",
                priority_score=10,
                include=False,
                page_fit_priority=0.8,
            ),
            JDResumePlanItem(
                source_id="workflowpilot",
                source_label="WorkflowPilot AI",
                priority_score=90,
                include=True,
                page_fit_priority=0.8,
            ),
        ]
    )

    candidates = build_missing_evidence_queue(
        profile=full_stack_profile(),
        resume=_sparse_resume(),
        jd_analysis=_analysis(),
        job_description="Full-Stack AI Engineer with RAG, fallback handling, LangGraph, tool calling, and feedback flows.",
        resume_plan=plan,
    )

    project_candidates = [
        candidate for candidate in candidates if candidate.section == "projects"
    ]
    assert project_candidates
    assert project_candidates[0].target_item_id == "workflowpilot"
    assert "planner_priority=90" in project_candidates[0].reason


def test_missing_evidence_queue_excludes_facts_already_visible() -> None:
    resume = _sparse_resume()
    resume.projects[0].bullets.append(
        ResumeBulletItem(
            text="Reduced unsupported answers by 38% using citation-backed answer generation, evidence checks, and fallback handling."
        )
    )

    candidates = build_missing_evidence_queue(
        profile=full_stack_profile(),
        resume=resume,
        jd_analysis=_analysis(),
    )

    assert all("38%" not in candidate.text for candidate in candidates)


def test_render_aware_fill_does_not_place_other_experience_under_first_role() -> None:
    resume = _sparse_resume()
    candidate = MissingEvidenceCandidate(
        id="taskgrid.dashboard_load_time",
        type="experience_metric_bullet",
        section="experience",
        target_item_id="taskgrid",
        text="Reduced dashboard load time by 34% by memoizing React views.",
        evidence_source="Reduced dashboard load time by 34% by memoizing React views.",
        metric="34% dashboard load time",
        priority_score=100,
        space_cost_lines=1,
        reason="source-backed metric",
        source_ids=["taskgrid.candidate.0"],
    )

    added = _add_candidate_to_resume(resume, candidate)
    text = render_resume_markdown(resume)

    assert added is False
    assert "Reduced dashboard load time by 34%" not in text
    assert all(
        "taskgrid" not in source_id
        for bullet in resume.experience[0].bullets
        for source_id in bullet.source_ids
    )


def test_render_aware_fill_keeps_restored_experience_source_ids_section_compatible() -> (
    None
):
    profile = full_stack_profile()
    profile.experience[0].achievements.append(
        "Increased user feedback submissions by 22% by adding clearer feedback controls and admin review routing."
    )
    resume = _sparse_resume()

    result = apply_render_aware_content_fill(
        resume,
        profile=profile,
        jd_analysis=_analysis(),
        job_description="feedback flows admin review",
        enable_auto_content_fill=True,
    )

    for bullet in result.resume.experience[0].bullets:
        assert all(
            source_id.startswith("novalens.") or "candidate" not in source_id
            for source_id in bullet.source_ids
        )


def test_auto_fill_default_off_keeps_diagnostics_without_modifying_resume() -> None:
    resume = _sparse_resume()
    before = render_resume_markdown(resume)

    result = apply_render_aware_content_fill(
        resume,
        profile=full_stack_profile(),
        jd_analysis=_analysis(),
        job_description="Full-Stack AI Engineer RAG fallback handling LangGraph.",
    )

    assert render_resume_markdown(result.resume) == before
    assert result.layout_usage_report.content_fullness == "too_sparse"
    assert result.missing_evidence_candidates
    assert result.restored_evidence == []
    assert result.content_fill_status == "too_sparse_candidates_available"


def test_duplicate_project_context_bullet_is_not_restored_when_auto_fill_enabled() -> (
    None
):
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Ishaan Kulkarni"},
            "projects": [
                {
                    "id": "insightchat",
                    "name": "InsightChat AI",
                    "features": [
                        "Built document upload, chunking, pgvector search, streaming AI chat, source citation panels, feedback controls, and admin review workflows."
                    ],
                    "tech_stack": ["React", "FastAPI", "pgvector"],
                }
            ],
        }
    )
    before = render_resume_markdown(_sparse_resume())

    result = apply_render_aware_content_fill(
        _sparse_resume(),
        profile=profile,
        jd_analysis=_analysis(),
        enable_auto_content_fill=True,
    )

    assert render_resume_markdown(result.resume) == before
    assert result.content_fill_status == "no_safe_candidate"
    assert result.missing_evidence_candidates


def test_malformed_restoration_candidate_is_blocked_when_auto_fill_enabled() -> None:
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Ishaan Kulkarni"},
            "projects": [
                {
                    "id": "workflowpilot",
                    "name": "WorkflowPilot AI",
                    "metrics": [
                        "drafts updating records. completed 81% benchmark task completion after adding workflow memory."
                    ],
                    "tech_stack": ["React", "FastAPI", "LangGraph"],
                }
            ],
        }
    )

    result = apply_render_aware_content_fill(
        _sparse_resume(),
        profile=profile,
        jd_analysis=_analysis(),
        job_description="benchmark workflow tasks LangGraph tool calling",
        enable_auto_content_fill=True,
    )
    text = render_resume_markdown(result.resume)

    assert result.content_fill_status == "no_safe_candidate"
    assert "drafts updating records" not in text
    assert "completed 81% benchmark" not in text


def test_sparse_resume_restores_highest_priority_metric_without_duplicates() -> None:
    result = apply_render_aware_content_fill(
        _sparse_resume(),
        profile=full_stack_profile(),
        jd_analysis=_analysis(),
        job_description="Full-Stack AI Engineer RAG source grounding fallback handling.",
        enable_auto_content_fill=True,
    )
    text = render_resume_markdown(result.resume)

    assert result.content_fill_status == "restored"
    assert "38%" in text
    assert text.count("38%") == 1
    assert result.layout_usage_report.estimated_total_lines >= 0
    assert result.layout_usage_report.content_fullness in {"too_sparse", "balanced"}


def test_high_confidence_workflow_metric_is_restored_when_sparse() -> None:
    result = apply_render_aware_content_fill(
        _sparse_resume(),
        profile=full_stack_profile(),
        jd_analysis=_analysis(),
        job_description="Workflow automation with LangGraph, tool-call validation, benchmark workflow tasks, and setup-time reduction.",
        enable_auto_content_fill=True,
    )
    text = render_resume_markdown(result.resume)

    assert "Reduced unsupported AI answers by 38%" in text
    assert (
        "Reduced repeated task setup time by 44%" in text
        or "Completed 81% of benchmark workflow tasks" in text
    )
    assert "drafts updating records" not in text


def test_sparse_resume_restores_second_relevant_cert_when_no_stronger_bullet_exists() -> (
    None
):
    profile = full_stack_profile()
    profile.projects = []
    profile.experience = []
    resume = _sparse_resume()
    resume.projects = []
    resume.experience = []

    result = apply_render_aware_content_fill(
        resume,
        profile=profile,
        jd_analysis=_analysis(),
        job_description="LangGraph RAG Full-Stack AI Engineer",
        enable_auto_content_fill=True,
    )

    assert any("LangGraph" in cert.name for cert in result.resume.certifications)
    assert result.restored_evidence
    assert result.restored_evidence[0].type == "certification"


def test_balanced_and_too_dense_resumes_do_not_add_content() -> None:
    resume = _sparse_resume()
    for _ in range(12):
        resume.experience[0].bullets.append(
            ResumeBulletItem(
                text="Built source-backed AI workflows with React, FastAPI, PostgreSQL, pgvector, Redis, Docker, citations, fallback handling, evaluation checks, and admin review routing."
            )
        )
    before = render_resume_markdown(resume)

    result = apply_render_aware_content_fill(
        resume,
        profile=full_stack_profile(),
        jd_analysis=_analysis(),
        enable_auto_content_fill=True,
    )

    assert render_resume_markdown(result.resume) == before
    assert result.content_fill_status in {"not_needed", "too_dense"}


def test_full_stack_ai_regression_restores_metric_and_keeps_one_page_estimate() -> None:
    result = apply_render_aware_content_fill(
        _sparse_resume(),
        profile=full_stack_profile(),
        jd_analysis=_analysis(),
        job_description=(
            "SignalForge AI Full-Stack AI Engineer needs RAG, source grounding, "
            "fallback handling, LangGraph, tool integrations, and feedback loops."
        ),
        enable_auto_content_fill=True,
    )
    text = render_resume_markdown(result.resume)

    assert any(metric in text for metric in ["38%", "44%", "81%", "22%"])
    assert len([line for line in text.splitlines() if line.startswith("- ")]) == len(
        set(line for line in text.splitlines() if line.startswith("- "))
    )
    assert result.layout_usage_report.page_count_estimate == 1
    assert result.layout_usage_report.estimated_total_lines <= (
        result.layout_usage_report.target_max_lines
    )


def test_jd_specific_generation_runs_layout_fill_diagnostics() -> None:
    profile = full_stack_profile()
    target = JobTarget(
        title="Full-Stack AI Engineer",
        company="SignalForge AI",
        raw_job_description=(
            "Build RAG applications with React, FastAPI, source grounding, "
            "fallback handling, LangGraph, tool calling, and feedback loops."
        ),
    )
    analysis = _analysis()
    selected = select_relevant_profile_content(profile, analysis)

    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        JDResumeGenerationSettings(target_page_count=1, page_limit_mode="strict"),
    )

    assert version.layout_usage_report
    assert version.content_fill_status in {
        "not_needed",
        "restored",
        "no_strong_evidence",
        "no_safe_candidate",
        "diagnostic_only",
        "auto_fill_disabled",
        "too_sparse_candidates_available",
        "too_dense",
    }


def test_master_profile_version_accepts_layout_fill_fields() -> None:
    report = estimate_resume_layout_usage(_sparse_resume()).model_dump()
    options = ResumeGenerationOptions()

    assert options.target_page_count == 1
    assert report["content_fullness"] == "too_sparse"
