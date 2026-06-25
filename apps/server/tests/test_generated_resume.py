import asyncio
from datetime import UTC, datetime
from io import BytesIO
import json
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient
import pytest

from app.ai.mock import MockProvider
import app.api.endpoints.generated_resume as generated_resume_endpoint
from app.api.endpoints.generated_resume import (
    get_master_profile_store,
    get_resume_template_store,
    get_resume_version_store,
)
from app.main import app
from app.schemas.analysis import ResumeAnalysisResult
from app.schemas.generated_resume import (
    GeneratedResumeResult,
    GenerateResumeRequest,
    GeneratedResumeVersion,
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeContact,
    ResumeEducationItem,
    ResumeExperienceItem,
    ResumeGenerationOptions,
    ResumeLink,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.job_target import JDResumePlan, JDResumePlanItem
from app.schemas.master_profile import MasterProfile
from app.services.resume_fit import (
    FitCandidatePool,
    STRICT_RENDERING_UNAVAILABLE_MESSAGE,
    StrictResumeFitError,
    enforce_rendered_page_limit,
)
from app.services.resume_export import export_resume_markdown, export_resume_tex
from app.services.resume_generation_validator import validate_generated_resume
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.fit_candidate_pool import build_fit_candidate_pool
from app.services.resume_section_boundaries import section_boundary_issues
from app.services.resume_template_store import ResumeTemplateStore
from app.services.resume_version_store import ResumeVersionStore
from app.services.master_profile_store import MasterProfileStore


RESUME_TEXT = (
    "Backend Engineer\n"
    "- Built Python APIs with FastAPI and SQL.\n"
    "- Improved service reliability for internal users."
)
JOB_DESCRIPTION = (
    "Backend Engineer\n"
    "Build reliable Python APIs with FastAPI, SQL, monitoring, and cloud services."
)
RICH_RESUME_TEXT = (
    "Jane Candidate\n"
    "Senior Backend Engineer | Acme Health | 2021-Present\n"
    "- Reduced API latency by 38% by profiling FastAPI endpoints and optimizing SQL queries.\n"
    "- Built claims ingestion service with Python, FastAPI, PostgreSQL, and Celery.\n"
    "- Mentored engineers on production debugging and incident reviews.\n"
    "Education\n"
    "State University, BS Computer Science\n"
)
RICH_JOB_DESCRIPTION = (
    "Senior Backend Engineer role using Python, FastAPI, PostgreSQL, Celery, "
    "monitoring, and production reliability."
)


def test_generated_resume_schema_validation() -> None:
    version = GeneratedResumeVersion(
        title="Backend Engineer draft",
        provider="mock",
        model=None,
        created_at=datetime.now(UTC),
        original_resume_text=RESUME_TEXT,
        job_description=JOB_DESCRIPTION,
        generated_resume_markdown="# [Your Name]\n\n## Summary\n\nBackend engineer.",
        analysis_summary="Good match.",
        ats_score=82,
        matched_keywords=["python"],
        missing_keywords=["monitoring"],
    )

    assert version.id
    assert version.generated_resume_markdown.startswith("#")
    assert version.ats_score == 82
    assert version.target_page_count == 1
    assert version.page_limit_mode == "strict"
    assert version.content_density == "balanced"


def test_generate_resume_request_defaults_are_applied() -> None:
    request = GenerateResumeRequest(
        resume_text=RESUME_TEXT,
        job_description=JOB_DESCRIPTION,
    )

    assert request.target_page_count == 1
    assert request.page_limit_mode == "strict"
    assert request.content_density == "balanced"
    assert request.rewrite_strategy == "improve_weak_only"
    assert request.generation_options().rewrite_strategy == "improve_weak_only"


def test_generate_resume_request_allows_target_role_without_jd() -> None:
    request = GenerateResumeRequest(
        resume_text=RESUME_TEXT,
        job_description="",
        target_role="Agentic AI Engineer",
    )

    assert request.job_description == ""
    assert request.target_role == "Agentic AI Engineer"


def test_mock_generate_resume_works() -> None:
    provider = MockProvider()

    analysis = asyncio.run(provider.analyze_resume(RESUME_TEXT, JOB_DESCRIPTION))
    generated = asyncio.run(
        provider.generate_resume(RESUME_TEXT, JOB_DESCRIPTION, analysis)
    )

    assert "# [Your Name]" in generated.generated_resume_markdown
    assert "## Experience" in generated.generated_resume_markdown
    assert generated.structured_resume is not None
    assert generated.structured_resume.experience
    bullet = generated.structured_resume.experience[0].bullets[0]
    assert bullet.source_evidence
    assert bullet.confidence > 0
    assert bullet.needs_user_metric
    assert generated.warnings
    assert generated.length_warnings


def test_generated_resume_validation_flags_unsupported_facts() -> None:
    generated = GeneratedResumeResult(
        generated_resume_markdown="# Jane\n\n## Experience\n\n- Built Kubernetes platform.",
        structured_resume=StructuredResume(
            experience=[
                ResumeExperienceItem(
                    title="Principal AI Architect",
                    company="Invented Corp",
                    start_date="2024",
                    bullets=[
                        ResumeBulletItem(
                            text="Delivered Kubernetes platform for 2M users.",
                            source_evidence=[],
                            confidence=0.1,
                        )
                    ],
                )
            ],
            certifications=[
                ResumeCertificationItem(name="AWS Certified Solutions Architect")
            ],
        ),
    )

    validated = validate_generated_resume(generated, RICH_RESUME_TEXT)

    warnings = "\n".join(validated.warnings)
    assert "Invented Corp" in warnings
    assert "Principal AI Architect" in warnings
    assert "AWS Certified Solutions Architect" in warnings
    assert "Missing source evidence" in warnings
    assert "Possible unsupported metric" in warnings


def test_generated_resume_validation_removes_missing_metric_placeholder() -> None:
    generated = GeneratedResumeResult(
        generated_resume_markdown="# Jane\n\n## Experience\n\n- Mentored engineers.",
        structured_resume=StructuredResume(
            experience=[
                ResumeExperienceItem(
                    title="Senior Backend Engineer",
                    company="Acme Health",
                    bullets=[
                        ResumeBulletItem(
                            text=(
                                "Mentored engineers on production debugging as measured by [add metric]."
                            ),
                            source_evidence=[
                                "Mentored engineers on production debugging and incident reviews."
                            ],
                            confidence=0.9,
                            needs_user_metric=True,
                        )
                    ],
                )
            ]
        ),
    )

    validated = validate_generated_resume(generated, RICH_RESUME_TEXT)
    bullet = validated.structured_resume.experience[0].bullets[0]

    assert "[add metric]" not in bullet.text
    assert any(
        "Removed unsupported metric placeholder" in item for item in validated.warnings
    )


def test_generated_resume_validation_keeps_projects_without_links() -> None:
    generated = GeneratedResumeResult(
        generated_resume_markdown="# Jane\n\n## Projects\n\n- Built RAG assistant.",
        structured_resume=StructuredResume(
            projects=[
                ResumeProjectItem(
                    name="Personal Knowledge Assistant",
                    technologies=["Python", "RAG"],
                    links=[],
                    bullets=[
                        ResumeBulletItem(
                            text="Built an AI personal knowledge assistant using RAG and vector search.",
                            source_evidence=[
                                "Built an AI personal knowledge assistant using RAG and vector search."
                            ],
                            confidence=0.9,
                        )
                    ],
                )
            ]
        ),
    )

    validated = validate_generated_resume(
        generated,
        "Built an AI personal knowledge assistant using RAG and vector search.",
    )

    assert (
        validated.structured_resume.projects[0].name == "Personal Knowledge Assistant"
    )


def test_generated_resume_validation_allows_composed_degree_and_branch() -> None:
    generated = GeneratedResumeResult(
        generated_resume_markdown="# Jane\n\n## Education\n\nState University.",
        structured_resume=StructuredResume(
            education=[
                ResumeEducationItem(
                    institution="State University",
                    degree="Bachelor of Science in Computer Science",
                )
            ]
        ),
    )

    validated = validate_generated_resume(
        generated,
        "State University\nDegree: Bachelor of Science\nBranch: Computer Science",
    )

    assert not any(
        "Bachelor of Science in Computer Science" in item for item in validated.warnings
    )


def test_generated_resume_validation_removes_empty_sections_only() -> None:
    generated = GeneratedResumeResult(
        generated_resume_markdown="# Jane\n\n## Projects\n\nEmpty.",
        structured_resume=StructuredResume(
            projects=[
                ResumeProjectItem(name="Empty Project"),
                ResumeProjectItem(
                    name="Linked Project",
                    links=[ResumeLink(label="GitHub", url="https://example.com")],
                ),
            ],
        ),
    )

    validated = validate_generated_resume(generated, "Linked Project")

    assert [project.name for project in validated.structured_resume.projects] == [
        "Linked Project"
    ]


def test_mock_strict_one_page_reduces_content_predictably() -> None:
    provider = MockProvider()
    analysis = asyncio.run(
        provider.analyze_resume(RICH_RESUME_TEXT, RICH_JOB_DESCRIPTION)
    )

    strict = asyncio.run(
        provider.generate_resume(
            RICH_RESUME_TEXT,
            RICH_JOB_DESCRIPTION,
            analysis,
            GenerateResumeRequest(
                resume_text=RICH_RESUME_TEXT,
                job_description=RICH_JOB_DESCRIPTION,
                target_page_count=1,
                page_limit_mode="strict",
                content_density="balanced",
            ).generation_options(),
        )
    )
    fuller = asyncio.run(
        provider.generate_resume(
            RICH_RESUME_TEXT,
            RICH_JOB_DESCRIPTION,
            analysis,
            GenerateResumeRequest(
                resume_text=RICH_RESUME_TEXT,
                job_description=RICH_JOB_DESCRIPTION,
                target_page_count=2,
                page_limit_mode="preferred",
                content_density="detailed",
            ).generation_options(),
        )
    )

    strict_bullets = strict.structured_resume.experience[0].bullets
    fuller_bullets = fuller.structured_resume.experience[0].bullets
    assert len(strict_bullets) == 1
    assert len(fuller_bullets) == 2
    assert "Reduced API latency by 38%" in strict_bullets[0].text
    assert strict.length_warnings


def test_strict_fit_loop_prunes_until_actual_pdf_is_one_page(
    monkeypatch,
) -> None:
    _patch_pdf_counting(
        monkeypatch,
        lambda tex: 2 if "Project Three" in tex else 1,
    )
    resume = _oversized_structured_resume(certifications=False, project_count=3)

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
        ).generation_options(),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert [project.name for project in result.structured_resume.projects] == [
        "Project One",
        "Project Two",
    ]
    assert "Project Three" not in result.markdown


def test_strict_fit_keeps_high_priority_planner_project_when_one_project_drops(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda tex: 2 if "Project Two" in tex else 1)
    resume = _oversized_structured_resume(certifications=False, project_count=3)
    plan = JDResumePlan(
        project_plan=[
            JDResumePlanItem(
                source_id="project_one",
                source_label="Project One",
                priority_score=40,
                include=True,
                page_fit_priority=0.8,
            ),
            JDResumePlanItem(
                source_id="project_two",
                source_label="Project Two",
                priority_score=8,
                include=False,
                page_fit_priority=0.8,
            ),
            JDResumePlanItem(
                source_id="project_three",
                source_label="Project Three",
                priority_score=80,
                include=True,
                page_fit_priority=0.8,
            ),
        ]
    )

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
        ).generation_options(),
        "jake_latex",
        resume_plan=plan,
    )

    assert [project.name for project in result.structured_resume.projects] == [
        "Project Three",
        "Project One",
    ]
    assert "Project Two" not in result.markdown


def test_strict_fit_keeps_high_priority_planner_certification_when_one_cert_drops(
    monkeypatch,
) -> None:
    _patch_pdf_counting(
        monkeypatch, lambda tex: 2 if "Cloud Practitioner" in tex else 1
    )
    resume = _oversized_structured_resume(certifications=True, project_count=1)
    plan = JDResumePlan(
        certification_plan=[
            JDResumePlanItem(
                source_id="cloud",
                source_label="Cloud Practitioner",
                priority_score=10,
                include=False,
                page_fit_priority=1.0,
            ),
            JDResumePlanItem(
                source_id="rag",
                source_label="RAG Foundations",
                priority_score=70,
                include=True,
                page_fit_priority=1.0,
            ),
        ]
    )

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
        ).generation_options(),
        "jake_latex",
        resume_plan=plan,
    )

    assert [cert.name for cert in result.structured_resume.certifications] == [
        "RAG Foundations"
    ]
    assert result.layout_diagnostics["content_pruned"][0]["text"] == (
        "Cloud Practitioner"
    )


def test_strict_fit_tries_layout_density_before_pruning(
    monkeypatch,
) -> None:
    _patch_pdf_counting(
        monkeypatch,
        lambda tex: 1 if "\\addtolength{\\textheight}{1.28in}" in tex else 2,
    )
    resume = _oversized_structured_resume(certifications=False, project_count=3)

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
        ).generation_options(),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert [
        item["layout_density"] for item in result.layout_diagnostics["density_attempts"]
    ] == [
        "balanced",
        "dense",
        "compact",
    ]
    assert [project.name for project in result.structured_resume.projects] == [
        "Project One",
        "Project Two",
        "Project Three",
    ]
    assert result.layout_diagnostics["layout_density_used"] == "compact"
    assert result.layout_diagnostics["fit_strategy"] == "density_then_prune"


def test_fit_diagnostics_record_pruned_and_backfilled_content(
    monkeypatch,
) -> None:
    _patch_pdf_counting(
        monkeypatch,
        lambda tex: 2 if "Added third bullet" in tex else 1,
    )
    resume = _oversized_structured_resume(certifications=False, project_count=3)
    for project in resume.projects:
        project.bullets.extend(
            [
                ResumeBulletItem(
                    text=f"Added second FastAPI API bullet for {project.name}.",
                    source_ids=[f"{project.name}:second"],
                ),
                ResumeBulletItem(
                    text=f"Added third bullet for {project.name}.",
                    source_ids=[f"{project.name}:third"],
                ),
            ]
        )

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    diagnostics = result.layout_diagnostics
    assert diagnostics["content_pruned"]
    assert diagnostics["content_backfilled"]
    assert any("source_ids" in item for item in diagnostics["content_pruned"])


def test_backfill_rejects_duplicate_and_malformed_bullets(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _oversized_structured_resume(certifications=False, project_count=1)
    pool = FitCandidatePool(
        experience_bullets=[
            ("duplicate", resume.experience[0].bullets[0]),
            (
                "malformed",
                ResumeBulletItem(text="{bad malformed fragment"),
            ),
        ]
    )

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
        candidate_pool=pool,
    )

    bullet_texts = [
        bullet.text
        for item in result.structured_resume.experience
        for bullet in item.bullets
    ]
    assert len(bullet_texts) == len(set(bullet_texts))
    assert "{bad malformed fragment" not in bullet_texts


def test_strict_fit_drops_certifications_before_allowing_second_page(
    monkeypatch,
) -> None:
    _patch_pdf_counting(
        monkeypatch,
        lambda tex: 2 if "\\section{Certifications}" in tex else 1,
    )
    resume = _oversized_structured_resume(certifications=True, project_count=1)

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
        ).generation_options(),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert result.structured_resume.certifications == []
    assert "Certifications" not in result.markdown
    assert any(
        "removed a lower-priority certification" in item for item in result.warnings
    )


def test_strict_balanced_fit_keeps_candidate_rich_resume_when_pdf_fits(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _oversized_structured_resume(certifications=True, project_count=3)
    resume.certifications.extend(
        [
            ResumeCertificationItem(name="Extra Cert 1", issuer="Example"),
            ResumeCertificationItem(name="Extra Cert 2", issuer="Example"),
        ]
    )
    for project in resume.projects:
        project.bullets.extend(
            [
                ResumeBulletItem(text=f"Added second bullet for {project.name}."),
                ResumeBulletItem(text=f"Added third bullet for {project.name}."),
            ]
        )

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert len(result.structured_resume.certifications) == 4
    assert all(project.bullets for project in result.structured_resume.projects)
    assert result.density_status in {"comfortable", "tight"}
    assert not any(
        "highest-priority certifications" in item for item in result.warnings
    )
    assert any(
        "Ranked strict one-page content by target/JD relevance" in item
        for item in result.fit_decisions
    )


def test_strict_fit_backfills_high_value_project_bullet_after_pruning(
    monkeypatch,
) -> None:
    _patch_pdf_counting(
        monkeypatch,
        lambda tex: 2 if "Added third bullet" in tex else 1,
    )
    resume = _oversized_structured_resume(certifications=False, project_count=3)
    for project in resume.projects:
        project.bullets.extend(
            [
                ResumeBulletItem(
                    text=f"Added second FastAPI API bullet for {project.name}."
                ),
                ResumeBulletItem(text=f"Added third bullet for {project.name}."),
            ]
        )

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert not any(
        any("Added third bullet" in bullet.text for bullet in project.bullets)
        for project in result.structured_resume.projects
    )
    assert result.layout_diagnostics["page_count"] == 1


def test_strict_fit_rejects_backfill_that_exceeds_page_limit(
    monkeypatch,
) -> None:
    _patch_pdf_counting(
        monkeypatch,
        lambda tex: 2 if "Added second FastAPI API bullet" in tex else 1,
    )
    resume = _oversized_structured_resume(certifications=False, project_count=3)
    for project in resume.projects:
        project.bullets.append(
            ResumeBulletItem(
                text=f"Added second FastAPI API bullet for {project.name}."
            )
        )

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert "Added second FastAPI API bullet" not in result.markdown
    assert result.layout_diagnostics["page_count"] == 1
    assert not any("Rejected backfill" in item for item in result.warnings)


def test_density_not_tight_when_pruned_page_is_underfilled(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _oversized_structured_resume(certifications=True, project_count=1)
    resume.certifications.extend(
        [ResumeCertificationItem(name="Extra Cert", issuer="Example")]
    )

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert result.density_status in {"underfilled", "comfortable"}
    assert not any("density is tight" in item for item in result.warnings)


def test_agentic_target_keeps_ai_vector_and_eval_content_over_mobile(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _targeting_structured_resume()

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description="",
            target_role="Agentic AI Engineer",
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    project_names = [project.name for project in result.structured_resume.projects]
    certification_names = [
        certification.name for certification in result.structured_resume.certifications
    ]
    skill_labels = [group.label for group in result.structured_resume.skills]

    assert project_names[:3] == [
        "Agent Workbench",
        "Vector Search Platform",
        "LLM Evaluation Harness",
    ]
    assert set(certification_names[:2]) == {
        "Vector Search and Retrieval Systems",
        "LLM Evaluation for Agentic Workflows",
    }
    assert skill_labels[0] == "AI Engineering"
    assert set(skill_labels[1:3]) == {"Backend", "Databases"}
    assert project_names.index("Flutter Mobile UI") > project_names.index(
        "LLM Evaluation Harness"
    )
    assert any(
        "Top project after ranking: Agent Workbench" in item
        for item in result.fit_decisions
    )
    assert any("Dropped" not in item for item in result.warnings)


def test_mobile_target_keeps_flutter_content_over_backend_only(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _targeting_structured_resume()

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description="",
            target_role="Flutter Mobile Engineer",
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    assert result.structured_resume.projects[0].name == "Flutter Mobile UI"
    assert result.structured_resume.certifications[0].name == "Flutter Mobile Apps"
    assert result.structured_resume.skills[0].label == "Mobile"


def test_backend_target_keeps_api_database_skills_over_mobile_ui(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _targeting_structured_resume()

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description="",
            target_role="Backend Engineer",
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    labels = [group.label for group in result.structured_resume.skills]
    assert labels[:2] == ["Backend", "Databases"]
    assert result.structured_resume.projects[0].name == "FastAPI Platform APIs"


def test_jd_keywords_override_generic_target_ordering(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _targeting_structured_resume()

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=(
                "We need Flutter, Dart, offline-first local storage, mobile app UX, "
                "Android and iOS delivery."
            ),
            target_role="Backend Engineer",
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    assert result.structured_resume.projects[0].name == "Flutter Mobile UI"
    assert result.structured_resume.skills[0].label == "Mobile"


def test_relevance_tie_breaking_is_deterministic(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _targeting_structured_resume()
    resume.projects = [
        ResumeProjectItem(
            name="API Project Alpha",
            technologies=["FastAPI", "PostgreSQL"],
            bullets=[ResumeBulletItem(text="Built FastAPI PostgreSQL APIs.")],
        ),
        ResumeProjectItem(
            name="API Project Beta",
            technologies=["FastAPI", "PostgreSQL"],
            bullets=[ResumeBulletItem(text="Built FastAPI PostgreSQL APIs.")],
        ),
        *resume.projects,
    ]

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description="",
            target_role="Backend Engineer",
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    project_names = [project.name for project in result.structured_resume.projects]
    assert project_names.index("API Project Alpha") < project_names.index(
        "API Project Beta"
    )


def test_missing_links_do_not_reduce_relevance(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = _targeting_structured_resume()
    resume.projects[1].links = []
    resume.certifications[0].credential_url = None

    result = enforce_rendered_page_limit(
        resume,
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description="",
            target_role="Agentic AI Engineer",
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
        ).generation_options(),
        "jake_latex",
    )

    assert result.structured_resume.projects[0].name == "Agent Workbench"
    assert any(
        certification.name == "Vector Search and Retrieval Systems"
        for certification in result.structured_resume.certifications[:2]
    )


def test_product_manager_target_prioritizes_product_content(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    result = enforce_rendered_page_limit(
        _role_agnostic_structured_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Product Manager",
            target_keywords=[
                "roadmap",
                "stakeholder",
                "prioritization",
                "analytics",
                "launch",
                "user research",
            ],
        ),
        "jake_latex",
    )

    project_names = [project.name for project in result.structured_resume.projects]
    skill_labels = [group.label for group in result.structured_resume.skills]
    assert project_names[:2] == ["Roadmap Launch Planning", "User Research Analytics"]
    assert skill_labels[0] == "Product"
    assert "Code Refactor Utilities" not in project_names[:3]


def test_business_analyst_target_prioritizes_requirements_and_reporting(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    result = enforce_rendered_page_limit(
        _role_agnostic_structured_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Business Analyst",
            target_keywords=[
                "requirements",
                "documentation",
                "process mapping",
                "stakeholder communication",
                "reporting",
                "SQL",
                "Excel",
            ],
        ),
        "jake_latex",
    )

    assert result.structured_resume.projects[0].name == "Requirements Reporting Suite"
    assert result.structured_resume.skills[0].label == "Business Analysis"
    assert "Excel" in result.structured_resume.skills[0].skills


def test_technical_writer_target_prioritizes_documentation(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    result = enforce_rendered_page_limit(
        _role_agnostic_structured_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Technical Writer",
            target_keywords=[
                "documentation",
                "API docs",
                "user guides",
                "release notes",
                "examples",
                "developer education",
            ],
        ),
        "jake_latex",
    )

    assert result.structured_resume.projects[0].name == "Developer Documentation Portal"
    assert result.structured_resume.skills[0].label == "Technical Writing"


def test_operations_analyst_target_prioritizes_process_and_metrics(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    result = enforce_rendered_page_limit(
        _role_agnostic_structured_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Operations Analyst",
            target_keywords=[
                "process improvement",
                "reporting",
                "dashboards",
                "automation",
                "metrics",
                "coordination",
            ],
        ),
        "jake_latex",
    )

    assert result.structured_resume.projects[0].name == "Operations Metrics Dashboard"
    assert result.structured_resume.skills[0].label == "Operations"


def test_unknown_custom_target_uses_user_keywords_deterministically(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    result = enforce_rendered_page_limit(
        _role_agnostic_structured_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Community Ecosystem Strategist",
            target_keywords=["community", "partnerships", "programs", "enablement"],
            resume_target_name="Community Programs Resume",
            resume_target_keywords=["community", "partnerships", "enablement"],
            priority_sections=["projects.community_program_dummy"],
        ),
        "jake_latex",
    )

    assert result.structured_resume.projects[0].name == "Community Enablement Program"
    assert any(
        "priority section projects.community_program_dummy" in item
        for item in result.fit_decisions
    )


def test_jd_keywords_override_nontechnical_preset(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    result = enforce_rendered_page_limit(
        _role_agnostic_structured_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Product Manager",
            job_description=(
                "Create API docs, release notes, user guides, examples, and "
                "developer education for a technical documentation team."
            ),
            target_keywords=["roadmap", "launch"],
        ),
        "jake_latex",
    )

    assert result.structured_resume.projects[0].name == "Developer Documentation Portal"
    assert result.structured_resume.skills[0].label == "Technical Writing"


def test_underfilled_product_resume_backfills_relevant_content(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )

    result = enforce_rendered_page_limit(
        _role_agnostic_structured_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Product Manager",
            target_keywords=[
                "roadmap",
                "stakeholder",
                "prioritization",
                "analytics",
                "launch",
                "user research",
            ],
        ),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert result.layout_diagnostics["bottom_whitespace_status"] == (
        "severely_underfilled"
    )
    assert result.layout_diagnostics["bottom_whitespace_inches"] == 1.39
    assert result.layout_diagnostics["underfill_attempts"]
    assert len(result.structured_resume.projects) >= 3
    assert len(result.structured_resume.certifications) >= 2
    assert any(
        "Detected underfilled strict one-page output" in item
        for item in result.fit_decisions
    )
    assert result.layout_diagnostics["final_underfill_decision"] in {
        "still_underfilled_no_safe_candidates",
        "still_underfilled_all_safe_candidates_rejected",
    }


def test_underfilled_full_stack_ai_adds_source_backed_metrics(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    def bottom_whitespace(pdf: bytes | None) -> float:
        text = pdf.decode("utf-8") if pdf else ""
        if "38\\%" in text and "44\\%" in text and "81\\%" in text:
            return 58.0
        return 104.0

    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        bottom_whitespace,
    )

    result = enforce_rendered_page_limit(
        _generated_subset_ai_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Full-Stack AI Engineer",
            target_keywords=["full-stack", "AI", "RAG", "evaluation", "FastAPI"],
        ),
        "jake_latex",
        candidate_pool=_full_stack_ai_candidate_pool(),
    )

    assert result.actual_rendered_page_count == 1
    assert "38% unsupported answer reduction" in result.markdown
    assert "44% setup-time reduction" in result.markdown
    assert "81% benchmark completion" in result.markdown
    assert result.layout_diagnostics["bottom_whitespace_status"] == "acceptable"
    assert result.layout_diagnostics["added_underfill_items"]
    assert result.layout_diagnostics["fit_strategy"] == "underfill_content_backfill"
    assert result.layout_diagnostics["underfill_solver_called"] is True
    assert result.layout_diagnostics["underfill_solver_stage"] == "generation"
    assert result.layout_diagnostics["candidates_seen_count"] >= 3
    assert result.layout_diagnostics["candidates_added_count"] >= 3
    assert result.layout_diagnostics["bottom_whitespace_before_inches"] > 1.2
    assert result.layout_diagnostics["bottom_whitespace_after_inches"] <= 0.9
    assert (
        result.layout_diagnostics["final_underfill_decision"]
        == "accepted_after_content_additions"
    )


def test_underfilled_backfill_rejects_overflowing_candidate(monkeypatch) -> None:
    _patch_pdf_counting(
        monkeypatch,
        lambda tex: 2 if "Agile Product Management" in tex else 1,
    )
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )

    resume = _role_agnostic_structured_resume()
    result = enforce_rendered_page_limit(
        resume,
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Product Manager",
            target_keywords=["roadmap", "prioritization", "launch"],
        ),
        "jake_latex",
    )

    assert result.actual_rendered_page_count == 1
    assert not any(
        certification.name == "Agile Product Management"
        for certification in result.structured_resume.certifications
    )
    assert any(
        "Rejected backfill certification Agile Product Management" in item
        for item in result.fit_decisions
    )
    assert any(
        item["reason"] == "overflow"
        for item in result.layout_diagnostics["rejected_underfill_items"]
    )


def test_underfill_rejects_malformed_duplicate_phrase(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )
    pool = FitCandidatePool(
        experience_bullets=[
            (
                "experience.ai.malformed",
                ResumeBulletItem(
                    text=(
                        "Built 14 full-stack AI features AI product features "
                        "with FastAPI and React."
                    ),
                    source_ids=["experience.ai.malformed"],
                    confidence=1.0,
                ),
            )
        ]
    )

    result = enforce_rendered_page_limit(
        _generated_subset_ai_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Full-Stack AI Engineer",
            target_keywords=["full-stack", "AI", "FastAPI"],
        ),
        "jake_latex",
        candidate_pool=pool,
    )

    assert "AI features AI product features" not in result.markdown
    assert any(
        "malformed" in item["reason"]
        for item in result.layout_diagnostics["rejected_underfill_items"]
    )


def test_underfill_rejects_wrong_project_candidate_when_project_not_selected(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )
    support_bullet = ResumeBulletItem(
        text=(
            "Implemented backend services for ticket summarization, intent "
            "classification, knowledge retrieval, draft generation, and confidence scoring."
        ),
        source_ids=["project_supportcopilot_ai.candidate.1"],
        source_evidence=["SupportCopilot ticket summarization backend services."],
        confidence=1.0,
    )
    resume = StructuredResume(
        contact=ResumeContact(name="AI Candidate"),
        summary="Full-stack AI engineer building RAG products.",
        projects=[
            ResumeProjectItem(
                name="InsightChat AI",
                technologies=["React", "FastAPI", "RAG"],
                bullets=[
                    ResumeBulletItem(
                        text="Built a RAG assistant with source citations.",
                        source_ids=["project_insightchat_ai.candidate.0"],
                    )
                ],
            )
        ],
    )
    pool = FitCandidatePool(
        project_bullets=[("project_supportcopilot_ai.candidate.1", support_bullet)],
    )

    result = enforce_rendered_page_limit(
        resume,
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Full-Stack AI Engineer",
            target_keywords=["RAG", "support", "AI"],
        ),
        "jake_latex",
        candidate_pool=pool,
    )

    assert "ticket summarization" not in result.markdown
    assert any(
        item["placement_rejection_reason"] == "project_not_selected"
        for item in result.layout_diagnostics["rejected_candidates"]
    )


def test_underfill_adds_project_candidate_only_under_matching_project(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    def bottom_whitespace(pdf: bytes | None) -> float:
        text = pdf.decode("utf-8") if pdf else ""
        if "ticket summarization" in text:
            return 58.0
        return 100.0

    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        bottom_whitespace,
    )
    support_bullet = ResumeBulletItem(
        text=(
            "Implemented backend services for ticket summarization, intent "
            "classification, knowledge retrieval, draft generation, and confidence scoring."
        ),
        source_ids=["project_supportcopilot_ai.candidate.1"],
        source_evidence=["SupportCopilot ticket summarization backend services."],
        confidence=1.0,
    )
    resume = StructuredResume(
        contact=ResumeContact(name="AI Candidate"),
        summary="Full-stack AI engineer building RAG products.",
        projects=[
            ResumeProjectItem(
                name="InsightChat AI",
                technologies=["React", "FastAPI", "RAG"],
                bullets=[
                    ResumeBulletItem(
                        text="Built a RAG assistant with source citations.",
                        source_ids=["project_insightchat_ai.candidate.0"],
                    )
                ],
            ),
            ResumeProjectItem(
                name="SupportCopilot AI",
                technologies=["React", "FastAPI"],
                bullets=[
                    ResumeBulletItem(
                        text="Built an AI customer support dashboard.",
                        source_ids=["project_supportcopilot_ai.candidate.0"],
                    )
                ],
            ),
        ],
    )
    pool = FitCandidatePool(
        projects=[
            (
                "project_supportcopilot_ai",
                ResumeProjectItem(name="SupportCopilot AI", bullets=[support_bullet]),
            )
        ],
        project_bullets=[("project_supportcopilot_ai.candidate.1", support_bullet)],
    )

    result = enforce_rendered_page_limit(
        resume,
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Full-Stack AI Engineer",
            target_keywords=["RAG", "support", "AI"],
        ),
        "jake_latex",
        candidate_pool=pool,
    )

    assert "ticket summarization" not in " ".join(
        bullet.text for bullet in result.structured_resume.projects[0].bullets
    )
    assert "ticket summarization" in " ".join(
        bullet.text for bullet in result.structured_resume.projects[1].bullets
    )
    assert (
        result.layout_diagnostics["added_candidates"][0]["target_entity"][
            "target_entity_name"
        ]
        == "SupportCopilot AI"
    )


def test_full_stack_ai_project_ranking_prefers_workflowpilot_over_resumelens(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    resume = StructuredResume(
        contact=ResumeContact(name="AI Candidate"),
        projects=[
            ResumeProjectItem(
                name="ResumeLens AI",
                technologies=["React", "FastAPI", "Structured Outputs"],
                bullets=[
                    ResumeBulletItem(
                        text="Built resume parsing and ATS analysis workflows."
                    )
                ],
            ),
            ResumeProjectItem(
                name="WorkflowPilot AI",
                technologies=["React", "FastAPI", "LangGraph"],
                bullets=[
                    ResumeBulletItem(
                        text=(
                            "Built agentic workflow automation with tool calling, "
                            "approval checkpoints, and workflow memory."
                        )
                    )
                ],
            ),
        ],
    )

    result = enforce_rendered_page_limit(
        resume,
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Full-Stack AI Engineer",
            job_description=(
                "Build agentic workflows with LangGraph, tool calling, workflow "
                "automation, RAG, React, and FastAPI."
            ),
        ),
        "jake_latex",
    )

    project_names = [project.name for project in result.structured_resume.projects]
    assert project_names.index("WorkflowPilot AI") < project_names.index(
        "ResumeLens AI"
    )
    assert any(
        "Full-Stack AI project priority" in item
        for item in result.layout_diagnostics["project_ranking_explanation"]
    )


def test_underfill_does_not_use_dense_or_compact_layouts(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 58.0,
    )

    result = enforce_rendered_page_limit(
        _generated_subset_ai_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Full-Stack AI Engineer",
        ),
        "jake_latex",
        candidate_pool=_full_stack_ai_candidate_pool(),
    )

    attempted_layouts = [
        item["layout_density"] for item in result.layout_diagnostics["density_attempts"]
    ]
    assert attempted_layouts == ["balanced"]
    assert result.layout_diagnostics["layout_density_used"] == "balanced"


def test_underfill_uses_comfortable_after_content_candidates(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)

    def bottom_whitespace(pdf: bytes | None) -> float:
        text = pdf.decode("utf-8") if pdf else ""
        if "\\documentclass[letterpaper,11pt]" in text:
            return 60.0
        return 100.0

    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        bottom_whitespace,
    )

    result = enforce_rendered_page_limit(
        _generated_subset_ai_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Full-Stack AI Engineer",
            target_keywords=["full-stack", "AI"],
        ),
        "jake_latex",
        candidate_pool=FitCandidatePool(),
    )

    attempted_layouts = [
        item["layout_density"] for item in result.layout_diagnostics["density_attempts"]
    ]
    assert result.actual_rendered_page_count == 1
    assert result.layout_diagnostics["layout_density_used"] == "comfortable"
    assert result.layout_diagnostics["bottom_whitespace_status"] == "acceptable"
    assert "dense" not in attempted_layouts
    assert "compact" not in attempted_layouts


def test_underfilled_backfills_omitted_master_profile_project(monkeypatch) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )
    resume = _generated_subset_product_resume()
    pool = _master_profile_candidate_pool()

    result = enforce_rendered_page_limit(
        resume,
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Product Manager",
            target_keywords=["product analytics", "experimentation", "roadmap"],
        ),
        "jake_latex",
        candidate_pool=pool,
    )

    assert result.actual_rendered_page_count == 1
    assert result.layout_diagnostics["underfill_solver_called"] is True
    assert result.layout_diagnostics["final_underfill_decision"] in {
        "still_underfilled_no_safe_candidates",
        "still_underfilled_all_safe_candidates_rejected",
    }


def test_underfilled_backfills_omitted_master_profile_certification(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )
    resume = _generated_subset_product_resume()
    pool = _master_profile_candidate_pool()

    result = enforce_rendered_page_limit(
        resume,
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Product Manager",
            target_keywords=["product analytics", "experimentation"],
        ),
        "jake_latex",
        candidate_pool=pool,
    )

    assert result.actual_rendered_page_count == 1
    assert result.layout_diagnostics["underfill_solver_called"] is True
    assert result.layout_diagnostics["candidates_seen_count"] >= 1


def test_omitted_master_candidate_rejected_on_overflow(monkeypatch) -> None:
    _patch_pdf_counting(
        monkeypatch,
        lambda tex: 2 if "AI Feedback Hub" in tex else 1,
    )
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )

    result = enforce_rendered_page_limit(
        _generated_subset_product_resume(),
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Product Manager",
            target_keywords=["product analytics", "experimentation", "roadmap"],
        ),
        "jake_latex",
        candidate_pool=_master_profile_candidate_pool(),
    )

    assert result.actual_rendered_page_count == 1
    assert not any(
        project.name == "AI Feedback Hub"
        for project in result.structured_resume.projects
    )
    assert any(
        "Rejected backfill omitted master profile project: AI Feedback Hub" in item
        for item in result.fit_decisions
    )


def test_master_candidate_duplicate_project_and_certification_not_added(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )
    resume = _generated_subset_product_resume()
    resume.projects.append(_master_profile_candidate_pool().projects[0][1])
    resume.certifications.append(_master_profile_candidate_pool().certifications[0][1])

    result = enforce_rendered_page_limit(
        resume,
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            content_density="balanced",
            target_role="Product Manager",
            target_keywords=["product analytics", "experimentation"],
        ),
        "jake_latex",
        candidate_pool=_master_profile_candidate_pool(),
    )

    project_names = [project.name for project in result.structured_resume.projects]
    cert_names = [cert.name for cert in result.structured_resume.certifications]
    assert project_names.count("AI Feedback Hub") == 1
    assert cert_names.count("Product Analytics and Experimentation") == 1


def test_fit_candidate_pool_preserves_master_profile_source_ids() -> None:
    profile = MasterProfile.model_validate(
        {
            "skills": {"product": ["Roadmap", "Experimentation"]},
            "projects": [
                {
                    "id": "project_ai_feedback_hub",
                    "name": "AI Feedback Hub",
                    "tech_stack": ["Product Analytics"],
                    "features": ["Built product analytics feedback loops."],
                }
            ],
            "certifications": [
                {
                    "id": "cert_product_analytics",
                    "name": "Product Analytics and Experimentation",
                    "issuer": "Example",
                    "skills": ["Experimentation"],
                }
            ],
            "experience": [
                {
                    "id": "experience_pm",
                    "role": "Product Manager",
                    "company": "Example",
                    "achievements": ["Launched roadmap analytics workflow."],
                }
            ],
            "education": [
                {
                    "id": "education_pm",
                    "institution": "State University",
                    "degree": "MBA",
                    "notes": "Product strategy coursework.",
                }
            ],
            "achievements": [
                {
                    "title": "Launch Growth",
                    "description": "Improved product launch reporting.",
                }
            ],
        }
    )

    pool = build_fit_candidate_pool(profile)

    assert pool.projects[0][0] == "project_ai_feedback_hub"
    assert pool.projects[0][1].bullets[0].source_ids == [
        "project_ai_feedback_hub.candidate.0"
    ]
    assert pool.certifications[0][0] == "cert_product_analytics"
    assert pool.experience_entries[0][0] == "experience_pm"
    assert pool.education_details[0][0] == "education_pm"
    assert pool.achievements[0][0] == "achievements.0"


def test_underfill_backfill_rejects_cross_experience_candidate_pool_bullets(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_fit._estimated_bottom_whitespace_points",
        lambda _: 100.0,
    )
    resume = StructuredResume(
        contact=ResumeContact(name="Ishaan Kulkarni"),
        experience=[
            ResumeExperienceItem(
                title="Full-Stack AI Engineer",
                company="NovaLens AI",
                bullets=[
                    ResumeBulletItem(
                        text="Built 14 full-stack AI features across chat, source review, and workflow tracking.",
                        source_ids=["exp_novalens_ai_2025_present.achievements.0"],
                    )
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="WorkflowPilot AI",
                technologies=["React", "FastAPI", "LangGraph"],
                bullets=[
                    ResumeBulletItem(
                        text="Built planner-executor workflows with tool calling and human approval.",
                        source_ids=["project_workflowpilot_ai.features.0"],
                    )
                ],
            )
        ],
        certifications=[
            ResumeCertificationItem(
                name="Full Stack Open",
                issuer="University of Helsinki",
                skills=["React"],
            )
        ],
    )
    pool = FitCandidatePool(
        experience_entries=[
            (
                "exp_novalens_ai_2025_present",
                ResumeExperienceItem(
                    title="Full-Stack AI Engineer", company="NovaLens AI"
                ),
            ),
            (
                "exp_taskgrid_saas_2024_2025",
                ResumeExperienceItem(
                    title="Software Engineer", company="TaskGrid Systems"
                ),
            ),
            (
                "exp_claritytools_intern_2023_2024",
                ResumeExperienceItem(
                    title="Full-Stack Developer Intern", company="ClarityTools Labs"
                ),
            ),
        ],
        experience_bullets=[
            (
                "exp_claritytools_intern_2023_2024.candidate.1",
                ResumeBulletItem(
                    text="Created 6 backend endpoints for internal admin tools and workflow tracking screens.",
                    source_ids=["exp_claritytools_intern_2023_2024.candidate.1"],
                    confidence=1.0,
                ),
            ),
            (
                "exp_taskgrid_saas_2024_2025.candidate.1",
                ResumeBulletItem(
                    text="Reduced dashboard load time by 34% by optimizing API pagination, frontend table rendering, and database query filters.",
                    source_ids=["exp_taskgrid_saas_2024_2025.candidate.1"],
                    confidence=1.0,
                ),
            ),
            (
                "exp_claritytools_intern_2023_2024.candidate.0",
                ResumeBulletItem(
                    text="Built 18 reusable React components for forms, tables, filters, cards, modals, and dashboard widgets.",
                    source_ids=["exp_claritytools_intern_2023_2024.candidate.0"],
                    confidence=1.0,
                ),
            ),
        ],
        project_bullets=[
            (
                "project_workflowpilot_ai.candidate.2",
                ResumeBulletItem(
                    text="Validated 9 tool integrations with structured input/output schemas and fallback handling.",
                    source_ids=["project_workflowpilot_ai.candidate.2"],
                    confidence=1.0,
                ),
            )
        ],
        certifications=[
            (
                "cert_langgraph_agents",
                ResumeCertificationItem(
                    name="Building Agentic Applications with LangGraph",
                    issuer="LangChain Academy",
                    skills=["LangGraph", "Tool Calling"],
                ),
            )
        ],
    )

    result = enforce_rendered_page_limit(
        resume,
        ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            target_role="Full-Stack AI Engineer",
            job_description=(
                "SignalForge needs LangGraph, WorkflowPilot, tool calling, "
                "agentic workflows, React, and FastAPI."
            ),
        ),
        "jake_latex",
        candidate_pool=pool,
    )
    novalens_text = " ".join(
        bullet.text for bullet in result.structured_resume.experience[0].bullets
    )

    assert "Created 6 backend endpoints" not in novalens_text
    assert "Reduced dashboard load time by 34%" not in novalens_text
    assert "Built 18 reusable React components" not in novalens_text
    assert any(
        item.get("reason") == "experience_not_selected"
        for item in result.layout_diagnostics["rejected_underfill_items"]
    )
    assert any(
        "Validated 9 tool integrations" in bullet.text
        for project in result.structured_resume.projects
        for bullet in project.bullets
    )
    assert (
        "Building Agentic Applications with LangGraph"
        in (result.layout_diagnostics["added_underfill_items"][0])
    )
    assert (
        result.structured_resume.certifications[0].name
        == "Building Agentic Applications with LangGraph"
    )


def test_export_tex_sanitizes_saved_cross_experience_source_ids() -> None:
    version = GeneratedResumeVersion(
        title="DeepSeek Flash regression",
        provider="deepseek",
        model="deepseek-v4-flash",
        original_resume_text="Master Profile",
        job_description="SignalForge LangGraph tool calling",
        generated_resume_markdown="",
        analysis_summary="Regression fixture.",
        ats_score=90,
        structured_resume=StructuredResume(
            contact=ResumeContact(name="Ishaan Kulkarni"),
            experience=[
                ResumeExperienceItem(
                    title="Full-Stack AI Engineer",
                    company="NovaLens AI",
                    bullets=[
                        ResumeBulletItem(
                            text="Built 14 full-stack AI features across chat, source review, and workflow tracking.",
                            source_ids=["exp_novalens_ai_2025_present.achievements.0"],
                        ),
                        ResumeBulletItem(
                            text="Reduced dashboard load time by 34% by optimizing API pagination, frontend table rendering, and database query filters.",
                            source_ids=["exp_taskgrid_saas_2024_2025.candidate.1"],
                        ),
                    ],
                )
            ],
        ),
    )

    tex, _warnings = export_resume_tex(version)
    visible = tex.decode("utf-8")

    assert "Reduced dashboard load time by 34%" not in visible
    assert section_boundary_issues(version.structured_resume)


def test_link_renderer_does_not_duplicate_portfolio_labels() -> None:
    resume = StructuredResume(
        contact=ResumeContact(
            name="Riley Candidate",
            links=[
                ResumeLink(label="Portfolio", url="https://github.com/riley"),
                ResumeLink(label="Portfolio", url="https://linkedin.com/in/riley"),
                ResumeLink(label="Portfolio", url="https://riley.dev"),
                ResumeLink(label="Portfolio", url="https://riley.dev"),
            ],
        )
    )

    markdown = render_resume_markdown(resume)

    assert "[GitHub](https://github.com/riley)" in markdown
    assert "[LinkedIn](https://linkedin.com/in/riley)" in markdown
    assert "[Portfolio](https://riley.dev)" in markdown
    assert markdown.count("Portfolio") == 1


def test_strict_fit_failure_is_hard_error_and_not_success_metadata(
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 2)
    resume = _oversized_structured_resume(certifications=False, project_count=1)

    try:
        enforce_rendered_page_limit(
            resume,
            GenerateResumeRequest(
                resume_text=RICH_RESUME_TEXT,
                job_description=RICH_JOB_DESCRIPTION,
                target_page_count=1,
                page_limit_mode="strict",
            ).generation_options(),
            "jake_latex",
            max_attempts=3,
        )
    except StrictResumeFitError as exc:
        assert "not saved" in str(exc)
    else:
        raise AssertionError("Expected strict one-page overflow to fail.")


def test_strict_fit_fails_clearly_when_latex_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.resume_fit.latex_tools_detected",
        lambda: {"latexmk": None, "pdflatex": None},
    )

    try:
        enforce_rendered_page_limit(
            _oversized_structured_resume(certifications=False, project_count=1),
            GenerateResumeRequest(
                resume_text=RICH_RESUME_TEXT,
                job_description=RICH_JOB_DESCRIPTION,
                target_page_count=1,
                page_limit_mode="strict",
            ).generation_options(),
            "jake_latex",
        )
    except StrictResumeFitError as exc:
        assert str(exc) == STRICT_RENDERING_UNAVAILABLE_MESSAGE
    else:
        raise AssertionError("Expected unavailable LaTeX to fail strict mode.")


def test_preferred_fit_continues_with_warning_when_latex_is_unavailable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "app.services.resume_fit.latex_tools_detected",
        lambda: {"latexmk": None, "pdflatex": None},
    )

    result = enforce_rendered_page_limit(
        _oversized_structured_resume(certifications=False, project_count=1),
        GenerateResumeRequest(
            resume_text=RICH_RESUME_TEXT,
            job_description=RICH_JOB_DESCRIPTION,
            target_page_count=1,
            page_limit_mode="preferred",
        ).generation_options(),
        "jake_latex",
    )

    assert result.actual_rendered_page_count is None
    assert result.pdf_content is None
    assert any(
        "PDF page count could not be verified" in item for item in result.warnings
    )


def test_generate_resume_endpoint_returns_validation_warnings(tmp_path: Path) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "resume_text": RICH_RESUME_TEXT,
                "job_description": RICH_JOB_DESCRIPTION,
                "provider": "mock",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["warnings"]
    assert body["structured_resume"]["warnings"]


def test_generate_resume_endpoint_saves_and_lists_version(tmp_path: Path) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "resume_text": RESUME_TEXT,
                "job_description": JOB_DESCRIPTION,
                "source_filename": "resume.txt",
                "provider": "mock",
            },
        )
        assert response.status_code == 200
        generated = response.json()
        assert generated["id"]
        assert generated["source_filename"] == "resume.txt"
        assert generated["provider"] == "mock"
        assert generated["target_page_count"] == 1
        assert generated["page_limit_mode"] == "strict"
        assert generated["actual_rendered_page_count"] == 1
        assert generated["density_status"] in {
            "comfortable",
            "tight",
            "overcrowded",
            "underfilled",
        }
        assert generated["content_density"] == "balanced"
        assert generated["structured_resume"]["experience"]
        assert generated["latex_template_id"] == "jake_latex"
        assert "## Work Experience" in generated["generated_resume_markdown"]

        saved_path = tmp_path / "resume_versions" / f"{generated['id']}.json"
        assert saved_path.exists()

        list_response = client.get("/api/resume-versions")
        assert list_response.status_code == 200
        summaries = list_response.json()
        assert len(summaries) == 1
        assert summaries[0]["id"] == generated["id"]
        assert summaries[0]["target_page_count"] == 1
        assert summaries[0]["actual_rendered_page_count"] == 1
        assert summaries[0]["density_status"] == generated["density_status"]

        get_response = client.get(f"/api/resume-versions/{generated['id']}")
        assert get_response.status_code == 200
        assert (
            get_response.json()["generated_resume_markdown"]
            == generated["generated_resume_markdown"]
        )
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("provider_mode", "provider_name", "model_name"),
    [
        ("mock", "mock", ""),
        ("gemini", "gemini", "gemini-test"),
        ("deepseek_v4_flash", "deepseek", "deepseek-v4-flash"),
        ("deepseek_v4_pro", "deepseek", "deepseek-v4-pro"),
    ],
)
def test_generate_resume_provider_modes_run_final_text_quality(
    tmp_path: Path,
    monkeypatch,
    provider_mode: str,
    provider_name: str,
    model_name: str,
) -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.name = provider_name
            self.model_name = model_name

        async def analyze_resume(self, resume_text: str, job_description: str):
            return ResumeAnalysisResult(
                overall_score=82,
                summary="Good match.",
                matched_keywords=["FastAPI"],
                missing_keywords=[],
                weak_bullets=[],
                rewritten_bullets=[],
                profile_gaps=[],
                ats_notes=[],
                next_actions=[],
            )

        async def generate_resume(
            self,
            resume_text: str,
            job_description: str,
            analysis: ResumeAnalysisResult,
            options: ResumeGenerationOptions,
        ):
            structured = StructuredResume(
                contact=ResumeContact(name="Ananya Rao"),
                experience=[
                    ResumeExperienceItem(
                        title="Agentic AI Developer",
                        company="OrbitWorks",
                        bullets=[
                            ResumeBulletItem(
                                text="review screens. achievements built 8 backend AI endpoints for a B2B knowledge assistant.",
                                source_evidence=[
                                    "Built 8 backend AI endpoints for ingestion, embeddings, semantic search, retrieval-grounded chat, feedback, citations, admin review, and evaluation logs."
                                ],
                            )
                        ],
                    )
                ],
            )
            return GeneratedResumeResult(
                generated_resume_markdown=render_resume_markdown(structured),
                structured_resume=structured,
            )

    class FakeAIService:
        def get_provider(self, provider_name: str | None = None):
            assert provider_name == provider_mode
            return FakeProvider()

    store = ResumeVersionStore(tmp_path / "resume_versions")
    app.dependency_overrides[get_resume_version_store] = lambda: store
    monkeypatch.setattr(
        "app.api.endpoints.generated_resume.AIService", lambda: FakeAIService()
    )
    _patch_pdf_counting(monkeypatch, lambda _: 1)
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "resume_text": RESUME_TEXT,
                "job_description": JOB_DESCRIPTION,
                "provider": provider_mode,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    markdown = body["generated_resume_markdown"]
    exported = export_resume_markdown(store.get_resume_version(body["id"])).decode()
    assert body["provider"] == provider_name
    assert body["model"] == (model_name or None)
    assert "review screens. achievements" not in markdown.casefold()
    assert "raw_details" not in markdown
    assert "resume_bullets" not in markdown
    assert "review screens. achievements" not in exported.casefold()


def test_generate_resume_endpoint_does_not_save_strict_two_page_result(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _patch_pdf_counting(monkeypatch, lambda _: 2)
    store = ResumeVersionStore(tmp_path / "resume_versions")
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "resume_text": RESUME_TEXT,
                "job_description": JOB_DESCRIPTION,
                "provider": "mock",
                "target_page_count": 1,
                "page_limit_mode": "strict",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
    assert "not saved" in response.json()["detail"]
    assert store.list_resume_versions() == []


def test_generate_resume_endpoint_strict_fails_when_latex_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "app.services.resume_fit.latex_tools_detected",
        lambda: {"latexmk": None, "pdflatex": None},
    )
    store = ResumeVersionStore(tmp_path / "resume_versions")
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "resume_text": RESUME_TEXT,
                "job_description": JOB_DESCRIPTION,
                "provider": "mock",
                "target_page_count": 1,
                "page_limit_mode": "strict",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
    assert response.json()["detail"] == STRICT_RENDERING_UNAVAILABLE_MESSAGE
    assert store.list_resume_versions() == []


def test_generate_resume_endpoint_preferred_saves_warning_without_page_count(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "app.services.resume_fit.latex_tools_detected",
        lambda: {"latexmk": None, "pdflatex": None},
    )
    store = ResumeVersionStore(tmp_path / "resume_versions")
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "resume_text": RESUME_TEXT,
                "job_description": JOB_DESCRIPTION,
                "provider": "mock",
                "target_page_count": 1,
                "page_limit_mode": "preferred",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["actual_rendered_page_count"] is None
    assert body["density_status"] is None
    assert any(
        "PDF page count could not be verified" in item for item in body["warnings"]
    )
    saved = store.list_resume_versions()
    assert len(saved) == 1
    assert saved[0].actual_rendered_page_count is None


def test_generate_resume_endpoint_stores_requested_length_settings(
    tmp_path: Path,
) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "resume_text": RESUME_TEXT,
                "job_description": JOB_DESCRIPTION,
                "provider": "mock",
                "target_page_count": 2,
                "page_limit_mode": "preferred",
                "content_density": "detailed",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["target_page_count"] == 2
    assert body["page_limit_mode"] == "preferred"
    assert body["content_density"] == "detailed"


def test_generate_resume_endpoint_can_use_master_profile(tmp_path: Path) -> None:
    version_store = ResumeVersionStore(tmp_path / "resume_versions")
    profile_store = MasterProfileStore(tmp_path / "master_profile")
    profile_store.save_profile(
        {
            "personal": {"name": "Jane Candidate"},
            "skills": {"languages": ["Python"], "backend": ["FastAPI"]},
            "experience": [
                {
                    "company": "Acme Health",
                    "role": "Backend Engineer",
                    "achievements": [
                        "Reduced API latency by 38% by optimizing SQL queries."
                    ],
                }
            ],
            "projects": [],
            "education": [],
            "target_roles": ["Backend Engineer"],
        }
    )
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "use_master_profile": True,
                "target_role": "Backend Engineer",
                "job_description": "Python FastAPI SQL reliability role.",
                "provider": "mock",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "master_profile"
    assert body["source_filename"] == "master_profile.json"
    assert body["target_role"] == "Backend Engineer"
    assert "MASTER PROFILE SOURCE FACTS" in body["original_resume_text"]
    bullet = body["structured_resume"]["experience"][0]["bullets"][0]
    assert "Reduced API latency by 38%" in bullet["text"]
    assert "experience.0.achievements.0" in bullet["source_ids"]


def test_generate_resume_endpoint_can_use_master_profile_without_target(
    tmp_path: Path,
) -> None:
    version_store = ResumeVersionStore(tmp_path / "resume_versions")
    profile_store = MasterProfileStore(tmp_path / "master_profile")
    profile_store.save_profile(
        {
            "personal": {"name": "Jane Candidate"},
            "skills": {
                "languages": ["Python"],
                "ai": ["RAG"],
                "backend": ["FastAPI"],
            },
            "experience": [
                {
                    "company": "Acme Health",
                    "role": "Software Engineer",
                    "achievements": ["Built Python APIs with FastAPI."],
                }
            ],
            "projects": [
                {
                    "name": "Second Brain AI",
                    "description": "AI notes assistant.",
                    "tech_stack": ["Python", "RAG", "Vector Search"],
                    "role": "Full-stack AI developer",
                    "features": ["Built retrieval-grounded note chat with RAG."],
                    "impact": ["Supported semantic search across saved notes."],
                    "github_url": None,
                    "live_url": None,
                    "demo_url": None,
                    "notes": "Private project.",
                }
            ],
            "education": [],
            "certifications": [
                {
                    "name": "RAG Foundations",
                    "issuer": "Example Learning",
                    "issue_date": "2025",
                    "expiry_date": "",
                    "credential_url": None,
                    "skills": ["RAG", "Embeddings"],
                    "notes": "Credential URL not available.",
                }
            ],
        }
    )
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "use_master_profile": True,
                "provider": "mock",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "master_profile"
    assert body["target_role"] == "Generic resume target"
    assert "Generic resume target" in body["job_description"]
    assert (
        "Prioritize facts that are supported by both skills" in body["job_description"]
    )
    project = body["structured_resume"]["projects"][0]
    assert project["name"] == "Second Brain AI"
    assert project["technologies"] == ["Python", "RAG", "Vector Search"]
    assert project["links"] == []
    assert any(
        "Built retrieval-grounded note chat with RAG" in bullet["text"]
        for bullet in project["bullets"]
    )
    certification = body["structured_resume"]["certifications"][0]
    assert certification["name"] == "RAG Foundations"
    assert certification["issuer"] == "Example Learning"
    assert certification["credential_url"] is None
    assert "RAG Foundations" in body["generated_resume_markdown"]
    assert '{"name"' not in body["generated_resume_markdown"]


def test_generate_resume_master_profile_export_uses_sanitized_saved_version(
    tmp_path: Path,
) -> None:
    version_store = ResumeVersionStore(tmp_path / "resume_versions")
    profile_store = MasterProfileStore(tmp_path / "master_profile")
    profile_store.save_profile(
        {
            "personal": {"name": "Jane Candidate"},
            "skills": {"languages": ["Python"], "backend": ["FastAPI"]},
            "experience": [
                {
                    "company": "Acme Health",
                    "role": "Backend Engineer",
                    "achievements": [
                        "Built 5,000 dummy chunks for a document processing pipeline."
                    ],
                }
            ],
            "projects": [],
            "education": [],
        }
    )
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "use_master_profile": True,
                "target_role": "Backend Engineer",
                "job_description": "Python FastAPI document processing role.",
                "provider": "mock",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    saved = version_store.get_resume_version(body["id"])
    saved_payload = json.loads(
        (tmp_path / "resume_versions" / f"{body['id']}.json").read_text()
    )
    layout = body["layout_diagnostics"]
    assert layout["resume_critic_report"]["scores"]["overall_score"] >= 0
    assert isinstance(layout["resume_critic_report"]["issues"], list)
    assert layout["resume_critic_report"]["critic_fallback_used"] is True
    assert layout["resume_critic_before_after"] == {
        "auto_edit_pass_ran": False,
        "auto_edits_applied": [],
        "behavior": "suggestions_only",
    }
    assert "resume_edit_suggestions" in layout
    assert (
        saved.layout_diagnostics["resume_critic_report"]
        == layout["resume_critic_report"]
    )
    assert saved_payload["layout_diagnostics"]["resume_critic_report"]["scores"]
    assert saved_payload["layout_diagnostics"]["resume_critic_summary"]
    assert "resume_edit_suggestions" in saved_payload["layout_diagnostics"]
    exported = export_resume_markdown(saved).decode("utf-8")
    assert "dummy" not in body["generated_resume_markdown"].casefold()
    assert "dummy" not in exported.casefold()


def test_generate_resume_master_profile_critic_failure_does_not_block(
    tmp_path: Path, monkeypatch
) -> None:
    version_store = ResumeVersionStore(tmp_path / "resume_versions")
    profile_store = MasterProfileStore(tmp_path / "master_profile")
    profile_store.save_profile(
        {
            "personal": {"name": "Jane Candidate"},
            "skills": {"languages": ["Python"], "backend": ["FastAPI"]},
            "experience": [
                {
                    "company": "Acme Health",
                    "role": "Backend Engineer",
                    "achievements": ["Built Python APIs for document processing."],
                }
            ],
            "projects": [],
            "education": [],
        }
    )

    async def fail_critic(**kwargs):
        raise RuntimeError("critic boom")

    monkeypatch.setattr(generated_resume_endpoint, "critique_resume", fail_critic)
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/generate-resume",
            json={
                "use_master_profile": True,
                "target_role": "Backend Engineer",
                "job_description": "Python FastAPI document processing role.",
                "provider": "mock",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    saved = version_store.get_resume_version(body["id"])
    report = saved.layout_diagnostics["resume_critic_report"]
    assert report["critic_fallback_used"] is True
    assert report["critic_failed_reason"] == "critic boom"
    assert saved.layout_diagnostics["resume_critic_before_after"]["behavior"] == (
        "suggestions_only"
    )


def test_resume_version_store_handles_missing_directory(tmp_path: Path) -> None:
    store = ResumeVersionStore(tmp_path / "does-not-exist")

    assert store.list_resume_versions() == []


def test_old_saved_version_without_new_fields_still_loads(tmp_path: Path) -> None:
    storage_dir = tmp_path / "resume_versions"
    storage_dir.mkdir()
    payload = {
        "id": "old-version",
        "title": "Old Version",
        "source_filename": None,
        "target_role": None,
        "provider": "mock",
        "model": None,
        "created_at": datetime.now(UTC).isoformat(),
        "original_resume_text": RESUME_TEXT,
        "job_description": JOB_DESCRIPTION,
        "generated_resume_markdown": "# Old\n\n## Summary\n\nExisting version.",
        "analysis_summary": "Existing summary.",
        "ats_score": 70,
        "matched_keywords": [],
        "missing_keywords": [],
        "warnings": [],
        "rewrite_strategy": "improve_weak_only",
    }
    (storage_dir / "old-version.json").write_text(json.dumps(payload), encoding="utf-8")
    store = ResumeVersionStore(storage_dir)

    version = store.get_resume_version("old-version")

    assert version.target_page_count == 1
    assert version.formatting_source == "default"
    assert version.rewrite_strategy == "improve_weak_only"
    assert version.actual_rendered_page_count is None
    assert version.density_status is None
    assert version.fit_decisions == []


def test_resume_version_store_skips_obsolete_invalid_versions(tmp_path: Path) -> None:
    storage_dir = tmp_path / "resume_versions"
    storage_dir.mkdir()
    valid_payload = {
        "id": "valid-version",
        "title": "Valid Version",
        "source_filename": None,
        "target_role": None,
        "provider": "mock",
        "model": None,
        "created_at": datetime.now(UTC).isoformat(),
        "original_resume_text": RESUME_TEXT,
        "job_description": JOB_DESCRIPTION,
        "generated_resume_markdown": "# Valid\n\n## Summary\n\nExisting version.",
        "analysis_summary": "Existing summary.",
        "ats_score": 70,
        "matched_keywords": [],
        "missing_keywords": [],
        "warnings": [],
        "rewrite_strategy": "improve_weak_only",
    }
    invalid_payload = {
        **valid_payload,
        "id": "invalid-version",
        "structured_resume": {
            "certifications": [
                "[Include only certifications present in the original resume]"
            ]
        },
    }
    (storage_dir / "valid-version.json").write_text(
        json.dumps(valid_payload), encoding="utf-8"
    )
    (storage_dir / "invalid-version.json").write_text(
        json.dumps(invalid_payload), encoding="utf-8"
    )
    store = ResumeVersionStore(storage_dir)

    summaries = store.list_resume_versions()

    assert [summary.id for summary in summaries] == ["valid-version"]
    try:
        store.get_resume_version("invalid-version")
    except FileNotFoundError as exc:
        assert "obsolete schema" in str(exc)
    else:
        raise AssertionError("Expected invalid obsolete version to fail.")


def test_docx_template_upload_rejects_non_docx(tmp_path: Path) -> None:
    version_store = ResumeVersionStore(tmp_path / "resume_versions")
    template_store = ResumeTemplateStore(tmp_path / "resume_templates")
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    app.dependency_overrides[get_resume_template_store] = lambda: template_store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/resume-templates",
            files={"file": ("template.txt", b"not docx", "text/plain")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 400


def test_docx_template_upload_stores_metadata(tmp_path: Path) -> None:
    version_store = ResumeVersionStore(tmp_path / "resume_versions")
    template_store = ResumeTemplateStore(tmp_path / "resume_templates")
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    app.dependency_overrides[get_resume_template_store] = lambda: template_store
    client = TestClient(app)

    try:
        response = client.post(
            "/api/resume-templates",
            files={
                "file": (
                    "template.docx",
                    _template_docx_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["template_id"]
    assert body["template_name"] == "template.docx"
    assert body["extracted_style_profile"]["page_margins_inches"]["left"] is not None
    assert (tmp_path / "resume_templates" / f"{body['template_id']}.json").exists()


def _template_docx_bytes() -> bytes:
    document = Document()
    section = document.sections[0]
    section.left_margin = section.right_margin
    document.styles["Normal"].font.name = "Arial"
    document.styles["Normal"].font.size = document.styles["Heading 3"].font.size
    document.add_heading("Experience", level=2)
    document.add_paragraph("Template bullet", style="List Bullet")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _patch_pdf_counting(monkeypatch, page_counter) -> None:
    monkeypatch.setattr(
        "app.services.resume_fit.compile_latex_to_pdf",
        lambda tex: tex.encode("utf-8"),
    )
    monkeypatch.setattr(
        "app.services.resume_fit.count_pdf_pages",
        lambda pdf: page_counter(pdf.decode("utf-8")),
    )


def _oversized_structured_resume(
    certifications: bool,
    project_count: int,
) -> StructuredResume:
    projects = [
        ResumeProjectItem(
            name=name,
            technologies=["Python", "FastAPI", "SQL", "AWS", "Docker", "React"],
            bullets=[
                ResumeBulletItem(text=f"Built {name} with reliable backend APIs."),
            ],
        )
        for name in ["Project One", "Project Two", "Project Three"][:project_count]
    ]
    return StructuredResume(
        contact=ResumeContact(
            name="Jane Candidate",
            email="jane@example.com",
            phone="555-0100",
            location="Austin, TX",
        ),
        summary=(
            "Backend engineer with Python, FastAPI, SQL, reliability, monitoring, "
            "and cloud delivery experience across production services."
        ),
        skills=[
            ResumeSkillGroup(label="Backend", skills=["Python", "FastAPI", "SQL"]),
            ResumeSkillGroup(label="Cloud", skills=["AWS", "Docker"]),
        ],
        experience=[
            ResumeExperienceItem(
                title="Senior Backend Engineer",
                company="Acme Health",
                bullets=[
                    ResumeBulletItem(text="Reduced API latency by optimizing SQL."),
                    ResumeBulletItem(text="Built claims ingestion services."),
                    ResumeBulletItem(text="Mentored engineers on debugging."),
                ],
            )
        ],
        projects=projects,
        education=[
            ResumeEducationItem(
                institution="State University",
                degree="BS Computer Science",
                details=["Coursework: databases, systems, distributed computing."],
            )
        ],
        certifications=(
            [
                ResumeCertificationItem(name="Cloud Practitioner", issuer="AWS"),
                ResumeCertificationItem(name="RAG Foundations", issuer="Example"),
            ]
            if certifications
            else []
        ),
    )


def _targeting_structured_resume() -> StructuredResume:
    return StructuredResume(
        contact=ResumeContact(name="Alex Target"),
        summary="Software engineer with AI, backend, and mobile delivery experience.",
        skills=[
            ResumeSkillGroup(
                label="Mobile",
                skills=["Flutter", "Dart", "Android", "iOS", "offline-first"],
            ),
            ResumeSkillGroup(
                label="Frontend",
                skills=["React", "Tailwind", "UI workflows"],
            ),
            ResumeSkillGroup(
                label="Backend",
                skills=["FastAPI", "REST APIs", "PostgreSQL", "Redis"],
            ),
            ResumeSkillGroup(
                label="AI Engineering",
                skills=[
                    "Agentic Workflows",
                    "Tool Calling",
                    "RAG",
                    "Structured Outputs",
                    "LLM Evaluation",
                ],
            ),
            ResumeSkillGroup(
                label="Databases",
                skills=["PostgreSQL", "pgvector", "SQL validation"],
            ),
        ],
        experience=[
            ResumeExperienceItem(
                title="Software Engineer",
                company="Example",
                bullets=[
                    ResumeBulletItem(
                        text="Built FastAPI and PostgreSQL APIs for workflow automation."
                    ),
                    ResumeBulletItem(
                        text="Built Flutter screens for mobile app workflows."
                    ),
                    ResumeBulletItem(
                        text="Built agentic tool-calling workflows with RAG and structured outputs."
                    ),
                    ResumeBulletItem(text="Responsible for various team tasks."),
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="Flutter Mobile UI",
                technologies=["Flutter", "Dart", "offline-first", "local storage"],
                bullets=[
                    ResumeBulletItem(
                        text="Built Flutter mobile app UX with offline-first local storage."
                    )
                ],
            ),
            ResumeProjectItem(
                name="Agent Workbench",
                technologies=["Python", "FastAPI", "RAG", "Tool Calling"],
                bullets=[
                    ResumeBulletItem(
                        text="Built agentic workflows with tool calling, RAG, and structured outputs.",
                        source_ids=[
                            "projects.project_agent_workbench_dummy.features.0"
                        ],
                    ),
                    ResumeBulletItem(text="Wrote setup notes for local development."),
                ],
            ),
            ResumeProjectItem(
                name="FastAPI Platform APIs",
                technologies=["FastAPI", "PostgreSQL", "Redis"],
                bullets=[
                    ResumeBulletItem(
                        text="Built FastAPI PostgreSQL APIs for backend workflow services."
                    )
                ],
            ),
            ResumeProjectItem(
                name="Vector Search Platform",
                technologies=["Python", "pgvector", "Embeddings", "Retrieval"],
                bullets=[
                    ResumeBulletItem(
                        text="Built pgvector retrieval and embedding search pipelines."
                    )
                ],
            ),
            ResumeProjectItem(
                name="LLM Evaluation Harness",
                technologies=["Python", "LLM Evaluation", "pytest"],
                bullets=[
                    ResumeBulletItem(
                        text="Built LLM evaluation harnesses for agent workflow regression tests."
                    )
                ],
            ),
        ],
        education=[
            ResumeEducationItem(
                institution="State University",
                degree="BS Computer Science",
            )
        ],
        certifications=[
            ResumeCertificationItem(
                name="Vector Search and Retrieval Systems",
                issuer="Example",
                credential_url=None,
                skills=["Vector Search", "pgvector", "Retrieval Evaluation"],
            ),
            ResumeCertificationItem(
                name="Flutter Mobile Apps",
                issuer="Example",
                credential_url=None,
                skills=["Flutter", "Dart", "Mobile"],
            ),
            ResumeCertificationItem(
                name="LLM Evaluation for Agentic Workflows",
                issuer="Example",
                credential_url=None,
                skills=["LLM Evaluation", "Agentic Workflows"],
            ),
            ResumeCertificationItem(
                name="Generic Cloud Basics",
                issuer="Example",
                credential_url=None,
                skills=["Cloud"],
            ),
        ],
    )


def _role_agnostic_structured_resume() -> StructuredResume:
    return StructuredResume(
        contact=ResumeContact(name="Riley Candidate"),
        summary=(
            "Cross-functional operator with product, analysis, documentation, "
            "operations, community, and implementation experience."
        ),
        skills=[
            ResumeSkillGroup(
                label="Engineering",
                skills=["Python", "Refactoring", "Code Review", "FastAPI"],
            ),
            ResumeSkillGroup(
                label="Product",
                skills=[
                    "Roadmap",
                    "Stakeholder Management",
                    "Prioritization",
                    "Launch Planning",
                    "User Research",
                ],
            ),
            ResumeSkillGroup(
                label="Business Analysis",
                skills=[
                    "Requirements",
                    "Documentation",
                    "Process Mapping",
                    "Reporting",
                    "SQL",
                    "Excel",
                ],
            ),
            ResumeSkillGroup(
                label="Technical Writing",
                skills=[
                    "API Docs",
                    "User Guides",
                    "Release Notes",
                    "Examples",
                    "Developer Education",
                ],
            ),
            ResumeSkillGroup(
                label="Operations",
                skills=[
                    "Process Improvement",
                    "Dashboards",
                    "Automation",
                    "Metrics",
                    "Coordination",
                ],
            ),
            ResumeSkillGroup(
                label="Community",
                skills=["Community", "Partnerships", "Programs", "Enablement"],
            ),
        ],
        experience=[
            ResumeExperienceItem(
                title="Program Analyst",
                company="Example Co",
                bullets=[
                    ResumeBulletItem(
                        text="Coordinated stakeholder communication for launch planning and roadmap prioritization."
                    ),
                    ResumeBulletItem(
                        text="Mapped requirements and process flows for reporting and SQL analysis."
                    ),
                    ResumeBulletItem(
                        text="Created API documentation, release notes, examples, and user guides."
                    ),
                    ResumeBulletItem(
                        text="Built dashboards and automation to track process improvement metrics."
                    ),
                    ResumeBulletItem(
                        text="Refactored Python utilities and reviewed code implementation details."
                    ),
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="Code Refactor Utilities",
                technologies=["Python", "FastAPI"],
                bullets=[
                    ResumeBulletItem(
                        text="Refactored code-heavy implementation utilities for internal services."
                    )
                ],
            ),
            ResumeProjectItem(
                name="Roadmap Launch Planning",
                technologies=["Analytics", "Research"],
                bullets=[
                    ResumeBulletItem(
                        text="Led roadmap prioritization, stakeholder alignment, user research synthesis, analytics review, and launch planning."
                    )
                ],
            ),
            ResumeProjectItem(
                name="Requirements Reporting Suite",
                technologies=["SQL", "Excel", "Reporting"],
                bullets=[
                    ResumeBulletItem(
                        text="Documented requirements, process mapping, stakeholder communication, SQL reporting, and Excel analysis."
                    )
                ],
            ),
            ResumeProjectItem(
                name="Developer Documentation Portal",
                technologies=["API Docs", "Release Notes"],
                bullets=[
                    ResumeBulletItem(
                        text="Created API docs, user guides, release notes, examples, and developer education material."
                    )
                ],
            ),
            ResumeProjectItem(
                name="Operations Metrics Dashboard",
                technologies=["Dashboards", "Automation", "Metrics"],
                bullets=[
                    ResumeBulletItem(
                        text="Built process improvement dashboards, automation reports, operational metrics, and coordination workflows."
                    )
                ],
            ),
            ResumeProjectItem(
                name="Community Enablement Program",
                technologies=["Community", "Partnerships", "Programs"],
                bullets=[
                    ResumeBulletItem(
                        text="Built community partnerships, program enablement, and partner education workflows.",
                        source_ids=["projects.community_program_dummy.features.0"],
                    )
                ],
            ),
            ResumeProjectItem(
                name="User Research Analytics",
                technologies=["Research", "Analytics"],
                bullets=[
                    ResumeBulletItem(
                        text="Synthesized user research and analytics into prioritization recommendations for launch planning."
                    )
                ],
            ),
        ],
        education=[
            ResumeEducationItem(
                institution="State University",
                degree="BA Communication",
            )
        ],
        certifications=[
            ResumeCertificationItem(
                name="Agile Product Management",
                issuer="Example",
                skills=["Roadmap", "Prioritization", "Launch"],
                credential_url=None,
            ),
            ResumeCertificationItem(
                name="Business Analysis Foundations",
                issuer="Example",
                skills=["Requirements", "Process Mapping", "Reporting"],
                credential_url=None,
            ),
            ResumeCertificationItem(
                name="Technical Documentation",
                issuer="Example",
                skills=["API Docs", "User Guides", "Release Notes"],
                credential_url=None,
            ),
            ResumeCertificationItem(
                name="Operations Analytics",
                issuer="Example",
                skills=["Dashboards", "Metrics", "Automation"],
                credential_url=None,
            ),
        ],
    )


def _generated_subset_product_resume() -> StructuredResume:
    return StructuredResume(
        contact=ResumeContact(name="Product Candidate"),
        summary="Product manager focused on user research and roadmap planning.",
        skills=[
            ResumeSkillGroup(
                label="Product",
                skills=["Roadmap", "User Research", "Stakeholder Management"],
            )
        ],
        experience=[
            ResumeExperienceItem(
                title="Associate Product Manager",
                company="Example",
                bullets=[
                    ResumeBulletItem(
                        text="Led roadmap planning and stakeholder alignment."
                    )
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="Roadmap Launch Planning",
                technologies=["Analytics"],
                bullets=[
                    ResumeBulletItem(
                        text="Prioritized roadmap work using user research."
                    )
                ],
            ),
            ResumeProjectItem(
                name="User Research Analytics",
                technologies=["Research"],
                bullets=[
                    ResumeBulletItem(
                        text="Analyzed user research to support launch decisions."
                    )
                ],
            ),
        ],
        certifications=[
            ResumeCertificationItem(
                name="Agile Product Management",
                issuer="Example",
                skills=["Roadmap", "Prioritization"],
            )
        ],
    )


def _generated_subset_ai_resume() -> StructuredResume:
    return StructuredResume(
        contact=ResumeContact(name="AI Candidate"),
        summary="Full-stack AI engineer building recruiter-facing resume tooling.",
        skills=[
            ResumeSkillGroup(
                label="AI Engineering",
                skills=["FastAPI", "React", "RAG", "LLM Evaluation"],
            )
        ],
        experience=[
            ResumeExperienceItem(
                title="Full-Stack AI Engineer",
                company="Resume AI",
                bullets=[
                    ResumeBulletItem(
                        text="Built full-stack AI resume workflows with FastAPI and React."
                    )
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="Resume AI Agent",
                technologies=["FastAPI", "React", "RAG"],
                bullets=[
                    ResumeBulletItem(
                        text="Implemented source-backed resume generation for AI roles."
                    )
                ],
            )
        ],
    )


def _full_stack_ai_candidate_pool() -> FitCandidatePool:
    return FitCandidatePool(
        experience_bullets=[
            (
                "experience.ai.metrics.unsupported_answers",
                ResumeBulletItem(
                    text=(
                        "Delivered 38% unsupported answer reduction by adding "
                        "retrieval checks and citation validation."
                    ),
                    source_ids=["experience.ai.metrics.unsupported_answers"],
                    source_evidence=["38% unsupported answer reduction"],
                    confidence=1.0,
                ),
            ),
            (
                "experience.ai.metrics.setup_time",
                ResumeBulletItem(
                    text=(
                        "Delivered 44% setup-time reduction with guided onboarding "
                        "and structured profile defaults."
                    ),
                    source_ids=["experience.ai.metrics.setup_time"],
                    source_evidence=["44% setup-time reduction"],
                    confidence=1.0,
                ),
            ),
            (
                "experience.ai.metrics.benchmark",
                ResumeBulletItem(
                    text=(
                        "Reached 81% benchmark completion by instrumenting "
                        "evaluation runs and failure diagnostics."
                    ),
                    source_ids=["experience.ai.metrics.benchmark"],
                    source_evidence=["81% benchmark completion"],
                    confidence=1.0,
                ),
            ),
            (
                "experience.ai.metrics.feedback",
                ResumeBulletItem(
                    text=(
                        "Increased feedback volume by 22% through recruiter-facing "
                        "review prompts and editable suggestions."
                    ),
                    source_ids=["experience.ai.metrics.feedback"],
                    source_evidence=["22% feedback increase"],
                    confidence=1.0,
                ),
            ),
        ]
    )


def _master_profile_candidate_pool() -> FitCandidatePool:
    return FitCandidatePool(
        projects=[
            (
                "projects.ai_feedback_hub",
                ResumeProjectItem(
                    name="AI Feedback Hub",
                    technologies=["Product Analytics", "Experimentation"],
                    links=[],
                    bullets=[
                        ResumeBulletItem(
                            text=(
                                "Built product analytics and experimentation feedback loops for roadmap prioritization."
                            ),
                            source_ids=["projects.ai_feedback_hub.features.0"],
                            source_evidence=[
                                "Built product analytics and experimentation feedback loops for roadmap prioritization."
                            ],
                            confidence=1.0,
                        )
                    ],
                ),
            ),
            (
                "projects.billing_refactor",
                ResumeProjectItem(
                    name="Billing Refactor",
                    technologies=["Python"],
                    links=[],
                    bullets=[
                        ResumeBulletItem(
                            text="Refactored billing implementation utilities.",
                            source_ids=["projects.billing_refactor.features.0"],
                            confidence=1.0,
                        )
                    ],
                ),
            ),
        ],
        certifications=[
            (
                "certifications.product_analytics",
                ResumeCertificationItem(
                    name="Product Analytics and Experimentation",
                    issuer="Example",
                    credential_url=None,
                    skills=["Product Analytics", "Experimentation", "A/B Testing"],
                ),
            ),
            (
                "certifications.python",
                ResumeCertificationItem(
                    name="Python Foundations",
                    issuer="Example",
                    credential_url=None,
                    skills=["Python"],
                ),
            ),
        ],
        skill_groups=[
            (
                "skills.product_analytics",
                ResumeSkillGroup(
                    label="Product Analytics",
                    skills=["Experimentation", "Funnels", "A/B Testing"],
                ),
            )
        ],
    )
