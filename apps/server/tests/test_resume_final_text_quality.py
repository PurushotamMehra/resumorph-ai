from app.schemas.generated_resume import (
    GeneratedResumeVersion,
    ResumeBulletItem,
    ResumeContact,
    ResumeExperienceItem,
    ResumeProjectItem,
    StructuredResume,
)
from app.schemas.job_target import (
    JDAnalysis,
    JDResumeGenerationSettings,
    SelectedProfileContent,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_export import export_resume_markdown
from app.services.resume_final_text_quality import (
    enforce_final_text_quality,
    is_malformed_visible_text,
)
from app.services.resume_guardrail_service import apply_resume_output_guardrails


def test_malformed_phrase_detection() -> None:
    bad_texts = [
        "tools developer exp clearstack 24 prompt templates.",
        "review screens. achievements built 8 backend AI endpoints.",
        "Architected a planner-executor persisted user preferences. validated 11 tools.",
        "Built project_ops_agent_platform workflows.",
        "Used raw_details and source_path metadata.",
        "Built 14 full-stack AI features AI product features with FastAPI and React.",
        "Delivered reliable APIs and",
    ]

    for text in bad_texts:
        assert is_malformed_visible_text(text)


def test_final_quality_repairs_known_malformed_bullets_and_removes_unknown() -> None:
    resume = StructuredResume(
        contact=ResumeContact(name="Ananya Rao"),
        experience=[
            ResumeExperienceItem(
                title="AI Developer",
                bullets=[
                    ResumeBulletItem(
                        text="tools developer exp clearstack 24 prompt templates across summarization.",
                        source_evidence=[
                            "24 prompt templates for summarization, extraction, classification, and action-item generation across internal AI automation workflows."
                        ],
                    ),
                    ResumeBulletItem(
                        text="review screens. achievements built 8 backend AI endpoints for a B2B knowledge assistant.",
                        source_evidence=[
                            "Built 8 backend AI endpoints for ingestion, embeddings, semantic search, retrieval-grounded chat, feedback, citations, admin review, and evaluation logs."
                        ],
                    ),
                    ResumeBulletItem(
                        text="notes source_path project_ops_agent_platform",
                        source_evidence=[],
                    ),
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="OpsAgent",
                bullets=[
                    ResumeBulletItem(
                        text="Architected a planner-executor persisted user preferences. validated 11 tools.",
                        source_evidence=[
                            "Built a planner-executor workflow that decomposes user requests into steps, selects tools, executes actions, and returns structured results with human approval checkpoints."
                        ],
                    )
                ],
            )
        ],
    )

    result = enforce_final_text_quality(resume)
    text = " ".join(
        bullet.text
        for item in [*result.resume.experience, *result.resume.projects]
        for bullet in item.bullets
    ).casefold()

    assert "tools developer exp" not in text
    assert "review screens. achievements" not in text
    assert "persisted user preferences. validated" not in text
    assert "source_path" not in text
    assert "created 24 prompt templates" in text
    assert "built 8 backend ai endpoints" in text
    assert "built a planner-executor workflow" in text
    assert result.removed_bullets


def test_final_quality_repairs_incomplete_summary_ending() -> None:
    resume = StructuredResume(
        summary=(
            "Full-Stack AI Engineer with a focus on delivering end-to-end AI "
            "features with measurable improvements in answer grounding, latency, "
            "and user."
        )
    )

    result = enforce_final_text_quality(resume)

    assert result.resume.summary
    assert "latency, and user" not in result.resume.summary
    assert result.resume.summary.endswith(".")
    assert result.repaired_bullets


def test_final_quality_rejects_duplicate_ai_feature_phrase() -> None:
    resume = StructuredResume(
        experience=[
            ResumeExperienceItem(
                title="Full-Stack AI Engineer",
                bullets=[
                    ResumeBulletItem(
                        text=(
                            "Built 14 full-stack AI features AI product features "
                            "with FastAPI and React."
                        )
                    )
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)

    assert not result.resume.experience[0].bullets
    assert result.removed_bullets


def test_final_quality_removes_supportcopilot_bullets_from_insightchat() -> None:
    resume = StructuredResume(
        projects=[
            ResumeProjectItem(
                name="InsightChat AI",
                bullets=[
                    ResumeBulletItem(
                        text="Built a RAG assistant with source citations."
                    ),
                    ResumeBulletItem(
                        text=(
                            "Implemented backend services for ticket summarization, "
                            "intent classification, knowledge retrieval, draft "
                            "generation, and confidence scoring."
                        )
                    ),
                    ResumeBulletItem(
                        text=(
                            "Added source-linked suggested replies with approval "
                            "actions before sending customer-facing responses."
                        )
                    ),
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)
    text = " ".join(bullet.text for bullet in result.resume.projects[0].bullets)

    assert "ticket summarization" not in text
    assert "suggested replies" not in text
    assert result.removed_duplicates


def test_final_quality_blocks_drafts_updating_records_fragment() -> None:
    resume = StructuredResume(
        projects=[
            ResumeProjectItem(
                name="WorkflowPilot AI",
                bullets=[
                    ResumeBulletItem(
                        text="drafts updating records. completed 81% workflow task completion after adding workflow memory.",
                        source_evidence=[],
                    )
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)
    text = " ".join(
        bullet.text for item in result.resume.projects for bullet in item.bullets
    )

    assert "drafts updating records" not in text.casefold()
    assert "completed 81% workflow task completion" not in text.casefold()
    assert result.removed_bullets
    assert result.final_output_status in {"needs_review", "blocked"}


def test_final_quality_blocks_source_grounded_phrase_chains() -> None:
    resume = StructuredResume(
        projects=[
            ResumeProjectItem(
                name="InsightChat AI",
                bullets=[
                    ResumeBulletItem(
                        text="Built retrieval-grounded answers for citation-backed responses for source-grounded answers."
                    ),
                    ResumeBulletItem(
                        text="Improved retrieval quality for source-grounded answers."
                    ),
                    ResumeBulletItem(
                        text="Reduced unsupported AI answers by 38% for source-grounded answers."
                    ),
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)
    text = " ".join(
        bullet.text for item in result.resume.projects for bullet in item.bullets
    )

    assert (
        "retrieval-grounded answers for citation-backed responses"
        not in text.casefold()
    )
    assert text.casefold().count("source-grounded answers") <= 1
    assert (
        "for source-grounded answers for source-grounded answers" not in text.casefold()
    )


def test_final_quality_removes_duplicate_project_context_and_keeps_metric() -> None:
    metric = (
        "Improved retrieval precision@5 from 63% to 85% through chunking, "
        "metadata filtering, and source-ranking improvements."
    )
    resume = StructuredResume(
        projects=[
            ResumeProjectItem(
                name="InsightChat AI",
                bullets=[
                    ResumeBulletItem(
                        text="Built a full-stack RAG knowledge assistant with document upload, semantic search, streaming AI chat, source citation panels, feedback controls, and admin review workflows."
                    ),
                    ResumeBulletItem(
                        text="Built document upload, parsing, chunking, embedding, semantic search, AI chat, source citation, feedback, and admin review workflows."
                    ),
                    ResumeBulletItem(text=metric),
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)
    bullets = [bullet.text for bullet in result.resume.projects[0].bullets]

    assert len(bullets) == 2
    assert metric in bullets
    assert any("full-stack RAG knowledge assistant" in bullet for bullet in bullets)
    assert any(
        "Built document upload, parsing" in item for item in result.removed_duplicates
    )


def test_final_quality_blocks_lowercase_malformed_fragment() -> None:
    resume = StructuredResume(
        projects=[
            ResumeProjectItem(
                name="WorkflowPilot AI",
                bullets=[
                    ResumeBulletItem(
                        text="completed 81% workflow task completion after adding workflow memory."
                    )
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)

    assert not result.resume.projects[0].bullets
    assert result.removed_bullets


def test_duplicate_cleanup_keeps_stronger_evaluation_dataset_bullet() -> None:
    strong = (
        "Created evaluation datasets and regression checks for prompt quality, "
        "retrieval precision, and tool-call correctness, improving workflow completion "
        "rate from 71% to 87%."
    )
    weak = (
        "Created evaluation datasets and regression checks for prompt quality, "
        "retrieval precision, and tool-call correctness."
    )
    resume = StructuredResume(
        projects=[
            ResumeProjectItem(
                name="VectorLane",
                bullets=[ResumeBulletItem(text=strong), ResumeBulletItem(text=weak)],
            )
        ]
    )

    result = enforce_final_text_quality(resume)
    bullets = result.resume.projects[0].bullets

    assert [bullet.text for bullet in bullets] == [strong]
    assert result.removed_duplicates == [weak]


def test_guardrail_and_markdown_export_do_not_keep_malformed_bullets() -> None:
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Ananya Rao"},
            "experience": [
                {
                    "id": "clearstack",
                    "company": "ClearStack AI",
                    "role": "AI Developer",
                    "achievements": [
                        "Built 8 backend AI endpoints for ingestion, embeddings, semantic search, retrieval-grounded chat, feedback, citations, admin review, and evaluation logs."
                    ],
                }
            ],
        }
    )
    resume = StructuredResume(
        contact=ResumeContact(name="Ananya Rao"),
        experience=[
            ResumeExperienceItem(
                title="AI Developer",
                company="ClearStack AI",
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

    result = apply_resume_output_guardrails(
        final_resume=resume,
        initial_resume=None,
        master_profile=profile,
        selected_profile_content=SelectedProfileContent(),
        jd_analysis=JDAnalysis(),
        settings=JDResumeGenerationSettings(),
        review_loop=None,
    )
    markdown = export_resume_markdown(
        GeneratedResumeVersion(
            title="Test",
            provider="local",
            original_resume_text="Master Profile",
            job_description="Agentic AI Developer role with backend AI endpoints.",
            generated_resume_markdown="placeholder markdown with enough text",
            structured_resume=result.final_resume,
            analysis_summary="Test",
            ats_score=80,
        )
    ).decode()

    assert "review screens. achievements" not in markdown.casefold()
    assert "Built 8 backend AI endpoints" in markdown
    assert result.guardrail_report.application_ready
    assert result.guardrail_report.removed_or_rewritten_claims
