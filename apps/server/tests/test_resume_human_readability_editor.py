from app.schemas.generated_resume import (
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeExperienceItem,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.job_target import JDResumeGenerationSettings
from app.services.resume_human_readability_editor import (
    edit_resume_for_human_readability,
)
from app.services.resume_markdown_renderer import render_resume_markdown
from tests.test_resume_excellence_editor import (
    full_stack_analysis,
    full_stack_profile,
    full_stack_resume,
)


def test_section_contracts_repair_summary_project_context_and_experience_scope() -> (
    None
):
    resume = StructuredResume(
        summary="Proven ability with experience with building production AI features.",
        skills=[ResumeSkillGroup(label="AI", skills=["React", "FastAPI", "RAG"])],
        experience=[
            ResumeExperienceItem(
                title="Full-Stack AI Engineer",
                company="NovaLens AI",
                bullets=[
                    ResumeBulletItem(
                        text="Reduced average AI response latency by 27%.",
                        source_evidence=["Reduced average AI response latency by 27%."],
                    )
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="InsightChat AI",
                technologies=["React", "FastAPI", "GitHub", "Website"],
                bullets=[
                    ResumeBulletItem(
                        text="Improved retrieval precision@5 from 63% to 85%.",
                        source_evidence=[
                            "Improved retrieval precision@5 from 63% to 85%."
                        ],
                    )
                ],
            )
        ],
    )

    result = edit_resume_for_human_readability(
        resume,
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="React FastAPI RAG source citations.",
    )

    assert "Proven ability" not in result.resume.summary
    assert "experience with building" not in result.resume.summary
    assert result.resume.experience[0].bullets[0].text.startswith("Built")
    assert result.resume.projects[0].bullets[0].text.startswith("Built")
    assert result.report["section_contracts"]["summary"] == "pass"
    assert result.report["section_contracts"]["experience"] == "pass"
    assert result.report["section_contracts"]["projects"] == "pass"


def test_project_story_structure_keeps_context_then_metric_and_removes_duplicate_context() -> (
    None
):
    resume = full_stack_resume()
    resume.projects[0].bullets = [
        ResumeBulletItem(
            text="Improved retrieval precision@5 from 63% to 85%.",
            source_evidence=["Improved retrieval precision@5 from 63% to 85%."],
        ),
        ResumeBulletItem(
            text="Built a full-stack RAG knowledge assistant with document upload, semantic search, streaming AI chat, source citation panels, feedback controls, and admin review workflows.",
            source_evidence=[
                "Built document upload, chunking, pgvector search, streaming AI chat, source citation panels, feedback controls, and admin review workflows."
            ],
        ),
    ]

    result = edit_resume_for_human_readability(
        resume,
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
    )
    insight = result.resume.projects[0]

    assert insight.bullets[0].text.startswith("Built a full-stack RAG")
    assert any(
        "retrieval precision@5 from 63% to 85%" in bullet.text
        for bullet in insight.bullets[1:]
    )
    assert (
        len(
            [
                bullet
                for bullet in insight.bullets
                if bullet.text.startswith("Built a full-stack RAG")
            ]
        )
        == 1
    )


def test_top_half_clarity_repairs_missing_proof_signal() -> None:
    resume = full_stack_resume()
    resume.summary = "Full-Stack AI Engineer with experience building React frontends, TypeScript interfaces, FastAPI backends, and RAG chat."
    resume.experience[0].bullets = [
        ResumeBulletItem(
            text="Built React and FastAPI services for AI workflows.",
            source_evidence=["Built React and FastAPI services for AI workflows."],
        )
    ]

    result = edit_resume_for_human_readability(
        resume,
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="Full-stack AI RAG React FastAPI.",
    )

    top_text = " ".join(
        [
            result.resume.summary or "",
            " ".join(b.text for b in result.resume.experience[0].bullets[:2]),
        ]
    )
    assert result.report["top_half_clarity"] == "pass"
    assert any(signal in top_text for signal in ["38%", "63% to 85%", "precision@5"])


def test_phrase_variety_rewrites_repeated_source_grounded_phrases_but_preserves_terms() -> (
    None
):
    resume = full_stack_resume()
    resume.projects[0].bullets = [
        ResumeBulletItem(text="Built source-grounded answers with source citations."),
        ResumeBulletItem(
            text="Improved source-grounded answers with retrieval precision@5 from 63% to 85%."
        ),
    ]
    resume.projects[1].bullets = [
        ResumeBulletItem(
            text="Added source-backed answer traceability for source citations."
        ),
    ]

    result = edit_resume_for_human_readability(
        resume,
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
    )
    text = render_resume_markdown(result.resume)

    assert text.casefold().count("source-grounded answers") <= 1
    assert "source-backed answer traceability" not in text
    assert "retrieval precision@5" in text
    assert "source citations" in text


def test_sparse_resume_restores_useful_source_backed_content_without_filler() -> None:
    resume = full_stack_resume()
    resume.projects = resume.projects[:1]
    resume.projects[0].bullets = [
        ResumeBulletItem(
            text="Built AI chat with source citations.",
            source_evidence=["Built AI chat with source citations."],
        )
    ]
    resume.certifications = [
        ResumeCertificationItem(
            name="DeepLearning.AI LangChain for LLM Application Development",
            issuer="DeepLearning.AI",
            skills=["LangChain", "LLM APIs"],
        )
    ]

    result = edit_resume_for_human_readability(
        resume,
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(
            target_page_count=1, page_limit_mode="strict"
        ),
        target_role="Full-Stack AI Engineer",
    )
    text = render_resume_markdown(result.resume)

    assert "to improve user experience" not in text
    assert "Jira Fundamentals" not in text
    assert (
        "retrieval precision@5 from 63% to 85%" in text
        or len(result.resume.certifications) == 2
    )
    assert result.report["content_fullness"] in {"too_sparse", "balanced"}


def test_experience_ordering_places_scope_metrics_then_collaboration() -> None:
    resume = full_stack_resume()
    resume.experience[0].bullets = [
        ResumeBulletItem(
            text="Collaborated with product partners on review workflows."
        ),
        ResumeBulletItem(text="Improved answer grounding score by 31%."),
        ResumeBulletItem(text="Reduced average AI response latency by 27%."),
    ]

    result = edit_resume_for_human_readability(
        resume,
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
    )
    bullets = [bullet.text for bullet in result.resume.experience[0].bullets]

    assert bullets[0].startswith("Built")
    assert "27%" in bullets[1] or "31%" in bullets[1]
    assert bullets[-1].startswith("Collaborated")


def test_project_header_includes_type_caps_tech_and_omits_links() -> None:
    result = edit_resume_for_human_readability(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
    )
    insight = next(
        project
        for project in result.resume.projects
        if project.name == "InsightChat AI"
    )
    text = render_resume_markdown(result.resume)

    assert insight.project_type == "Full-Stack RAG Knowledge Assistant"
    assert len(insight.technologies) <= 7
    assert "GitHub" not in " ".join(insight.technologies)
    assert "Website" not in text
    assert "InsightChat AI | Full-Stack RAG Knowledge Assistant |" in text


def test_full_stack_ai_human_readability_regression() -> None:
    result = edit_resume_for_human_readability(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(
            target_page_count=1, page_limit_mode="strict"
        ),
        target_role="Full-Stack AI Engineer",
        job_description="SignalForge AI Full-Stack AI Engineer React FastAPI RAG source citations retrieval evaluation.",
    )
    text = render_resume_markdown(result.resume)
    insight = next(
        project
        for project in result.resume.projects
        if project.name == "InsightChat AI"
    )
    workflow = next(
        project
        for project in result.resume.projects
        if project.name == "WorkflowPilot AI"
    )

    assert result.report["top_half_clarity"] == "pass"
    assert result.resume.summary
    assert "Proven" not in result.resume.summary
    assert insight.bullets[0].text.startswith("Built")
    assert "retrieval precision@5 from 63% to 85%" in text
    assert "unsupported answers by 38%" in text
    assert (
        "human approval"
        in " ".join(bullet.text for bullet in workflow.bullets).casefold()
    )
    assert "44%" in text or "9 tool integrations" in text
    assert text.casefold().count("source-grounded answers") <= 1
    assert result.report["section_contracts"]["projects"] == "pass"
