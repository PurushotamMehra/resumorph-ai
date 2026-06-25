from io import BytesIO

from docx import Document
import pytest

from app.schemas.generated_resume import (
    GeneratedResumeVersion,
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeContact,
    ResumeEducationItem,
    ResumeExperienceItem,
    ResumeExtraSection,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.services.resume_export import (
    ResumeExportError,
    export_resume_docx,
    export_resume_markdown,
    export_resume_pdf_latex,
)
from app.services.resume_export_text_validator import (
    export_score_cap,
    validate_export_text,
)
from app.services.resume_final_text_quality import enforce_final_text_quality
from app.services.resume_markdown_renderer import render_resume_markdown


def _version(
    resume: StructuredResume | None = None, markdown: str = ""
) -> GeneratedResumeVersion:
    return GeneratedResumeVersion(
        title="Export Safety Test",
        provider="local",
        original_resume_text="Master Profile",
        job_description="Backend Engineer role using FastAPI.",
        generated_resume_markdown=markdown
        or "# Jane\n\nSafe resume text with enough content.",
        structured_resume=resume,
        analysis_summary="Test",
        ats_score=90,
    )


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("Improved throughput by Ö", "corrupted_symbols"),
        ("PDF glyph (cid:123) leaked", "corrupted_symbols"),
        ("Reduced latency by", "broken_metrics"),
        ("Improved precision from 64% to", "broken_metrics"),
        ("Increased throughput by %", "broken_metrics"),
    ],
)
def test_export_validator_blocks_corrupted_and_broken_metrics(
    text: str, field: str
) -> None:
    report = validate_export_text(f"- {text}")

    assert report.severity == "block"
    assert not report.export_text_safe
    assert getattr(report, field)


def test_export_validator_accepts_pdf_wrapped_metric_continuation() -> None:
    report = validate_export_text(
        "- Implemented streaming AI responses, source citation display, and "
        "user feedback loops, improving answer grounding by\n"
        "31% and reducing response latency by 27%."
    )

    assert report.export_text_safe
    assert not report.broken_metrics


def test_export_validator_accepts_pdf_wrapped_summary_after_from() -> None:
    report = validate_export_text(
        "Full-Stack AI Engineer building RAG systems and agentic\n"
        "workflows. Hands-on experience delivering scalable AI solutions from\n"
        "concept to deployment.\n"
        "- Reduced unsupported answers by 38%."
    )

    assert report.export_text_safe
    assert not report.broken_metrics


def test_final_quality_repairs_corrupted_metric_from_source_evidence() -> None:
    resume = StructuredResume(
        projects=[
            ResumeProjectItem(
                name="MetricFix",
                bullets=[
                    ResumeBulletItem(
                        text="Improved document processing throughput by Ö",
                        source_evidence=[
                            "Improved document processing throughput by 2.4x through queue batching."
                        ],
                    )
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)

    assert result.resume.projects[0].bullets[0].text == (
        "Improved document processing throughput by 2.4x through queue batching."
    )
    assert result.repaired_bullets


def test_final_quality_repairs_standalone_times_metric_from_source_evidence() -> None:
    resume = StructuredResume(
        experience=[
            ResumeExperienceItem(
                title="Software Engineer",
                company="TaskGrid Systems",
                bullets=[
                    ResumeBulletItem(
                        text=(
                            "Reduced dashboard load time by 34% and increased "
                            "background report throughput × by optimizing API "
                            "pagination, moving long-running exports to Celery "
                            "workers, and refining database query filters."
                        ),
                        source_evidence=[
                            "Reduced dashboard load time by 34% by optimizing API pagination, frontend table rendering, and database query filters.",
                            "Improved background report generation throughput by 2.1x by moving long-running exports to Celery workers.",
                        ],
                    )
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)

    assert result.resume.experience[0].bullets[0].text == (
        "Reduced dashboard load time by 34% and increased background report "
        "throughput by 2.1x by optimizing API pagination, moving long-running "
        "exports to Celery workers, and refining database query filters."
    )
    assert "×" not in result.resume.experience[0].bullets[0].text
    assert result.repaired_bullets


def test_export_text_validator_catches_malformed_fragments_and_caps_score() -> None:
    report = validate_export_text(
        "- connectivity scenarios. achievements delivered 11 Flutter UI flows\n"
        "- Used raw_details and resume_bullets metadata"
    )
    cap, reason = export_score_cap(report)

    assert report.malformed_fragments
    assert cap == 72.0
    assert "Malformed final text" in reason


def test_markdown_export_blocks_unsafe_unstructured_text() -> None:
    with pytest.raises(ResumeExportError) as exc:
        export_resume_markdown(
            _version(markdown="# Jane\n\n- Improved throughput by Ö")
        )

    assert exc.value.status_code == 422
    assert "Export text issue" in str(exc.value)


def test_docx_export_validates_extracted_docx_text() -> None:
    resume = StructuredResume(
        contact=ResumeContact(name="Jane Candidate"),
        summary="Backend engineer with hands-on experience.",
        experience=[
            ResumeExperienceItem(
                title="Backend Engineer",
                start_date="2025-04",
                end_date="Present",
                bullets=[
                    ResumeBulletItem(text="Built FastAPI services with PostgreSQL.")
                ],
            )
        ],
    )

    document = Document(BytesIO(export_resume_docx(_version(resume))))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)

    assert "Apr 2025 - Present" in text
    assert "2025-04" not in text


def test_pdf_export_blocks_when_extracted_pdf_text_is_unsafe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resume = StructuredResume(
        contact=ResumeContact(name="Jane Candidate"),
        projects=[
            ResumeProjectItem(
                name="Safe",
                bullets=[ResumeBulletItem(text="Built source-backed APIs.")],
            )
        ],
    )
    monkeypatch.setattr(
        "app.services.resume_export.compile_latex_to_pdf", lambda _: b"%PDF"
    )
    monkeypatch.setattr(
        "app.services.resume_export.extract_pdf_text",
        lambda _: "Improved throughput by Ö",
    )

    with pytest.raises(ResumeExportError) as exc:
        export_resume_pdf_latex(_version(resume))

    assert exc.value.status_code == 422


def test_dates_and_empty_sections_are_cleaned_before_rendering() -> None:
    resume = StructuredResume(
        skills=[ResumeSkillGroup(label="Product & Collaboration", skills=[])],
        experience=[
            ResumeExperienceItem(
                title="AI Developer",
                start_date="2025-04",
                end_date="Present",
                bullets=[ResumeBulletItem(text="Built review workflows with FastAPI.")],
            )
        ],
        education=[
            ResumeEducationItem(
                institution="PES University",
                degree="Bachelor of Technology in Computer Science and Engineering",
                location="Bengaluru, India",
                graduation_date="2024-05",
            )
        ],
        certifications=[
            ResumeCertificationItem(
                name="Building Agentic Applications with LangGraph",
                issuer="LangChain Academy",
                date="2025-01",
            )
        ],
        extra_sections=[ResumeExtraSection(title="Certifications", items=[])],
    )

    result = enforce_final_text_quality(resume)
    markdown = render_resume_markdown(result.resume)

    assert "Apr 2025 - Present" in markdown
    assert "PES University | Bachelor of Technology" in markdown
    assert "May 2024" in markdown
    assert "Jan 2025" in markdown
    assert "Product & Collaboration:" not in markdown
    assert result.removed_empty_sections


@pytest.mark.parametrize(
    "text",
    [
        "Summary with 1-3 years of experience in backend systems.",
        "The ideal candidate builds APIs.",
        "About the role: build AI products.",
    ],
)
def test_jd_copy_leakage_is_blocked_or_rewritten(text: str) -> None:
    report = validate_export_text(text)
    assert report.jd_copy_leakage
    assert not report.export_text_safe

    resume = StructuredResume(summary=text)
    result = enforce_final_text_quality(resume)
    assert not validate_export_text(result.resume.summary or "").jd_copy_leakage


def test_malformed_fragment_examples_are_detected() -> None:
    examples = [
        "connectivity scenarios. achievements delivered 11 Flutter UI flows.",
        "achievements delivered backend endpoints.",
        "responsibilities built review workflows.",
        "review screens. achievements built feedback loops.",
        "raw_details source_path resume_bullets possible_resume_angles.",
        "project_ops_agent_platform snake_case IDs.",
    ]

    for example in examples:
        assert validate_export_text(example).malformed_fragments


def test_repeated_phrases_and_duplicate_generic_bullets_are_cleaned() -> None:
    strong = (
        "Reduced unsupported answers by 34% via evidence checks, source citations, "
        "and fallback handling across 12,000 indexed document chunks."
    )
    weak = "Created evaluation datasets and regression checks."
    resume = StructuredResume(
        projects=[
            ResumeProjectItem(
                name="Knowledge Agent",
                bullets=[
                    ResumeBulletItem(
                        text=strong
                        + " to improve answer traceability and reduce unsupported responses."
                    ),
                    ResumeBulletItem(
                        text="Indexed document chunks to improve answer traceability and reduce unsupported responses."
                    ),
                    ResumeBulletItem(
                        text="Created evaluation datasets and regression checks for prompt quality, retrieval precision, and tool-call correctness, improving completion from 71% to 87%."
                    ),
                    ResumeBulletItem(text=weak),
                ],
            )
        ]
    )

    result = enforce_final_text_quality(resume)
    bullets = [bullet.text for bullet in result.resume.projects[0].bullets]
    text = " ".join(bullets)

    assert (
        text.casefold().count(
            "to improve answer traceability and reduce unsupported responses"
        )
        <= 1
    )
    assert weak not in bullets
    assert any("71% to 87%" in bullet for bullet in bullets)
    assert result.removed_duplicates
