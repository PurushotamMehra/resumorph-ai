from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
import shutil
from types import SimpleNamespace

from docx import Document
from docx.shared import Pt
from fastapi.testclient import TestClient
import pytest

from app.api.endpoints.generated_resume import get_resume_version_store
from app.main import app
from app.schemas.generated_resume import (
    GeneratedResumeVersion,
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeContact,
    ResumeExperienceItem,
    ResumeGenerationOptions,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.generated_resume import DocxTemplateStyleProfile
from app.services.latex_compiler import LatexCompilerError, count_pdf_pages
from app.services.latex_compiler import compile_latex_to_pdf, latex_tools_detected
from app.services.latex_resume_renderer import escape_latex, render_resume_latex
from app.services.resume_export import (
    build_export_filename,
    export_resume_docx,
    export_resume_markdown,
    export_resume_pdf_latex,
    export_resume_tex,
)
from app.services.resume_version_store import ResumeVersionStore
from pypdf import PdfReader


def _version() -> GeneratedResumeVersion:
    return GeneratedResumeVersion(
        id="export-test-version",
        title="Backend Engineer Draft",
        source_filename="resume.txt",
        target_role="Backend Engineer",
        provider="mock",
        model=None,
        created_at=datetime(2026, 5, 22, tzinfo=UTC),
        original_resume_text="Backend Engineer\n- Built APIs.",
        job_description="Backend Engineer role using Python and FastAPI.",
        generated_resume_markdown=(
            "# Jane Candidate\n\n"
            "## Summary\n\n"
            "Backend engineer focused on reliable APIs.\n\n"
            "## Experience\n\n"
            "### Backend Engineer | Example Co\n\n"
            "- Built Python APIs with FastAPI.\n"
            "- Improved reliability as measured by [add metric]."
        ),
        analysis_summary="Strong Python API match.",
        ats_score=80,
        matched_keywords=["python", "fastapi"],
        missing_keywords=["monitoring"],
    )


def _structured_version() -> GeneratedResumeVersion:
    version = _version()
    version.structured_resume = StructuredResume(
        contact=ResumeContact(
            name="Jane Candidate",
            email="jane@example.com",
            phone="555-0100",
            location="Austin, TX",
        ),
        summary="Backend engineer focused on reliable APIs.",
        skills=[ResumeSkillGroup(label="Languages", skills=["Python", "SQL"])],
        experience=[
            ResumeExperienceItem(
                title="Backend Engineer",
                company="Example Co",
                start_date="2023",
                end_date="Present",
                bullets=[
                    ResumeBulletItem(text="Built Python APIs with FastAPI."),
                    ResumeBulletItem(
                        text="Improved reliability as measured by [add metric]."
                    ),
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="Internal API Toolkit",
                technologies=["FastAPI"],
                links=[],
                bullets=[ResumeBulletItem(text="Built reusable FastAPI utilities.")],
            )
        ],
        certifications=[
            ResumeCertificationItem(
                name="Example Certification",
                issuer="Example Issuer",
                credential_url=None,
            ),
            ResumeCertificationItem(
                name="Linked Certification",
                credential_url="https://example.com/cert",
            ),
        ],
    )
    return version


def _model_version(provider: str, model: str | None = None) -> GeneratedResumeVersion:
    version = _structured_version()
    version.title = "Agentic AI Developer resume for OrbitWorks"
    version.target_role = "Agentic AI Developer"
    version.provider = provider
    version.model = model
    version.structured_resume.contact.name = "Ananya Rao"
    return version


def test_latex_escaping_handles_special_characters() -> None:
    assert escape_latex("A&B_100% #1") == r"A\&B\_100\% \#1"


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("gemini", "gemini-2.5-flash", "gemini"),
        ("deepseek", "deepseek-v4-flash", "deepseek_v4_flash"),
        ("deepseek", "deepseek-v4-pro", "deepseek_v4_pro"),
        ("mock", None, "mock"),
    ],
)
def test_export_filename_includes_safe_provider_model_slug(
    provider: str, model: str | None, expected: str
) -> None:
    filename = build_export_filename(_model_version(provider, model), "pdf")

    assert filename == f"ananya_rao_agentic_ai_developer_{expected}.pdf"
    assert filename == filename.lower()
    assert " " not in filename
    assert "-" not in filename


def test_export_filename_falls_back_gracefully_without_provider_model() -> None:
    version = _model_version("", None)

    filename = build_export_filename(version, "docx")

    assert filename == "ananya_rao_agentic_ai_developer_unknown_provider.docx"


@pytest.mark.parametrize("extension", ["pdf", "docx", "md", "tex"])
def test_export_filename_includes_model_slug_for_all_export_formats(
    extension: str,
) -> None:
    filename = build_export_filename(
        _model_version("deepseek", "deepseek-v4-flash"), extension
    )

    assert filename == f"ananya_rao_agentic_ai_developer_deepseek_v4_flash.{extension}"


def test_jake_template_renderer_creates_expected_sections() -> None:
    rendered = render_resume_latex(_structured_version().structured_resume)

    assert "\\section{Skills}" in rendered.tex
    assert "\\section{Experience}" in rendered.tex
    assert "\\setlist[itemize]{label={-}" in rendered.tex
    assert "Jane Candidate" in rendered.tex
    assert rendered.warnings


@pytest.mark.parametrize(
    "layout_density", ["comfortable", "balanced", "dense", "compact"]
)
def test_jake_template_renderer_supports_all_density_profiles(
    layout_density: str,
) -> None:
    version = _structured_version()
    options = version.model_copy(update={"layout_density": layout_density})
    rendered = render_resume_latex(
        version.structured_resume,
        options=options,
    )

    assert "Jane Candidate" in rendered.tex
    assert "\\section{Experience}" in rendered.tex
    assert "Built Python APIs with FastAPI." in rendered.tex
    assert f"Rendered with {layout_density} layout density." in rendered.warnings


def test_content_density_does_not_change_jake_tex_layout() -> None:
    resume = _structured_version().structured_resume
    concise = render_resume_latex(
        resume,
        options=ResumeGenerationOptions(
            content_density="concise",
        ),
    ).tex
    detailed = render_resume_latex(
        resume,
        options=ResumeGenerationOptions(
            content_density="detailed",
            target_page_count=2,
        ),
    ).tex

    assert concise == detailed


def test_layout_density_changes_spacing_without_changing_visible_content() -> None:
    resume = _structured_version().structured_resume
    balanced = render_resume_latex(resume).tex
    compact = render_resume_latex(
        resume,
        options=ResumeGenerationOptions(
            layout_density="compact",
        ),
    ).tex

    assert "\\addtolength{\\textheight}{1.1in}" in balanced
    assert "\\addtolength{\\textheight}{1.28in}" in compact
    for text in [
        "Jane Candidate",
        "Backend engineer focused on reliable APIs.",
        "Built Python APIs with FastAPI.",
        "Example Certification",
    ]:
        assert text in balanced
        assert text in compact


def test_jake_renderer_slot_snapshots_for_compact_skills_and_certifications() -> None:
    tex = render_resume_latex(
        _structured_version().structured_resume,
        options=ResumeGenerationOptions(
            layout_density="compact",
        ),
    ).tex

    assert "\\section{Skills}\n\\begin{itemize}[itemsep=0pt]" in tex
    assert "\\section{Certifications}\n\\begin{itemize}[itemsep=0pt]" in tex
    assert "\\section{Experience}" in tex
    assert "\\section{Projects}" in tex


@pytest.mark.skipif(
    not any(latex_tools_detected().values()),
    reason="Local LaTeX tools are not installed.",
)
@pytest.mark.parametrize(
    "layout_density", ["comfortable", "balanced", "dense", "compact"]
)
def test_pdf_compile_and_text_extract_succeeds_for_all_density_modes(
    layout_density: str,
) -> None:
    version = _structured_version()
    version.layout_density = layout_density
    tex = render_resume_latex(version.structured_resume, options=version).tex

    pdf = compile_latex_to_pdf(tex)
    text = "\n".join(
        page.extract_text() or "" for page in PdfReader(BytesIO(pdf)).pages
    )

    assert count_pdf_pages(pdf) >= 1
    assert "Jane Candidate" in text
    assert "Built Python APIs with FastAPI" in text


def test_markdown_export_returns_resume_markdown() -> None:
    exported = export_resume_markdown(_version())

    assert exported.startswith(b"# Jane Candidate")
    assert b"## Experience" in exported


def test_exported_visible_resume_content_omits_provider_label_by_default() -> None:
    version = _model_version("deepseek", "deepseek-v4-pro")

    markdown = export_resume_markdown(version).decode("utf-8")
    docx = Document(BytesIO(export_resume_docx(version)))
    docx_text = "\n".join(paragraph.text for paragraph in docx.paragraphs)

    assert "DeepSeek" not in markdown
    assert "deepseek-v4-pro" not in markdown
    assert "DeepSeek" not in docx_text
    assert "deepseek-v4-pro" not in docx_text


def test_markdown_export_prefers_structured_resume_format() -> None:
    version = _structured_version()
    version.generated_resume_markdown = (
        "# Stale\n\n## Certifications\n\n- {'name': 'Raw JSON'}"
    )

    exported = export_resume_markdown(version).decode("utf-8")

    assert exported.startswith("# Jane Candidate")
    assert "## Work Experience" in exported
    assert "Internal API Toolkit | FastAPI" in exported
    assert "Example Certification | Example Issuer" in exported
    assert "[Linked Certification](https://example.com/cert)" in exported
    assert "{'name':" not in exported
    assert '"name"' not in exported


def test_docx_export_handles_headings_and_bullet_lists() -> None:
    exported = export_resume_docx(_version())

    assert len(exported) > 1000
    document = Document(BytesIO(exported))
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    styles = [paragraph.style.name for paragraph in document.paragraphs]

    assert "Jane Candidate" in paragraphs
    assert "Experience" in paragraphs
    assert "Built Python APIs with FastAPI." in paragraphs
    assert "Heading 1" in styles
    assert "Heading 2" in styles
    assert "List Bullet" in styles


def test_docx_export_prefers_structured_resume_format() -> None:
    version = _structured_version()
    version.generated_resume_markdown = (
        "# Stale\n\n## Certifications\n\n- {'name': 'Raw JSON'}"
    )

    exported = export_resume_docx(version)
    document = Document(BytesIO(exported))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)

    assert "Jane Candidate" in text
    assert "Example Certification | Example Issuer" in text
    assert "Raw JSON" not in text


def test_docx_export_applies_template_style_profile() -> None:
    profile = DocxTemplateStyleProfile(
        page_margins_inches={"top": 0.5, "bottom": 0.5, "left": 0.6, "right": 0.6},
        default_font_name="Arial",
        default_font_size_pt=10,
        heading_styles={"Heading 1": {"font_name": "Arial", "font_size_pt": 15}},
        uses_bullets=True,
    )

    exported = export_resume_docx(_version(), profile)
    document = Document(BytesIO(exported))

    assert round(document.sections[0].left_margin.inches, 1) == 0.6
    assert document.styles["Normal"].font.name == "Arial"
    assert document.styles["Normal"].font.size == Pt(10)


def test_docx_export_sets_invisible_generation_metadata() -> None:
    version = _model_version("deepseek", "deepseek-v4-pro")

    document = Document(BytesIO(export_resume_docx(version)))

    assert document.core_properties.title == "Ananya Rao Agentic AI Developer"
    assert document.core_properties.subject == "generated resume"
    assert document.core_properties.author == "Ananya Rao"
    assert "Provider: DeepSeek V4 Pro" in document.core_properties.keywords
    assert "Model: deepseek-v4-pro" in document.core_properties.keywords


def test_latex_export_sets_invisible_pdf_metadata() -> None:
    version = _model_version("deepseek", "deepseek-v4-flash")

    tex, _warnings = export_resume_tex(version)
    rendered = tex.decode("utf-8")

    assert "\\hypersetup{" in rendered
    assert "pdftitle={Ananya Rao Agentic AI Developer}" in rendered
    assert "pdfsubject={generated resume}" in rendered
    assert "Provider: DeepSeek V4 Flash" in rendered
    assert "Model: deepseek-v4-flash" in rendered


def test_markdown_export_endpoint_returns_download(tmp_path: Path) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    store.save_resume_version(_version())
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get(
            "/api/resume-versions/export-test-version/export/markdown"
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert "attachment" in response.headers["content-disposition"]
    assert (
        'filename="jane_candidate_backend_engineer_mock.md"'
        in response.headers["content-disposition"]
    )
    assert response.content.startswith(b"# Jane Candidate")


def test_docx_export_endpoint_returns_download(tmp_path: Path) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    store.save_resume_version(_version())
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get("/api/resume-versions/export-test-version/export/docx")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument"
    )
    assert "attachment" in response.headers["content-disposition"]
    assert (
        'filename="jane_candidate_backend_engineer_mock.docx"'
        in response.headers["content-disposition"]
    )
    assert len(response.content) > 1000


def test_export_missing_version_returns_404(tmp_path: Path) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get("/api/resume-versions/missing/export/docx")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 404


@pytest.mark.skipif(
    shutil.which("latexmk") is None and shutil.which("pdflatex") is None,
    reason="LaTeX is not installed",
)
def test_pdf_export_returns_latex_pdf_when_latex_is_installed(tmp_path: Path) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    store.save_resume_version(_structured_version())
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get(
            "/api/resume-versions/export-test-version/export/pdf?template=jake_latex"
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.content.startswith(b"%PDF")
    assert count_pdf_pages(response.content) >= 1


def test_pdf_export_returns_clean_latex_dependency_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raise_missing(_: str) -> bytes:
        raise LatexCompilerError(
            "LaTeX PDF export requires a local TeX installation such as TeX Live.",
            status_code=501,
        )

    monkeypatch.setattr(
        "app.services.resume_export.compile_latex_to_pdf", raise_missing
    )
    store = ResumeVersionStore(tmp_path / "resume_versions")
    store.save_resume_version(_structured_version())
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get("/api/resume-versions/export-test-version/export/pdf")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 501
    assert "TeX installation" in response.json()["detail"]


def test_pdf_export_endpoint_uses_model_aware_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.services.resume_export.compile_latex_to_pdf", lambda _: b"%PDF-model"
    )
    monkeypatch.setattr("app.services.resume_export.count_pdf_pages", lambda _: 1)
    store = ResumeVersionStore(tmp_path / "resume_versions")
    store.save_resume_version(_model_version("deepseek", "deepseek-v4-pro"))
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get("/api/resume-versions/export-test-version/export/pdf")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert (
        'filename="ananya_rao_agentic_ai_developer_deepseek_v4_pro.pdf"'
        in response.headers["content-disposition"]
    )


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("gemini", "gemini-2.5-flash", "gemini"),
        ("deepseek", "deepseek-v4-flash", "deepseek_v4_flash"),
        ("deepseek", "deepseek-v4-pro", "deepseek_v4_pro"),
    ],
)
def test_pdf_export_headers_include_provider_model_filename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str | None,
    expected: str,
) -> None:
    monkeypatch.setattr(
        "app.services.resume_export.compile_latex_to_pdf", lambda _: b"%PDF-model"
    )
    monkeypatch.setattr("app.services.resume_export.count_pdf_pages", lambda _: 1)
    store = ResumeVersionStore(tmp_path / "resume_versions")
    store.save_resume_version(_model_version(provider, model))
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get("/api/resume-versions/export-test-version/export/pdf")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert (
        f'filename="ananya_rao_agentic_ai_developer_{expected}.pdf"'
        in response.headers["content-disposition"]
    )


@pytest.mark.parametrize(
    ("path", "extension"),
    [
        ("/api/resume-versions/export-test-version/export/markdown", "md"),
        ("/api/resume-versions/export-test-version/export/docx", "docx"),
        ("/api/resume-versions/export-test-version/export/tex", "tex"),
    ],
)
def test_non_pdf_export_headers_include_provider_model_filename(
    tmp_path: Path, path: str, extension: str
) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    store.save_resume_version(_model_version("deepseek", "deepseek-v4-flash"))
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get(path)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert (
        f'filename="ananya_rao_agentic_ai_developer_deepseek_v4_flash.{extension}"'
        in response.headers["content-disposition"]
    )


def test_pdf_export_uses_fit_pruning_when_strict_compact_still_exceeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = _structured_version()
    fitted_resume = version.structured_resume.model_copy(deep=True)
    fitted_resume.projects[0].bullets = [
        ResumeBulletItem(text="Kept fitted export bullet.")
    ]

    def fake_compile(tex: str) -> bytes:
        return tex.encode("utf-8")

    def fake_count(pdf: bytes) -> int:
        return 1 if b"Kept fitted export bullet" in pdf else 2

    monkeypatch.setattr("app.services.resume_export.compile_latex_to_pdf", fake_compile)
    monkeypatch.setattr("app.services.resume_export.count_pdf_pages", fake_count)
    monkeypatch.setattr(
        "app.services.resume_export.enforce_rendered_page_limit",
        lambda *_args, **_kwargs: SimpleNamespace(
            structured_resume=fitted_resume,
            pdf_content=b"%PDF-from-fit",
            warnings=["Resume fits one page and page count was verified."],
            fit_decisions=["Strict one-page mode removed a lower-priority project."],
            layout_diagnostics={"layout_density_used": "balanced"},
        ),
    )

    result = export_resume_pdf_latex(version, "jake_latex")

    assert b"Kept fitted export bullet" in result.content
    assert "Strict one-page mode removed a lower-priority project." in result.warnings


def test_pdf_export_uses_fit_when_strict_one_page_is_underfilled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = _structured_version()
    calls: dict[str, object] = {}
    fitted_resume = version.structured_resume.model_copy(deep=True)
    fitted_resume.projects[0].bullets = [
        ResumeBulletItem(text="Added underfill export bullet.")
    ]

    monkeypatch.setattr(
        "app.services.resume_export.compile_latex_to_pdf",
        lambda tex: tex.encode("utf-8"),
    )
    monkeypatch.setattr("app.services.resume_export.count_pdf_pages", lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_export.strict_one_page_pdf_needs_fitting",
        lambda *_args, **_kwargs: True,
    )

    def fake_fit(*_args, **kwargs):
        calls["stage"] = kwargs.get("underfill_solver_stage")
        calls["candidate_pool"] = kwargs.get("candidate_pool")
        return SimpleNamespace(
            structured_resume=fitted_resume,
            pdf_content=b"%PDF-underfill-fitted",
            warnings=["Resume fits one page and page count was verified."],
            fit_decisions=["Detected underfilled strict one-page output."],
            layout_diagnostics={"layout_density_used": "balanced"},
        )

    monkeypatch.setattr(
        "app.services.resume_export.enforce_rendered_page_limit",
        fake_fit,
    )

    result = export_resume_pdf_latex(version, "jake_latex")

    assert b"Added underfill export bullet" in result.content
    assert calls["stage"] == "export"
    assert calls["candidate_pool"] is not None
    assert "Detected underfilled strict one-page output." in result.warnings


def test_pdf_and_tex_exports_share_fitted_visible_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = _structured_version()
    version.structured_resume.projects[0].bullets = [
        ResumeBulletItem(text="Built reusable FastAPI export workflow.")
    ]
    fitted_resume = version.structured_resume.model_copy(deep=True)
    fitted_resume.projects[0].bullets = [
        ResumeBulletItem(text="Shared final fitted export bullet.")
    ]

    monkeypatch.setattr(
        "app.services.resume_export.compile_latex_to_pdf",
        lambda tex: tex.encode("utf-8"),
    )
    monkeypatch.setattr("app.services.resume_export.count_pdf_pages", lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_export.extract_pdf_text",
        lambda content: content.decode("utf-8"),
    )
    monkeypatch.setattr(
        "app.services.resume_export.strict_one_page_pdf_needs_fitting",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        "app.services.resume_export.enforce_rendered_page_limit",
        lambda *_args, **_kwargs: SimpleNamespace(
            structured_resume=fitted_resume,
            pdf_content=b"%PDF-fitted",
            warnings=["Resume fits one page and page count was verified."],
            fit_decisions=["Applied shared final export fit."],
            layout_diagnostics={"layout_density_used": "balanced"},
        ),
    )

    pdf = export_resume_pdf_latex(version, "jake_latex").content.decode("utf-8")
    tex = export_resume_tex(version, "jake_latex")[0].decode("utf-8")

    assert "Shared final fitted export bullet" in pdf
    assert "Shared final fitted export bullet" in tex
    assert "Built reusable FastAPI export workflow" not in pdf
    assert "Built reusable FastAPI export workflow" not in tex


def test_old_saved_cross_section_bullets_are_sanitized_in_pdf_and_tex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = _structured_version()
    version.structured_resume.experience[0].company = "NovaLens AI"
    version.structured_resume.experience[0].bullets = [
        ResumeBulletItem(
            text="Built source-backed NovaLens workflows.",
            source_ids=["exp_novalens_ai_2025_present.achievements.0"],
        ),
        ResumeBulletItem(
            text="Reduced TaskGrid dashboard load time by 34%.",
            source_ids=["exp_taskgrid_saas_2024_2025.achievements.1"],
        ),
    ]

    monkeypatch.setattr(
        "app.services.resume_export.compile_latex_to_pdf",
        lambda tex: tex.encode("utf-8"),
    )
    monkeypatch.setattr("app.services.resume_export.count_pdf_pages", lambda _: 1)
    monkeypatch.setattr(
        "app.services.resume_export.extract_pdf_text",
        lambda content: content.decode("utf-8"),
    )
    monkeypatch.setattr(
        "app.services.resume_export.strict_one_page_pdf_needs_fitting",
        lambda *_args, **_kwargs: False,
    )

    pdf = export_resume_pdf_latex(version, "jake_latex").content.decode("utf-8")
    tex = export_resume_tex(version, "jake_latex")[0].decode("utf-8")

    assert "Built source-backed NovaLens workflows" in pdf
    assert "Built source-backed NovaLens workflows" in tex
    assert "Reduced TaskGrid dashboard load time by 34%" not in pdf
    assert "Reduced TaskGrid dashboard load time by 34%" not in tex


def test_pdf_export_downloads_compact_pdf_when_strict_fit_cannot_prune(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = _structured_version()
    calls = {"compile": 0}

    def fake_compile(_: str) -> bytes:
        calls["compile"] += 1
        return f"%PDF-{calls['compile']}".encode()

    def raise_fit_error(*_args, **_kwargs):
        from app.services.resume_fit import StrictResumeFitError

        raise StrictResumeFitError("still too long")

    monkeypatch.setattr("app.services.resume_export.compile_latex_to_pdf", fake_compile)
    monkeypatch.setattr("app.services.resume_export.count_pdf_pages", lambda _: 2)
    monkeypatch.setattr(
        "app.services.resume_export.enforce_rendered_page_limit",
        raise_fit_error,
    )

    result = export_resume_pdf_latex(version, "jake_latex")

    assert result.content == b"%PDF-2"
    assert any("downloaded the compact PDF" in warning for warning in result.warnings)


def test_tex_export_endpoint_returns_source(tmp_path: Path) -> None:
    store = ResumeVersionStore(tmp_path / "resume_versions")
    store.save_resume_version(_structured_version())
    app.dependency_overrides[get_resume_version_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get(
            "/api/resume-versions/export-test-version/export/tex?template=plain_latex"
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert b"\\documentclass" in response.content
    assert (
        'filename="jane_candidate_backend_engineer_mock.tex"'
        in response.headers["content-disposition"]
    )
