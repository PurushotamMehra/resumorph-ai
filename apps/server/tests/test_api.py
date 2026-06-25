import asyncio
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.ai.base import (
    AIProviderError,
    parse_analysis_json,
    validate_analysis_payload,
    validate_generated_resume_payload,
)
from app.ai.deepseek import DeepSeekProvider
from app.ai.gemini import _gemini_schema
from app.ai.mock import MockProvider
from app.api.endpoints.analysis import analyze_resume
from app.api.endpoints.generated_resume import _generation_fingerprint
from app.api.endpoints.health import health_check
from app.api.endpoints.jobs import analyze_job
from app.api.endpoints.resume import rewrite_bullets
from app.core.config import Settings
from app.schemas.analysis import ResumeAnalysisRequest, ResumeAnalysisResult
from app.schemas.generated_resume import GeneratedResumeResult, GenerateResumeRequest
from app.schemas.jobs import JobAnalyzeRequest
from app.schemas.resume import ResumeRewriteRequest, ResumeUploadRequest
from app.main import app
from app.services.ai_service import AIService


def test_health_check_returns_ok() -> None:
    response = health_check()

    assert response.status == "ok"
    assert response.service == "resume-ai-server"


def test_request_logging_adds_request_id_and_completion_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="app.request")
    client = TestClient(app)

    response = client.get("/api/health", headers={"X-Request-ID": "test-request"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "test-request"
    assert "request_started" in caplog.text
    assert "request_finished method=GET path=/api/health status=200" in caplog.text


@pytest.mark.parametrize("filename", ["resume.exe", "resume.png"])
def test_resume_upload_rejects_unsupported_file_type(filename: str) -> None:
    with pytest.raises(ValidationError):
        ResumeUploadRequest(filename=filename, content_base64="ZmFrZQ==")


def test_resume_upload_rejects_empty_file_content() -> None:
    with pytest.raises(ValidationError):
        ResumeUploadRequest(filename="resume.pdf", content_base64="   ")


def test_job_analyze_returns_explainable_fields() -> None:
    response = analyze_job(
        JobAnalyzeRequest(
            title="Backend Engineer",
            company="Example Co",
            description="Build APIs, own services, and improve reliability with Python.",
        )
    )

    assert response.summary
    assert response.keywords
    assert response.recommended_resume_focus


def test_rewrite_bullets_preserves_needs_metric_guardrail() -> None:
    response = rewrite_bullets(
        ResumeRewriteRequest(
            provider="gemini",
            bullets=["Improved an internal workflow for the team."],
        )
    )

    assert response.formula == "Accomplished [X] as measured by [Y], by doing [Z]."
    rewritten = response.rewritten_bullets[0]
    assert rewritten.needs_metric is True
    assert rewritten.metric_questions


def test_resume_analysis_schema_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ResumeAnalysisResult(
            overall_score=80,
            summary="Good match.",
            matched_keywords=[],
            missing_keywords=[],
            weak_bullets=[],
            rewritten_bullets=[],
            profile_gaps=[],
            ats_notes=[],
            next_actions=[],
            invented_claim="not allowed",
        )


def _analysis_payload(rewritten_bullets):
    return {
        "overall_score": 80,
        "summary": "Good match.",
        "matched_keywords": [],
        "missing_keywords": [],
        "weak_bullets": [],
        "rewritten_bullets": rewritten_bullets,
        "profile_gaps": [],
        "ats_notes": [],
        "next_actions": [],
    }


def test_resume_analysis_rewritten_bullets_accepts_string_list() -> None:
    result = validate_analysis_payload(
        _analysis_payload(["Improved API reliability with source-backed scope."])
    )

    assert result.rewritten_bullets == [
        "Improved API reliability with source-backed scope."
    ]


def test_resume_analysis_rewritten_bullets_normalizes_dict_rewrite() -> None:
    result = validate_analysis_payload(
        _analysis_payload(
            [
                {
                    "original": "Improved API reliability.",
                    "rewritten": "Improved API reliability with source-backed scope.",
                }
            ]
        )
    )

    assert result.rewritten_bullets == [
        "Improved API reliability with source-backed scope."
    ]


def test_resume_analysis_rewritten_bullets_rejects_unusable_dict() -> None:
    with pytest.raises(AIProviderError):
        validate_analysis_payload(_analysis_payload([{"original": "Weak bullet."}]))


def test_mock_provider_returns_xyz_rewrites() -> None:
    provider = MockProvider()

    result = asyncio.run(
        provider.analyze_resume(
            resume_text=(
                "Python backend engineer\n"
                "- Improved API reliability for internal services.\n"
                "- Built FastAPI services with SQL databases."
            ),
            job_description=(
                "Backend Engineer role using Python, FastAPI, SQL, APIs, "
                "reliability, and cloud services."
            ),
        ),
    )

    assert result.overall_score > 0
    assert "python" in result.matched_keywords
    assert result.rewritten_bullets
    assert "clearer scope" in result.rewritten_bullets[0]
    assert "[add metric]" not in result.rewritten_bullets[0]


def test_analyze_endpoint_uses_mock_provider() -> None:
    payload = ResumeAnalysisRequest(
        resume_text=(
            "Python backend engineer\n- Improved API reliability for internal services."
        ),
        job_description=(
            "Backend Engineer role using Python, APIs, reliability, "
            "FastAPI, and distributed services."
        ),
        provider="mock",
    )

    result = asyncio.run(analyze_resume(payload))

    assert result.overall_score >= 0
    assert "python" in result.matched_keywords
    assert result.next_actions


def test_provider_selection_returns_requested_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.ai_service.get_settings",
        lambda: Settings(RESUME_AI_PROVIDER="mock"),
    )

    service = AIService()

    assert service.get_provider("mock").name == "mock"


@pytest.mark.parametrize(
    ("provider_mode", "model_name"),
    [
        ("deepseek_v4_flash", "deepseek-v4-flash"),
        ("deepseek_v4_pro", "deepseek-v4-pro"),
    ],
)
def test_deepseek_provider_modes_map_to_official_models(
    monkeypatch: pytest.MonkeyPatch,
    provider_mode: str,
    model_name: str,
) -> None:
    monkeypatch.setattr(
        "app.services.ai_service.get_settings",
        lambda: Settings(
            DEEPSEEK_API_KEY="test-key",
            DEEPSEEK_MODEL="legacy-deepseek-default",
            RESUME_AI_PROVIDER="mock",
        ),
    )

    service = AIService()
    provider = service.get_provider(provider_mode)

    assert provider.name == "deepseek"
    assert provider.model_name == model_name


def test_deepseek_v4_pro_uses_longer_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.ai_service.get_settings",
        lambda: Settings(
            DEEPSEEK_API_KEY="test-key",
            DEEPSEEK_TIMEOUT_SECONDS=120,
            DEEPSEEK_V4_PRO_TIMEOUT_SECONDS=240,
            RESUME_AI_PROVIDER="mock",
        ),
    )

    service = AIService()

    assert service.get_provider("deepseek_v4_flash").timeout_seconds == 120
    assert service.get_provider("deepseek_v4_pro").timeout_seconds == 240


@pytest.mark.parametrize(
    "provider_mode",
    ["mock", "gemini", "deepseek_v4_flash", "deepseek_v4_pro"],
)
def test_generate_resume_request_accepts_provider_modes(provider_mode: str) -> None:
    request = GenerateResumeRequest(
        resume_text="Backend engineer with FastAPI and SQL delivery experience.",
        job_description="Backend engineer role using FastAPI, SQL, APIs, and testing.",
        provider=provider_mode,
    )

    assert request.provider == provider_mode


def test_missing_provider_key_falls_back_to_mock(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("WARNING", logger="app.services.ai_service")
    monkeypatch.setattr(
        "app.services.ai_service.get_settings",
        lambda: Settings(
            RESUME_AI_PROVIDER="gemini",
            GEMINI_API_KEY="",
        ),
    )

    service = AIService()

    assert service.get_provider("gemini").name == "mock"
    assert "ai_provider_fallback provider=gemini reason=missing_api_key" in caplog.text


def test_deepseek_model_config_respects_env_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.ai_service.get_settings",
        lambda: Settings(
            DEEPSEEK_API_KEY="test-key",
            DEEPSEEK_MODEL="deepseek-v4-pro",
            RESUME_AI_PROVIDER="deepseek",
        ),
    )

    service = AIService()

    assert service.get_provider("deepseek").model_name == "deepseek-v4-pro"


def test_deepseek_model_config_default_still_exists() -> None:
    settings = Settings()

    assert settings.deepseek_model


def test_generation_fingerprint_changes_when_provider_model_changes() -> None:
    base = {
        "pipeline": "general-v1",
        "source_hash": "profile",
        "job_hash": "job",
        "provider": "deepseek",
        "options": {"target_page_count": 1},
    }

    first = _generation_fingerprint({**base, "model": "deepseek-v4-flash"})
    second = _generation_fingerprint({**base, "model": "deepseek-v4-pro"})

    assert first != second


def test_invalid_provider_raises_readable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.ai_service.get_settings",
        lambda: Settings(RESUME_AI_PROVIDER="mock"),
    )
    service = AIService()

    with pytest.raises(ValueError, match="Unknown AI provider"):
        service.get_provider("openrouter")


def test_malformed_model_response_raises_provider_error() -> None:
    with pytest.raises(AIProviderError, match="non-JSON"):
        parse_analysis_json("not json")


def test_gemini_schema_removes_unsupported_pydantic_references() -> None:
    schema = _gemini_schema(GeneratedResumeResult.model_json_schema())
    rendered = str(schema)

    assert "$defs" not in rendered
    assert "$ref" not in rendered
    assert "anyOf" not in rendered
    assert "any_of" not in rendered
    assert "additionalProperties" not in rendered
    assert schema["type"] == "object"
    assert "generated_resume_markdown" in schema["properties"]
    assert _dangling_required_fields(schema) == []


def _dangling_required_fields(schema: object, path: str = "") -> list[str]:
    dangling: list[str] = []
    if isinstance(schema, dict):
        required = schema.get("required")
        properties = schema.get("properties")
        if isinstance(required, list) and isinstance(properties, dict):
            dangling.extend(
                f"{path}.{item}" if path else str(item)
                for item in required
                if item not in properties
            )
        for key, value in schema.items():
            child_path = f"{path}.{key}" if path else str(key)
            dangling.extend(_dangling_required_fields(value, child_path))
    elif isinstance(schema, list):
        for index, value in enumerate(schema):
            dangling.extend(_dangling_required_fields(value, f"{path}[{index}]"))
    return dangling


def test_deepseek_generate_resume_uses_json_generate_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_generate(
        self: DeepSeekProvider, prompt: str, **kwargs: object
    ) -> dict[str, object]:
        captured["prompt"] = prompt
        captured["kwargs"] = kwargs
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"generated_resume_markdown":"# Jane\\n\\n## Summary\\n\\n'
                            'Backend engineer with Python experience.",'
                            '"structured_resume":null,'
                            '"warnings":[],"length_warnings":[]}'
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(DeepSeekProvider, "generate", fake_generate)
    provider = DeepSeekProvider(api_key="key", model_name="deepseek-test")

    result = asyncio.run(
        provider.generate_resume(
            "Backend Engineer\n- Built Python APIs with FastAPI and SQL.",
            "Backend role using Python and FastAPI.",
        )
    )

    assert "response_format" not in captured["kwargs"]
    assert result.generated_resume_markdown.startswith("# Jane")


def test_generated_resume_payload_normalizes_common_provider_shape_drift() -> None:
    result = validate_generated_resume_payload(
        {
            "markdown": "# Purushotam Mehra\n\n## Summary\n\nAI Software Engineer.",
            "structured_resume": {
                "contact": {
                    "name": "Purushotam Mehra",
                    "links": ["github.com/PurushotamMehra"],
                },
                "skills": {
                    "AI": ["RAG", "Vector Search"],
                    "Backend": ["FastAPI"],
                },
                "experience": [
                    {
                        "role": "Software Engineer",
                        "company": "LTM Limited",
                        "bullets": [
                            "Delivered Temenos banking deliverables for a Saudi banking client."
                        ],
                    }
                ],
                "projects": [
                    {
                        "name": "Second Brain AI",
                        "tech_stack": ["Flutter", "FastAPI"],
                        "bullets": ["Built retrieval-grounded note chat."],
                    }
                ],
                "education": [
                    {
                        "institution": "Ramrao Adik Institute of Technology",
                        "field": "Computer Engineering",
                        "end_date": "2024",
                    }
                ],
                "certifications": [{"name": "Example Certification"}],
            },
        }
    )

    assert result.generated_resume_markdown.startswith("# Purushotam")
    assert result.structured_resume is not None
    assert (
        result.structured_resume.contact.links[0].label == "github.com/PurushotamMehra"
    )
    assert result.structured_resume.skills[0].label == "AI"
    assert result.structured_resume.experience[0].title == "Software Engineer"
    assert result.structured_resume.experience[0].bullets[0].source_evidence == [
        "Delivered Temenos banking deliverables for a Saudi banking client."
    ]
    assert result.structured_resume.projects[0].technologies == ["Flutter", "FastAPI"]
    assert result.structured_resume.education[0].graduation_date == "2024"
    assert result.structured_resume.certifications[0].name == "Example Certification"


def test_generated_resume_payload_accepts_structured_resume_without_markdown() -> None:
    result = validate_generated_resume_payload(
        {
            "generated_resume_markdown": "",
            "structured_resume": {
                "contact": {"name": "Jane Candidate"},
                "summary": "Backend engineer focused on Python APIs.",
                "experience": [
                    {
                        "title": "Backend Engineer",
                        "company": "Example Co",
                        "bullets": [
                            {
                                "text": "Built Python APIs with FastAPI and SQL.",
                                "source_evidence": [
                                    "Built Python APIs with FastAPI and SQL."
                                ],
                            }
                        ],
                    }
                ],
                "certifications": [
                    {
                        "name": "Backend APIs",
                        "issuer": "Example Learning",
                        "credential_url": None,
                    }
                ],
            },
        }
    )

    assert result.generated_resume_markdown == "__render_from_structured_resume__"
    assert result.structured_resume is not None
    assert result.structured_resume.certifications[0].name == "Backend APIs"


def test_ai_provider_diagnostic_script_imports() -> None:
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "check_ai_providers.py"
    )
    spec = importlib.util.spec_from_file_location("check_ai_providers", script_path)

    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert hasattr(module, "check_provider")
