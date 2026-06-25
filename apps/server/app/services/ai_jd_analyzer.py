import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.ai.base import AIProviderError, BaseAIProvider
from app.schemas.job_target import (
    AIJDAnalysis,
    JDAnalysis,
    JDResumeScoringRubric,
)
from app.services.jd_analysis_service import JDAnalysisService

logger = logging.getLogger(__name__)

SCORING_DIMENSIONS = {
    "required_skill_match": 22.0,
    "preferred_skill_match": 8.0,
    "responsibility_match": 16.0,
    "role_title_match": 6.0,
    "seniority_fit": 5.0,
    "domain_fit": 6.0,
    "project_relevance": 8.0,
    "certification_relevance": 3.0,
    "metric_strength": 5.0,
    "recency": 4.0,
    "source_confidence": 6.0,
    "ats_keyword_value": 5.0,
    "human_readability_value": 3.0,
    "page_fit_value": 3.0,
}


@dataclass(frozen=True)
class AIJDAnalyzerResult:
    analysis: JDAnalysis
    ai_jd_analysis: AIJDAnalysis | None
    jd_scoring_rubric: JDResumeScoringRubric
    diagnostics: dict[str, Any]


class AIJDAnalyzer:
    def __init__(self, deterministic_service: JDAnalysisService | None = None) -> None:
        self.deterministic_service = deterministic_service or JDAnalysisService()

    async def analyze(
        self,
        *,
        title: str,
        company: str,
        job_description: str,
        provider: BaseAIProvider | None = None,
    ) -> AIJDAnalyzerResult:
        deterministic = self.deterministic_service.analyze(
            title=title,
            company=company,
            job_description=job_description,
        )
        provider_name = provider.name if provider else None
        provider_model = provider.model_name if provider else None
        fallback_reason = _preflight_fallback_reason(provider)
        if fallback_reason:
            return self._fallback_result(
                deterministic,
                provider_name=provider_name,
                provider_model=provider_model,
                fallback_reason=fallback_reason,
                attempted=False,
            )

        try:
            assert provider is not None
            prompt = _load_jd_analysis_prompt(title, company, job_description)
            response = await provider.generate(
                prompt, **_provider_json_kwargs(provider)
            )
            ai_analysis = parse_ai_jd_analysis_response(response)
            analysis = jd_analysis_from_ai(ai_analysis, deterministic)
            rubric = build_scoring_rubric(ai_analysis, analysis)
            diagnostics = _diagnostics(
                attempted=True,
                used=True,
                fallback_reason=None,
                provider_name=provider.name,
                provider_model=provider.model_name,
                analysis=analysis,
                ai_analysis=ai_analysis,
                rubric=rubric,
            )
            return AIJDAnalyzerResult(
                analysis=analysis,
                ai_jd_analysis=ai_analysis,
                jd_scoring_rubric=rubric,
                diagnostics=diagnostics,
            )
        except (AIProviderError, ValidationError, ValueError, TypeError) as exc:
            logger.warning(
                "ai_jd_analysis_fallback provider=%s reason=%s",
                provider_name,
                exc,
            )
            return self._fallback_result(
                deterministic,
                provider_name=provider_name,
                provider_model=provider_model,
                fallback_reason=str(exc)[:240],
                attempted=True,
            )

    def _fallback_result(
        self,
        analysis: JDAnalysis,
        *,
        provider_name: str | None,
        provider_model: str | None,
        fallback_reason: str,
        attempted: bool,
    ) -> AIJDAnalyzerResult:
        rubric = build_scoring_rubric(None, analysis)
        diagnostics = _diagnostics(
            attempted=attempted,
            used=False,
            fallback_reason=fallback_reason,
            provider_name=provider_name,
            provider_model=provider_model,
            analysis=analysis,
            ai_analysis=None,
            rubric=rubric,
        )
        return AIJDAnalyzerResult(
            analysis=analysis,
            ai_jd_analysis=None,
            jd_scoring_rubric=rubric,
            diagnostics=diagnostics,
        )


def parse_ai_jd_analysis_response(response: dict[str, Any]) -> AIJDAnalysis:
    payload = _extract_provider_json_payload(response)
    payload = _normalize_ai_jd_analysis_payload(payload)
    return AIJDAnalysis.model_validate(payload)


def jd_analysis_from_ai(ai_analysis: AIJDAnalysis, fallback: JDAnalysis) -> JDAnalysis:
    tools = _dedupe(
        [
            *ai_analysis.tools_and_frameworks,
            *ai_analysis.programming_languages,
            *ai_analysis.databases,
            *ai_analysis.cloud_devops,
            *ai_analysis.frontend_skills,
            *ai_analysis.backend_skills,
            *ai_analysis.ai_or_data_skills,
            *ai_analysis.testing_quality_skills,
        ]
    )
    keywords = _dedupe(
        [
            *ai_analysis.must_have_skills,
            *ai_analysis.preferred_skills,
            *tools,
            *ai_analysis.ats_keywords,
            *[
                keyword
                for keywords in ai_analysis.keyword_clusters.values()
                for keyword in keywords
            ],
            *ai_analysis.domain_signals,
        ]
    )
    return JDAnalysis(
        required_skills=ai_analysis.must_have_skills or fallback.required_skills,
        preferred_skills=[
            skill
            for skill in ai_analysis.preferred_skills
            if skill.casefold()
            not in {item.casefold() for item in ai_analysis.must_have_skills}
        ]
        or fallback.preferred_skills,
        responsibilities=ai_analysis.responsibilities or fallback.responsibilities,
        tools_platforms_frameworks=tools or fallback.tools_platforms_frameworks,
        domain_keywords=ai_analysis.domain_signals or fallback.domain_keywords,
        keywords=(keywords or fallback.keywords)[:40],
        role_category=ai_analysis.role_category or fallback.role_category,
        seniority_signal=ai_analysis.seniority or fallback.seniority_signal,
    )


def build_scoring_rubric(
    ai_analysis: AIJDAnalysis | None, analysis: JDAnalysis
) -> JDResumeScoringRubric:
    target_role = ai_analysis.role_title if ai_analysis else analysis.role_category
    required = ai_analysis.must_have_skills if ai_analysis else analysis.required_skills
    preferred = (
        ai_analysis.preferred_skills if ai_analysis else analysis.preferred_skills
    )
    keyword_clusters = (
        ai_analysis.keyword_clusters
        if ai_analysis and ai_analysis.keyword_clusters
        else _keyword_clusters_from_analysis(analysis)
    )
    high_value = _dedupe(
        [
            *required[:12],
            *analysis.tools_platforms_frameworks[:10],
            *analysis.domain_keywords[:6],
        ]
    )
    role_family = ai_analysis.role_category if ai_analysis else analysis.role_category
    seniority = ai_analysis.seniority if ai_analysis else analysis.seniority_signal
    confidence = ai_analysis.confidence if ai_analysis else 0.45
    return JDResumeScoringRubric(
        target_role=target_role or analysis.role_category,
        role_family=role_family,
        seniority_level=seniority,
        scoring_weights=dict(SCORING_DIMENSIONS),
        required_keywords=_dedupe(required)[:20],
        preferred_keywords=_dedupe(preferred)[:20],
        high_value_keywords=high_value[:24],
        keyword_clusters=keyword_clusters,
        evidence_selection_strategy=[
            "Prioritize source-backed evidence for explicit required skills.",
            "Prefer responsibilities and outcomes that mirror the JD's work.",
            "Use recent, metric-backed evidence when it fits the target role.",
        ],
        project_selection_strategy=[
            "Select projects that demonstrate required skills and responsibilities.",
            "Prefer projects with clear technical scope, outcomes, and JD keywords.",
        ],
        certification_selection_strategy=[
            "Include certifications only when they support required or preferred JD keywords.",
            "Keep certification entries concise for page fit.",
        ],
        summary_strategy=[
            "Mention the target role family and strongest source-backed fit.",
            "Use exact JD keywords only where profile evidence supports them.",
        ],
        skills_strategy=[
            "Group skills by recruiter-scannable categories.",
            "List required and high-value keywords before lower-priority tools.",
        ],
        experience_strategy=[
            "Lead with role-relevant accomplishments, responsibilities, and metrics.",
            "Do not add unsupported missing requirements to experience bullets.",
        ],
        underfill_strategy=[
            "Backfill with source-backed high-value projects, certifications, or metrics.",
            "Prefer concise evidence over broad keyword repetition.",
        ],
        avoid_overfocus=_avoid_overfocus(role_family),
        unsupported_or_missing_requirements=_dedupe(required)[:20],
        confidence=confidence,
    )


def _load_jd_analysis_prompt(title: str, company: str, job_description: str) -> str:
    prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "jd_analysis.md"
    template = prompt_path.read_text(encoding="utf-8")
    return (
        template.replace("{{ title }}", title)
        .replace("{{ company }}", company)
        .replace("{{ job_description }}", job_description)
    )


def _provider_json_kwargs(provider: BaseAIProvider) -> dict[str, Any]:
    if provider.name == "gemini":
        return {"response_mime_type": "application/json"}
    return {}


def _preflight_fallback_reason(provider: BaseAIProvider | None) -> str | None:
    if provider is None:
        return "No AI provider is configured for JD analysis."
    if provider.name == "mock":
        return "Mock provider selected; using deterministic JD analysis."
    if provider.name in {"gemini", "deepseek"} and not provider.api_key:
        return f"Missing API key/config for {provider.name}."
    return None


def _extract_provider_json_payload(response: dict[str, Any]) -> Any:
    text: Any
    if "candidates" in response:
        text = response["candidates"][0]["content"]["parts"][0]["text"]
    elif "choices" in response:
        text = response["choices"][0]["message"]["content"]
    else:
        text = response
    if isinstance(text, dict):
        return text
    if not isinstance(text, str) or not text.strip():
        raise ValueError("AI provider returned empty JD analysis output.")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("AI provider returned non-JSON JD analysis output.") from exc


def _normalize_ai_jd_analysis_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    if isinstance(payload.get("analysis"), dict):
        payload = payload["analysis"]
    normalized = dict(payload)
    aliases = {
        "required_skills": "must_have_skills",
        "required": "must_have_skills",
        "nice_to_have_skills": "preferred_skills",
        "tools": "tools_and_frameworks",
        "frameworks": "tools_and_frameworks",
        "languages": "programming_languages",
        "cloud": "cloud_devops",
        "devops": "cloud_devops",
        "domains": "domain_signals",
        "keywords": "ats_keywords",
        "notes": "extraction_notes",
    }
    for source, target in aliases.items():
        if target not in normalized and source in normalized:
            normalized[target] = normalized[source]
    for key, value in list(normalized.items()):
        if key == "keyword_clusters" and isinstance(value, list):
            normalized[key] = {"general": _string_list(value)}
        elif key == "keyword_clusters" and isinstance(value, dict):
            normalized[key] = {
                str(name): _string_list(items)
                for name, items in value.items()
                if _string_list(items)
            }
        elif isinstance(value, list):
            normalized[key] = _string_list(value)
    return normalized


def _diagnostics(
    *,
    attempted: bool,
    used: bool,
    fallback_reason: str | None,
    provider_name: str | None,
    provider_model: str | None,
    analysis: JDAnalysis,
    ai_analysis: AIJDAnalysis | None,
    rubric: JDResumeScoringRubric,
) -> dict[str, Any]:
    return {
        "ai_jd_analysis_attempted": attempted,
        "ai_jd_analysis_used": used,
        "ai_jd_analysis_fallback_reason": fallback_reason,
        "ai_jd_analysis_provider": provider_name,
        "ai_jd_analysis_model": provider_model or None,
        "jd_analysis_confidence": ai_analysis.confidence if ai_analysis else 0.45,
        "jd_scoring_rubric_present": rubric is not None,
        "jd_role_family": analysis.role_category,
        "jd_seniority": analysis.seniority_signal,
        "jd_required_keywords": analysis.required_skills[:12],
        "jd_preferred_keywords": analysis.preferred_skills[:12],
        "jd_high_value_keywords": rubric.high_value_keywords[:12],
    }


def _keyword_clusters_from_analysis(analysis: JDAnalysis) -> dict[str, list[str]]:
    clusters: dict[str, list[str]] = {}
    if analysis.required_skills:
        clusters["required"] = analysis.required_skills[:12]
    if analysis.preferred_skills:
        clusters["preferred"] = analysis.preferred_skills[:12]
    if analysis.tools_platforms_frameworks:
        clusters["tools"] = analysis.tools_platforms_frameworks[:16]
    if analysis.domain_keywords:
        clusters["domain"] = analysis.domain_keywords[:10]
    return clusters


def _avoid_overfocus(role_family: str) -> list[str]:
    if role_family in {"ai_engineer", "agentic_ai_engineer"}:
        return [
            "Do not overuse AI keywords unless source evidence supports them.",
            "Do not let tooling names crowd out engineering outcomes.",
        ]
    return [
        "Do not force AI, RAG, or agent keywords unless the JD explicitly asks for them.",
        "Do not over-prioritize unrelated projects over direct role evidence.",
    ]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return _dedupe([str(item) for item in value if str(item).strip()])


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = value.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result
