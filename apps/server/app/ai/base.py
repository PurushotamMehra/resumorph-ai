from abc import ABC, abstractmethod
import json
from pathlib import Path
import re
from typing import Any

from pydantic import ValidationError

from app.schemas.analysis import ResumeAnalysisResult
from app.schemas.generated_resume import GeneratedResumeResult, ResumeGenerationOptions


class AIProviderError(RuntimeError):
    pass


def provider_http_error(
    provider: str, status_code: int, payload: Any
) -> AIProviderError:
    message = ""
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or error.get("code") or "")
        elif isinstance(error, str):
            message = error
    detail = f"{provider} request failed with HTTP {status_code}."
    if message:
        detail = f"{detail} {message[:240]}"
    return AIProviderError(detail)


class BaseAIProvider(ABC):
    def __init__(self, api_key: str = "", model_name: str = "") -> None:
        self.api_key = api_key
        self.model_name = model_name

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    async def analyze_resume(
        self, resume_text: str, job_description: str
    ) -> ResumeAnalysisResult:
        raise NotImplementedError

    @abstractmethod
    async def generate_resume(
        self,
        resume_text: str,
        job_description: str,
        analysis: ResumeAnalysisResult | None = None,
        options: ResumeGenerationOptions | None = None,
    ) -> GeneratedResumeResult:
        raise NotImplementedError


def load_resume_analysis_prompt(resume_text: str, job_description: str) -> str:
    prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "resume_analysis.md"
    template = prompt_path.read_text(encoding="utf-8")
    return template.replace("{{ resume_text }}", resume_text).replace(
        "{{ job_description }}", job_description
    )


def load_generated_resume_prompt(
    resume_text: str,
    job_description: str,
    analysis: ResumeAnalysisResult | None = None,
    options: ResumeGenerationOptions | None = None,
) -> str:
    prompt_path = (
        Path(__file__).resolve().parents[1] / "prompts" / "generated_resume.md"
    )
    template = prompt_path.read_text(encoding="utf-8")
    analysis_summary = analysis.summary if analysis else "No prior analysis provided."
    matched_keywords = ", ".join(analysis.matched_keywords) if analysis else ""
    missing_keywords = ", ".join(analysis.missing_keywords) if analysis else ""
    options = options or ResumeGenerationOptions()
    length_rules = _length_rules(options)
    return (
        template.replace("{{ resume_text }}", resume_text)
        .replace("{{ job_description }}", job_description)
        .replace("{{ analysis_summary }}", analysis_summary)
        .replace("{{ matched_keywords }}", matched_keywords)
        .replace("{{ missing_keywords }}", missing_keywords)
        .replace("{{ target_page_count }}", str(options.target_page_count))
        .replace("{{ page_limit_mode }}", options.page_limit_mode)
        .replace("{{ content_density }}", options.content_density)
        .replace("{{ rewrite_strategy }}", options.rewrite_strategy)
        .replace("{{ length_rules }}", length_rules)
    )


def _length_rules(options: ResumeGenerationOptions) -> str:
    if options.target_page_count == 1 and options.page_limit_mode == "strict":
        return (
            "- Generate a compact one-page resume draft.\n"
            "- Keep the summary to 2 lines maximum.\n"
            "- Keep skills compact and grouped.\n"
            "- Prioritize only the most JD-relevant roles, bullets, and projects.\n"
            "- Bullets should usually be one line each.\n"
            "- Avoid long paragraphs, repeated keywords, and low-relevance content.\n"
            "- When metrics are unavailable, use compact scope/context bullets instead of placeholders.\n"
            "- Detailed content density must not override the one-page strict limit.\n"
            "- Return a length warning if important content was omitted for length."
        )
    if options.target_page_count == 1:
        return (
            "- Aim for one page, but preserve critical truthful content.\n"
            "- Keep sections concise and JD-relevant.\n"
            "- Return a length warning if the resume likely needs two pages."
        )
    return (
        "- A fuller two-page resume is allowed.\n"
        "- Include more relevant project and experience detail where supported.\n"
        "- Avoid fluff, repeated keywords, unsupported claims, and metric placeholders.\n"
        "- Keep ATS-friendly Markdown formatting."
    )


def validate_analysis_payload(payload: Any) -> ResumeAnalysisResult:
    payload = normalize_analysis_payload(payload)
    try:
        return ResumeAnalysisResult.model_validate(payload)
    except ValidationError as exc:
        raise AIProviderError(
            "AI provider returned invalid resume analysis JSON."
        ) from exc


def normalize_analysis_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    rewritten_bullets = payload.get("rewritten_bullets")
    if not isinstance(rewritten_bullets, list):
        return payload

    normalized_bullets: list[Any] = []
    changed = False
    for item in rewritten_bullets:
        if isinstance(item, str):
            normalized_bullets.append(item)
            continue
        if isinstance(item, dict):
            replacement = _first_rewritten_bullet_text(item)
            if replacement is not None:
                normalized_bullets.append(replacement)
                changed = True
                continue
        normalized_bullets.append(item)
    if not changed:
        return payload
    normalized = dict(payload)
    normalized["rewritten_bullets"] = normalized_bullets
    return normalized


def _first_rewritten_bullet_text(item: dict[str, Any]) -> str | None:
    for key in ("rewritten", "rewrite", "text", "suggestion", "improved", "bullet"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def parse_analysis_json(raw_text: str) -> ResumeAnalysisResult:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise AIProviderError(
            "AI provider returned non-JSON resume analysis output."
        ) from exc
    return validate_analysis_payload(payload)


def validate_generated_resume_payload(payload: Any) -> GeneratedResumeResult:
    payload = normalize_generated_resume_payload(payload)
    try:
        return GeneratedResumeResult.model_validate(payload)
    except ValidationError as exc:
        raise AIProviderError(
            f"AI provider returned invalid generated resume JSON: {_validation_summary(exc)}"
        ) from exc


def parse_generated_resume_json(raw_text: str) -> GeneratedResumeResult:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        extracted = _extract_json_object(raw_text)
        if extracted is None:
            raise AIProviderError(
                "AI provider returned non-JSON generated resume output."
            ) from exc
        try:
            payload = json.loads(extracted)
        except json.JSONDecodeError as extracted_exc:
            raise AIProviderError(
                "AI provider returned non-JSON generated resume output."
            ) from extracted_exc
    return validate_generated_resume_payload(payload)


def normalize_generated_resume_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload

    normalized = dict(payload)
    markdown = (
        normalized.get("generated_resume_markdown")
        or normalized.get("markdown")
        or normalized.get("resume_markdown")
        or normalized.get("generated_markdown")
    )
    structured = normalized.get("structured_resume") or normalized.get("resume")
    if isinstance(structured, dict):
        normalized["structured_resume"] = _normalize_structured_resume(structured)
    if markdown is not None and str(markdown).strip():
        normalized["generated_resume_markdown"] = str(markdown)
    elif normalized.get("structured_resume"):
        normalized["generated_resume_markdown"] = "__render_from_structured_resume__"

    return {
        "generated_resume_markdown": normalized.get("generated_resume_markdown"),
        "structured_resume": normalized.get("structured_resume"),
        "warnings": _string_list(normalized.get("warnings")),
        "length_warnings": _string_list(normalized.get("length_warnings")),
    }


def _normalize_structured_resume(payload: dict[str, Any]) -> dict[str, Any]:
    header = _normalize_contact(payload.get("header") or payload.get("contact") or {})
    contact = _normalize_contact(payload.get("contact") or payload.get("header") or {})
    return {
        "header": header,
        "contact": contact,
        "summary": _optional_string(payload.get("summary")),
        "skills": _normalize_skills(payload.get("skills")),
        "experience": [
            _normalize_experience_item(item)
            for item in _dict_list(payload.get("experience"))
        ],
        "projects": [
            _normalize_project_item(item)
            for item in _dict_list(payload.get("projects"))
        ],
        "education": [
            _normalize_education_item(item)
            for item in _dict_list(payload.get("education"))
        ],
        "certifications": _normalize_certifications(payload.get("certifications")),
        "extra_sections": [
            _normalize_extra_section(item)
            for item in _dict_list(payload.get("extra_sections"))
        ],
        "warnings": _string_list(payload.get("warnings")),
    }


def _normalize_contact(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        payload = {}
    return {
        "name": str(payload.get("name") or "[Your Name]"),
        "email": _optional_string(payload.get("email")),
        "phone": _optional_string(payload.get("phone")),
        "location": _optional_string(payload.get("location")),
        "links": [_normalize_link(link) for link in _list(payload.get("links"))],
    }


def _normalize_link(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        label = payload.get("label") or payload.get("name") or payload.get("url") or ""
        return {"label": str(label), "url": _optional_string(payload.get("url"))}
    return {"label": str(payload), "url": None}


def _normalize_skills(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        return [
            {"label": str(label), "skills": _string_list(skills)}
            for label, skills in payload.items()
        ]
    return [
        {
            "label": str(item.get("label") or item.get("name") or "Skills"),
            "skills": _string_list(item.get("skills") or item.get("items")),
        }
        for item in _dict_list(payload)
    ]


def _normalize_experience_item(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": str(payload.get("title") or payload.get("role") or "[Role]"),
        "company": _optional_string(payload.get("company")),
        "location": _optional_string(payload.get("location")),
        "start_date": _optional_string(payload.get("start_date")),
        "end_date": _optional_string(payload.get("end_date")),
        "bullets": _normalize_bullets(payload.get("bullets")),
    }


def _normalize_project_item(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(payload.get("name") or "[Project]"),
        "technologies": _string_list(
            payload.get("technologies") or payload.get("tech_stack")
        ),
        "links": [_normalize_link(link) for link in _list(payload.get("links"))],
        "start_date": _optional_string(payload.get("start_date")),
        "end_date": _optional_string(payload.get("end_date")),
        "bullets": _normalize_bullets(payload.get("bullets")),
    }


def _normalize_education_item(payload: dict[str, Any]) -> dict[str, Any]:
    details = _string_list(payload.get("details") or payload.get("raw_details"))
    field = payload.get("field") or payload.get("branch")
    if field:
        details.append(str(field))
    return {
        "institution": str(payload.get("institution") or "[Institution]"),
        "degree": _optional_string(payload.get("degree")),
        "location": _optional_string(payload.get("location")),
        "graduation_date": _optional_string(
            payload.get("graduation_date") or payload.get("end_date")
        ),
        "details": details,
    }


def _normalize_extra_section(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": str(payload.get("title") or payload.get("name") or "Additional"),
        "items": _string_list(payload.get("items") or payload.get("bullets")),
    }


def _normalize_certifications(payload: Any) -> list[dict[str, Any]]:
    certifications: list[dict[str, Any]] = []
    for item in _list(payload):
        if isinstance(item, dict):
            name = (
                item.get("name")
                or item.get("title")
                or item.get("certification")
                or item.get("label")
            )
            if not name:
                continue
            certifications.append(
                {
                    "name": str(name),
                    "issuer": _optional_string(item.get("issuer")),
                    "date": _optional_string(item.get("date") or item.get("issued")),
                    "expiry": _optional_string(item.get("expiry")),
                    "credential_url": _optional_string(
                        item.get("credential_url")
                        or item.get("url")
                        or item.get("link")
                    ),
                    "skills": _string_list(item.get("skills")),
                }
            )
        elif str(item).strip():
            certifications.append(
                {
                    "name": str(item).strip(),
                    "issuer": None,
                    "date": None,
                    "expiry": None,
                    "credential_url": None,
                    "skills": [],
                }
            )
    return certifications


def _normalize_bullets(payload: Any) -> list[dict[str, Any]]:
    bullets: list[dict[str, Any]] = []
    for item in _list(payload):
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("bullet") or "")
            if not text:
                continue
            bullets.append(
                {
                    "text": text,
                    "source_evidence": _string_list(item.get("source_evidence"))
                    or [text],
                    "source_ids": _string_list(item.get("source_ids")),
                    "confidence": item.get("confidence", 0.5),
                    "needs_user_metric": bool(item.get("needs_user_metric", False)),
                }
            )
        elif str(item).strip():
            text = str(item).strip()
            bullets.append(
                {
                    "text": text,
                    "source_evidence": [text],
                    "source_ids": [],
                    "confidence": 0.5,
                    "needs_user_metric": False,
                }
            )
    return bullets


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _dict_list(value: Any) -> list[dict[str, Any]]:
    return [item for item in _list(value) if isinstance(item, dict)]


def _string_list(value: Any) -> list[str]:
    items = []
    for item in _list(value):
        if isinstance(item, str):
            rendered = item
        elif isinstance(item, dict):
            rendered = _compact_dict_text(item)
        else:
            rendered = str(item)
        if rendered.strip():
            items.append(rendered)
    return items


def _compact_dict_text(value: dict[str, Any]) -> str:
    preferred = (
        value.get("name")
        or value.get("title")
        or value.get("label")
        or value.get("description")
    )
    if preferred:
        return str(preferred)
    parts = [str(item).strip() for item in value.values() if str(item).strip()]
    return " | ".join(parts)


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    rendered = str(value).strip()
    return rendered or None


def _extract_json_object(raw_text: str) -> str | None:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.S)
    if fenced:
        return fenced.group(1)
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start == -1 or end <= start:
        return None
    return raw_text[start : end + 1]


def _validation_summary(exc: ValidationError) -> str:
    first = exc.errors()[0] if exc.errors() else {}
    location = ".".join(str(part) for part in first.get("loc", []))
    message = str(first.get("msg") or "schema mismatch")
    return f"{location}: {message}" if location else message
