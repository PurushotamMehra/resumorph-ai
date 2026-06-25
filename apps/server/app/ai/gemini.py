import logging
import time
from typing import Any

import httpx

from app.ai.base import (
    AIProviderError,
    BaseAIProvider,
    load_generated_resume_prompt,
    load_resume_analysis_prompt,
    parse_generated_resume_json,
    parse_analysis_json,
    provider_http_error,
    validate_analysis_payload,
)
from app.schemas.analysis import ResumeAnalysisResult
from app.schemas.generated_resume import GeneratedResumeResult, ResumeGenerationOptions

UNSUPPORTED_SCHEMA_KEYS = {
    "$defs",
    "$ref",
    "additionalProperties",
    "default",
    "description",
    "examples",
    "format",
    "maximum",
    "maxLength",
    "minimum",
    "minLength",
}

logger = logging.getLogger(__name__)


class GeminiProvider(BaseAIProvider):
    @property
    def name(self) -> str:
        return "gemini"

    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        if not self.api_key:
            raise AIProviderError("Gemini API key is missing.")

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": kwargs,
        }
        started = time.perf_counter()
        logger.info(
            "gemini_request_started model=%s prompt_chars=%s config_keys=%s",
            self.model_name,
            len(prompt),
            sorted(kwargs),
        )
        try:
            async with httpx.AsyncClient(timeout=45) as client:
                response = await client.post(
                    url, params={"key": self.api_key}, json=payload
                )
        except httpx.TimeoutException as exc:
            raise AIProviderError("Gemini request timed out.") from exc
        except httpx.RequestError as exc:
            raise AIProviderError("Gemini request failed before a response.") from exc
        if response.status_code >= 400:
            try:
                payload: Any = response.json()
            except ValueError:
                payload = {}
            logger.warning(
                "gemini_request_failed status=%s duration_ms=%s",
                response.status_code,
                round((time.perf_counter() - started) * 1000),
            )
            raise provider_http_error("Gemini", response.status_code, payload)
        logger.info(
            "gemini_request_finished status=%s duration_ms=%s",
            response.status_code,
            round((time.perf_counter() - started) * 1000),
        )
        return response.json()

    async def analyze_resume(
        self, resume_text: str, job_description: str
    ) -> ResumeAnalysisResult:
        prompt = load_resume_analysis_prompt(resume_text, job_description)
        response = await self.generate(
            prompt,
            response_mime_type="application/json",
            response_schema=_gemini_schema(ResumeAnalysisResult.model_json_schema()),
        )
        try:
            text = response["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AIProviderError(
                "Gemini response did not include analysis text."
            ) from exc
        if isinstance(text, dict):
            logger.info("gemini_analysis_response parsed=dict")
            return validate_analysis_payload(text)
        logger.info("gemini_analysis_response chars=%s", len(text))
        return parse_analysis_json(text)

    async def generate_resume(
        self,
        resume_text: str,
        job_description: str,
        analysis: ResumeAnalysisResult | None = None,
        options: ResumeGenerationOptions | None = None,
    ) -> GeneratedResumeResult:
        prompt = load_generated_resume_prompt(
            resume_text, job_description, analysis, options
        )
        response = await self.generate(
            prompt,
            response_mime_type="application/json",
            response_schema=_gemini_schema(GeneratedResumeResult.model_json_schema()),
        )
        try:
            text = response["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AIProviderError(
                "Gemini response did not include generated resume text."
            ) from exc
        if not isinstance(text, str) or not text.strip():
            raise AIProviderError("Gemini returned an empty generated resume.")
        logger.info("gemini_generate_resume_response chars=%s", len(text))
        return parse_generated_resume_json(text)


def _gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    return _sanitize_gemini_schema(schema, schema)


def _sanitize_gemini_schema(
    schema: dict[str, Any], root: dict[str, Any]
) -> dict[str, Any]:
    if "$ref" in schema:
        resolved = _resolve_ref(str(schema["$ref"]), root)
        return _sanitize_gemini_schema(resolved, root)
    if "anyOf" in schema:
        return _sanitize_union(schema["anyOf"], root)
    if "oneOf" in schema:
        return _sanitize_union(schema["oneOf"], root)
    if "allOf" in schema:
        sanitized_all = [
            _sanitize_gemini_schema(item, root)
            for item in schema["allOf"]
            if isinstance(item, dict)
        ]
        return sanitized_all[0] if sanitized_all else {}

    sanitized: dict[str, Any] = {}
    for key, value in schema.items():
        if key in UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "title" and isinstance(value, str):
            continue
        if isinstance(value, dict):
            sanitized[key] = _sanitize_gemini_schema(value, root)
        elif isinstance(value, list):
            sanitized[key] = [
                _sanitize_gemini_schema(item, root) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            sanitized[key] = value
    _prune_required_fields(sanitized)
    return sanitized


def _sanitize_union(items: list[Any], root: dict[str, Any]) -> dict[str, Any]:
    schemas = [item for item in items if isinstance(item, dict)]
    non_null = [item for item in schemas if item.get("type") != "null"]
    if not non_null:
        return {"type": "string", "nullable": True}
    sanitized = _sanitize_gemini_schema(non_null[0], root)
    if len(non_null) != len(schemas):
        sanitized["nullable"] = True
    return sanitized


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    if not ref.startswith("#/"):
        return {}
    current: Any = root
    for part in ref.removeprefix("#/").split("/"):
        if not isinstance(current, dict):
            return {}
        current = current.get(part)
    return current if isinstance(current, dict) else {}


def _prune_required_fields(schema: dict[str, Any]) -> None:
    required = schema.get("required")
    properties = schema.get("properties")
    if not isinstance(required, list) or not isinstance(properties, dict):
        return
    schema["required"] = [
        item for item in required if isinstance(item, str) and item in properties
    ]
