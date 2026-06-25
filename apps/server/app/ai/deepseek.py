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
)
from app.schemas.analysis import ResumeAnalysisResult
from app.schemas.generated_resume import GeneratedResumeResult, ResumeGenerationOptions

logger = logging.getLogger(__name__)


class DeepSeekProvider(BaseAIProvider):
    """DeepSeek chat-completions provider.

    The model name is injected by Settings from DEEPSEEK_MODEL so local testing
    can switch between quality/cost profiles such as deepseek-v4-pro and
    cheaper defaults. Final resume guardrails must not depend on model quality.
    """

    def __init__(
        self, api_key: str = "", model_name: str = "", timeout_seconds: float = 120.0
    ) -> None:
        super().__init__(api_key=api_key, model_name=model_name)
        self.timeout_seconds = timeout_seconds

    @property
    def name(self) -> str:
        return "deepseek"

    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        if not self.api_key:
            raise AIProviderError("DeepSeek API key is missing.")

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only valid JSON. Do not include markdown.",
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            **kwargs,
        }
        started = time.perf_counter()
        logger.info(
            "deepseek_request_started model=%s prompt_chars=%s extra_keys=%s",
            self.model_name,
            len(prompt),
            sorted(kwargs),
        )
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    "https://api.deepseek.com/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise AIProviderError(
                f"DeepSeek request timed out after {self.timeout_seconds:g} seconds."
            ) from exc
        except httpx.RequestError as exc:
            raise AIProviderError("DeepSeek request failed before a response.") from exc
        if response.status_code >= 400:
            try:
                payload: Any = response.json()
            except ValueError:
                payload = {}
            logger.warning(
                "deepseek_request_failed status=%s duration_ms=%s",
                response.status_code,
                round((time.perf_counter() - started) * 1000),
            )
            raise provider_http_error("DeepSeek", response.status_code, payload)
        logger.info(
            "deepseek_request_finished status=%s duration_ms=%s",
            response.status_code,
            round((time.perf_counter() - started) * 1000),
        )
        return response.json()

    async def analyze_resume(
        self, resume_text: str, job_description: str
    ) -> ResumeAnalysisResult:
        prompt = load_resume_analysis_prompt(resume_text, job_description)
        response = await self.generate(prompt)
        try:
            text = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AIProviderError(
                "DeepSeek response did not include analysis text."
            ) from exc
        logger.info("deepseek_analysis_response chars=%s", len(str(text)))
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
        response = await self.generate(prompt)
        try:
            text = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AIProviderError(
                "DeepSeek response did not include generated resume text."
            ) from exc
        if not isinstance(text, str) or not text.strip():
            raise AIProviderError("DeepSeek returned an empty generated resume.")
        logger.info("deepseek_generate_resume_response chars=%s", len(text))
        return parse_generated_resume_json(text)
