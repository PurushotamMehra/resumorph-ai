import logging

from app.ai.base import BaseAIProvider
from app.ai.deepseek import DeepSeekProvider
from app.ai.gemini import GeminiProvider
from app.ai.mock import MockProvider
from app.core.config import get_settings

logger = logging.getLogger(__name__)


class AIService:
    def __init__(self) -> None:
        settings = get_settings()
        self.providers: dict[str, BaseAIProvider] = {
            "mock": MockProvider(),
            "gemini": GeminiProvider(
                api_key=settings.gemini_api_key,
                model_name=settings.gemini_model,
            ),
            "deepseek": DeepSeekProvider(
                api_key=settings.deepseek_api_key,
                model_name=settings.deepseek_model,
                timeout_seconds=settings.deepseek_timeout_seconds,
            ),
            "deepseek_v4_flash": DeepSeekProvider(
                api_key=settings.deepseek_api_key,
                model_name="deepseek-v4-flash",
                timeout_seconds=settings.deepseek_timeout_seconds,
            ),
            "deepseek_v4_pro": DeepSeekProvider(
                api_key=settings.deepseek_api_key,
                model_name="deepseek-v4-pro",
                timeout_seconds=settings.deepseek_v4_pro_timeout_seconds,
            ),
        }
        self.default_provider = settings.resume_ai_provider

    def get_provider(self, provider_name: str | None = None) -> BaseAIProvider:
        selected = provider_name or self.default_provider
        logger.info(
            "ai_provider_select requested=%s default=%s",
            provider_name,
            self.default_provider,
        )
        provider = self.providers.get(selected)
        if provider is None:
            available = ", ".join(sorted(self.providers))
            logger.warning(
                "ai_provider_unknown selected=%s available=%s", selected, available
            )
            raise ValueError(
                f"Unknown AI provider '{selected}'. Available: {available}"
            )
        if provider.name == "gemini" and not provider.api_key:
            logger.warning(
                "ai_provider_fallback provider=gemini reason=missing_api_key"
            )
            return self.providers["mock"]
        if provider.name == "deepseek" and not provider.api_key:
            logger.warning(
                "ai_provider_fallback provider=deepseek reason=missing_api_key"
            )
            return self.providers["mock"]
        logger.info(
            "ai_provider_selected provider=%s model=%s",
            provider.name,
            provider.model_name or "",
        )
        return provider
