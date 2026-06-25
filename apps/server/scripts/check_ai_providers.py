import argparse
import asyncio
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.ai.base import AIProviderError  # noqa: E402
from app.ai.deepseek import DeepSeekProvider  # noqa: E402
from app.ai.gemini import GeminiProvider  # noqa: E402
from app.ai.mock import MockProvider  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.schemas.analysis import ResumeAnalysisResult  # noqa: E402

SAMPLE_RESUME = """
Backend Engineer
- Built Python FastAPI services for internal tools.
- Improved API reliability for support workflows.
""".strip()

SAMPLE_JD = """
Backend Engineer role using Python, FastAPI, SQL, cloud services, APIs,
reliability, and distributed systems.
""".strip()


@dataclass(frozen=True)
class ProviderCheck:
    name: str
    model_name: str
    has_key: bool


def build_providers(selected: set[str]):
    settings = get_settings()
    providers = {
        "mock": (MockProvider(), ProviderCheck("mock", "mock", True)),
        "gemini": (
            GeminiProvider(settings.gemini_api_key, settings.gemini_model),
            ProviderCheck(
                "gemini", settings.gemini_model, bool(settings.gemini_api_key)
            ),
        ),
        "deepseek": (
            DeepSeekProvider(settings.deepseek_api_key, settings.deepseek_model),
            ProviderCheck(
                "deepseek", settings.deepseek_model, bool(settings.deepseek_api_key)
            ),
        ),
    }
    return {name: value for name, value in providers.items() if name in selected}


async def check_provider(provider, metadata: ProviderCheck) -> bool:
    print(f"\nprovider={metadata.name}")
    print(f"model={metadata.model_name}")
    if not metadata.has_key:
        print("status=skipped")
        print("reason=missing API key")
        return True

    started = time.perf_counter()
    try:
        result = await provider.analyze_resume(SAMPLE_RESUME, SAMPLE_JD)
        ResumeAnalysisResult.model_validate(result)
    except (AIProviderError, ValidationError, TimeoutError) as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        print("status=failed")
        print(f"latency_ms={elapsed_ms}")
        print("schema_valid=false")
        print(f"error={exc}")
        return False

    elapsed_ms = round((time.perf_counter() - started) * 1000)
    print("status=success")
    print(f"latency_ms={elapsed_ms}")
    print("schema_valid=true")
    print(f"overall_score={result.overall_score}")
    print(f"matched_keywords={len(result.matched_keywords)}")
    print(f"missing_keywords={len(result.missing_keywords)}")
    print(f"rewritten_bullets={len(result.rewritten_bullets)}")
    print(f"profile_gaps={len(result.profile_gaps)}")
    print(f"next_actions={len(result.next_actions)}")
    return True


async def main() -> int:
    parser = argparse.ArgumentParser(description="Safely check resume AI providers.")
    parser.add_argument(
        "--provider",
        choices=["all", "mock", "gemini", "deepseek"],
        default="all",
    )
    args = parser.parse_args()

    selected = (
        {"mock", "gemini", "deepseek"} if args.provider == "all" else {args.provider}
    )
    results = []
    for provider, metadata in build_providers(selected).values():
        results.append(await check_provider(provider, metadata))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
