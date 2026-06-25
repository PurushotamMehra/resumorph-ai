from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVER_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = SERVER_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "Resume AI Server"
    database_url: str = Field(default="sqlite:///./resume_ai.db", alias="DATABASE_URL")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_model: str = Field(default="deepseek-v4-flash", alias="DEEPSEEK_MODEL")
    deepseek_timeout_seconds: float = Field(
        default=120.0, alias="DEEPSEEK_TIMEOUT_SECONDS"
    )
    deepseek_v4_pro_timeout_seconds: float = Field(
        default=180.0, alias="DEEPSEEK_V4_PRO_TIMEOUT_SECONDS"
    )
    resume_ai_provider: str = Field(default="mock", alias="RESUME_AI_PROVIDER")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    resume_versions_dir: Path = Field(
        default=SERVER_DIR / "data" / "resume_versions",
        alias="RESUME_VERSIONS_DIR",
    )
    resume_templates_dir: Path = Field(
        default=SERVER_DIR / "data" / "resume_templates",
        alias="RESUME_TEMPLATES_DIR",
    )
    master_profile_dir: Path = Field(
        default=SERVER_DIR / "data" / "master_profile",
        alias="MASTER_PROFILE_DIR",
    )
    job_targets_dir: Path = Field(
        default=SERVER_DIR / "data" / "job_targets",
        alias="JOB_TARGETS_DIR",
    )
    cors_origins: list[str] = ["http://127.0.0.1:5173", "http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
