import json
import logging
from pathlib import Path

from pydantic import ValidationError

from app.core.config import get_settings
from app.schemas.generated_resume import GeneratedResumeVersion, ResumeVersionSummary

logger = logging.getLogger(__name__)


class ResumeVersionStore:
    def __init__(self, storage_dir: Path | None = None) -> None:
        settings = get_settings()
        self.storage_dir = storage_dir or settings.resume_versions_dir

    def save_resume_version(
        self, version: GeneratedResumeVersion
    ) -> GeneratedResumeVersion:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        path = self._path_for(version.id)
        path.write_text(
            version.model_dump_json(indent=2),
            encoding="utf-8",
        )
        logger.info(
            "resume_version_saved version_id=%s path=%s bytes=%s",
            version.id,
            path,
            path.stat().st_size,
        )
        return version

    def list_resume_versions(self) -> list[ResumeVersionSummary]:
        if not self.storage_dir.exists():
            logger.info(
                "resume_versions_storage_missing storage_dir=%s", self.storage_dir
            )
            return []

        versions: list[GeneratedResumeVersion] = []
        for path in self.storage_dir.glob("*.json"):
            if not path.is_file():
                continue
            try:
                versions.append(self.get_resume_version(path.stem))
            except FileNotFoundError:
                logger.warning("resume_version_skipped_invalid path=%s", path)
                continue
        versions.sort(key=lambda version: version.created_at, reverse=True)
        return [
            ResumeVersionSummary(
                id=version.id,
                title=version.title,
                source_filename=version.source_filename,
                source=version.source,
                target_role=version.target_role,
                provider=version.provider,
                model=version.model,
                generation_fingerprint=version.generation_fingerprint,
                generation_pipeline_version=version.generation_pipeline_version,
                created_at=version.created_at,
                ats_score=version.ats_score,
                analysis_summary=version.analysis_summary,
                warnings=version.warnings,
                target_page_count=version.target_page_count,
                page_limit_mode=version.page_limit_mode,
                content_density=version.content_density,
                layout_density=version.layout_density,
                rewrite_strategy=version.rewrite_strategy,
                formatting_source=version.formatting_source,
                template_id=version.template_id,
                template_name=version.template_name,
                latex_template_id=version.latex_template_id,
                template_type=version.template_type,
                length_warnings=version.length_warnings,
                actual_rendered_page_count=version.actual_rendered_page_count,
                density_status=version.density_status,
                fit_decisions=version.fit_decisions,
                layout_diagnostics=version.layout_diagnostics,
            )
            for version in versions
        ]

    def get_resume_version(self, version_id: str) -> GeneratedResumeVersion:
        path = self._path_for(version_id)
        if not path.exists():
            logger.warning(
                "resume_version_not_found version_id=%s path=%s", version_id, path
            )
            raise FileNotFoundError("Resume version was not found.")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            version = GeneratedResumeVersion.model_validate(payload)
            logger.info("resume_version_read version_id=%s path=%s", version_id, path)
            return version
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning(
                "resume_version_invalid version_id=%s path=%s", version_id, path
            )
            raise FileNotFoundError(
                "Resume version is invalid or uses an obsolete schema."
            ) from exc

    def delete_resume_version(self, version_id: str) -> None:
        path = self._path_for(version_id)
        if not path.exists():
            logger.warning("resume_version_delete_not_found version_id=%s", version_id)
            raise FileNotFoundError("Resume version was not found.")
        path.unlink()
        logger.info("resume_version_deleted version_id=%s path=%s", version_id, path)

    def _path_for(self, version_id: str) -> Path:
        safe_id = "".join(char for char in version_id if char.isalnum() or char == "-")
        if not safe_id:
            raise FileNotFoundError("Resume version was not found.")
        return self.storage_dir / f"{safe_id}.json"
