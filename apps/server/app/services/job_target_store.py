import json
from pathlib import Path

from pydantic import ValidationError

from app.core.config import get_settings
from app.schemas.job_target import JobTarget


class JobTargetStoreError(ValueError):
    pass


class JobTargetStore:
    def __init__(self, storage_dir: Path | None = None) -> None:
        settings = get_settings()
        self.storage_dir = storage_dir or settings.job_targets_dir

    def save_target(self, target: JobTarget) -> JobTarget:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._path_for(target.id).write_text(
            target.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return target

    def get_target(self, target_id: str) -> JobTarget:
        path = self._path_for(target_id)
        if not path.exists():
            raise FileNotFoundError("Job target was not found.")
        try:
            return JobTarget.model_validate(
                json.loads(path.read_text(encoding="utf-8"))
            )
        except (json.JSONDecodeError, ValidationError) as exc:
            raise JobTargetStoreError("Job target JSON is invalid.") from exc

    def _path_for(self, target_id: str) -> Path:
        safe_id = "".join(char for char in target_id if char.isalnum() or char == "-")
        if not safe_id:
            raise FileNotFoundError("Job target was not found.")
        return self.storage_dir / f"{safe_id}.json"
