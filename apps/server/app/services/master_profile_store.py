import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.core.config import get_settings
from app.schemas.master_profile import MasterProfile, ProfileCertificationItem


class MasterProfileError(ValueError):
    pass


class MasterProfileStore:
    def __init__(self, storage_dir: Path | None = None) -> None:
        settings = get_settings()
        self.storage_dir = storage_dir or settings.master_profile_dir
        self.profile_path = self.storage_dir / "master_profile.json"

    def load_profile(self) -> MasterProfile:
        if not self.profile_path.exists():
            return self.save_profile(default_master_profile())
        try:
            payload = json.loads(self.profile_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MasterProfileError("Master Profile JSON is invalid.") from exc
        return validate_master_profile(payload)

    def save_profile(self, profile: MasterProfile | dict[str, Any]) -> MasterProfile:
        validated = validate_master_profile(profile)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.profile_path.write_text(
            json.dumps(
                validated.model_dump(mode="json"),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return validated


def default_master_profile() -> MasterProfile:
    return MasterProfile()


def validate_master_profile(profile: MasterProfile | dict[str, Any]) -> MasterProfile:
    try:
        return (
            profile
            if isinstance(profile, MasterProfile)
            else MasterProfile.model_validate(profile)
        )
    except ValidationError as exc:
        raise MasterProfileError(str(exc)) from exc


def master_profile_to_source_text(profile: MasterProfile) -> str:
    lines = [
        "MASTER PROFILE SOURCE FACTS",
        "Use only these user-provided facts. Source ids are shown in brackets.",
    ]
    personal = profile.personal
    if any([personal.name, personal.email, personal.phone, personal.location]):
        lines.append(
            "[personal] "
            f"Name: {personal.name or ''}; Email: {personal.email or ''}; "
            f"Phone: {personal.phone or ''}; Location: {personal.location or ''}"
        )
    for index, link in enumerate(personal.links):
        if isinstance(link, str):
            lines.append(f"[personal.links.{index}] {link}")
        elif link.label or link.url:
            lines.append(f"[personal.links.{index}] {link.label}: {link.url or ''}")

    if profile.summary:
        lines.append(f"[summary] {profile.summary}")

    for group, skills in profile.skills.items():
        if skills:
            lines.append(f"[skills.{group}] {', '.join(skills)}")

    for index, item in enumerate(profile.experience):
        source_id = item.id or f"experience.{index}"
        heading = " | ".join(
            part
            for part in [
                item.role,
                item.company,
                item.location,
                _date_range(item.start_date, item.end_date),
            ]
            if part
        )
        if heading:
            lines.append(f"[{source_id}] {heading}")
        if item.domain:
            lines.append(f"[{source_id}.domain] {item.domain}")
        if item.summary:
            lines.append(f"[{source_id}.summary] {item.summary}")
        for bullet_index, responsibility in enumerate(item.responsibilities):
            lines.append(
                f"- [{source_id}.responsibilities.{bullet_index}] {responsibility}"
            )
        for bullet_index, achievement in enumerate(item.achievements):
            lines.append(f"- [{source_id}.achievements.{bullet_index}] {achievement}")
        if item.tools:
            lines.append(f"[{source_id}.tools] {', '.join(item.tools)}")
        if item.notes:
            lines.append(f"[{source_id}.notes] {item.notes}")

    for index, item in enumerate(profile.projects):
        source_id = item.id or f"projects.{index}"
        heading = " | ".join(part for part in [item.name, item.type] if part)
        if heading:
            lines.append(f"[{source_id}] {heading}")
        if item.description:
            lines.append(f"[{source_id}.description] {item.description}")
        if item.role:
            lines.append(f"[{source_id}.role] {item.role}")
        if item.github_url:
            lines.append(f"[{source_id}.github_url] {item.github_url}")
        if item.live_url:
            lines.append(f"[{source_id}.live_url] {item.live_url}")
        if item.demo_url:
            lines.append(f"[{source_id}.demo_url] {item.demo_url}")
        for field_name in [
            "tech_stack",
            "features",
            "impact",
            "ai_concepts",
            "backend_concepts",
            "mobile_concepts",
            "metrics",
        ]:
            values = getattr(item, field_name)
            for value_index, value in enumerate(values):
                source_ref = f"[{source_id}.{field_name}.{value_index}] {value}"
                if field_name in {"features", "impact", "metrics"}:
                    source_ref = f"- {source_ref}"
                lines.append(source_ref)
        if item.notes:
            lines.append(f"[{source_id}.notes] {item.notes}")

    for index, item in enumerate(profile.education):
        source_id = item.id or f"education.{index}"
        details = " | ".join(
            part
            for part in [
                item.institution,
                item.degree,
                item.branch,
                item.location,
                _date_range(item.start_date, item.end_date),
            ]
            if part
        )
        if details:
            lines.append(f"[{source_id}] {details}")
        if item.notes:
            lines.append(f"[{source_id}.notes] {item.notes}")

    _append_certifications(lines, profile.certifications)
    _append_list(lines, "achievements", profile.achievements)
    _append_list(lines, "extra_notes", profile.extra_notes)
    _append_list(lines, "career_notes", profile.career_notes)
    _append_list(lines, "target_roles", profile.target_roles)
    _append_list(lines, "resume_targets", profile.resume_targets)
    return "\n".join(lines)


def _date_range(start_date: str, end_date: str) -> str:
    if start_date and end_date:
        return f"{start_date}-{end_date}"
    return start_date or end_date


def _append_list(lines: list[str], section: str, values: list[Any]) -> None:
    for index, value in enumerate(values):
        if isinstance(value, str):
            rendered = value
        else:
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if rendered:
            lines.append(f"[{section}.{index}] {rendered}")


def _append_certifications(
    lines: list[str], certifications: list[ProfileCertificationItem]
) -> None:
    for index, certification in enumerate(certifications):
        if not certification.name:
            continue
        source_id = certification.id or f"certifications.{index}"
        details = " | ".join(
            part
            for part in [
                certification.name,
                certification.issuer,
                certification.issue_date,
                (
                    f"Expires {certification.expiry_date}"
                    if certification.expiry_date
                    else ""
                ),
            ]
            if part
        )
        lines.append(f"[{source_id}] {details}")
        if certification.credential_url:
            lines.append(f"[{source_id}.credential_url] {certification.credential_url}")
        if certification.skills:
            lines.append(f"[{source_id}.skills] {', '.join(certification.skills)}")
        if certification.notes:
            lines.append(f"[{source_id}.notes] {certification.notes}")
