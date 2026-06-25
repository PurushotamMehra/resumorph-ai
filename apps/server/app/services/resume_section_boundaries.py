from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re

from app.schemas.generated_resume import StructuredResume
from app.schemas.master_profile import MasterProfile


@dataclass(frozen=True)
class SectionBoundaryRemoval:
    section_type: str
    section_label: str
    bullet_text: str
    source_ids: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass(frozen=True)
class SectionBoundaryResult:
    resume: StructuredResume
    removed_bullets: list[SectionBoundaryRemoval] = field(default_factory=list)


def apply_section_evidence_boundaries(
    resume: StructuredResume, *, profile: MasterProfile | None = None
) -> SectionBoundaryResult:
    cleaned = resume.model_copy(deep=True)
    removed: list[SectionBoundaryRemoval] = []
    profile_experience = _profile_experience_ids(profile)
    profile_projects = _profile_project_ids(profile)

    for index, item in enumerate(cleaned.experience):
        section_id = _profile_experience_id(
            item.title, item.company, profile_experience
        )
        if not section_id:
            section_id = _dominant_source_id(
                [sid for bullet in item.bullets for sid in bullet.source_ids], "exp"
            )
        kept = []
        for bullet in item.bullets:
            source_ids = _source_entity_ids(bullet.source_ids, "exp")
            if section_id and source_ids and section_id not in source_ids:
                removed.append(
                    SectionBoundaryRemoval(
                        section_type="experience",
                        section_label=" | ".join(
                            part for part in [item.title, item.company or ""] if part
                        ),
                        bullet_text=bullet.text,
                        source_ids=list(bullet.source_ids),
                        reason=f"source_ids do not match experience parent {section_id}",
                    )
                )
                continue
            kept.append(bullet)
        item.bullets = kept

    for project in cleaned.projects:
        section_id = _profile_project_id(project.name, profile_projects)
        if not section_id:
            section_id = _dominant_source_id(
                [sid for bullet in project.bullets for sid in bullet.source_ids],
                "project",
            )
        kept = []
        for bullet in project.bullets:
            source_ids = _source_entity_ids(bullet.source_ids, "project")
            if section_id and source_ids and section_id not in source_ids:
                removed.append(
                    SectionBoundaryRemoval(
                        section_type="project",
                        section_label=project.name,
                        bullet_text=bullet.text,
                        source_ids=list(bullet.source_ids),
                        reason=f"source_ids do not match project parent {section_id}",
                    )
                )
                continue
            kept.append(bullet)
        project.bullets = kept

    return SectionBoundaryResult(resume=cleaned, removed_bullets=removed)


def section_boundary_issues(
    resume: StructuredResume, *, profile: MasterProfile | None = None
) -> list[SectionBoundaryRemoval]:
    return apply_section_evidence_boundaries(resume, profile=profile).removed_bullets


def _profile_experience_ids(
    profile: MasterProfile | None,
) -> dict[tuple[str, str], str]:
    if not profile:
        return {}
    return {
        (_norm(item.role), _norm(item.company)): str(item.id or f"experience.{index}")
        for index, item in enumerate(profile.experience)
    }


def _profile_project_ids(profile: MasterProfile | None) -> dict[str, str]:
    if not profile:
        return {}
    return {
        _norm(item.name): str(item.id or f"projects.{index}")
        for index, item in enumerate(profile.projects)
    }


def _profile_experience_id(
    title: str, company: str | None, profile_ids: dict[tuple[str, str], str]
) -> str:
    return profile_ids.get((_norm(title), _norm(company or "")), "")


def _profile_project_id(name: str, profile_ids: dict[str, str]) -> str:
    return profile_ids.get(_norm(name), "")


def _dominant_source_id(source_ids: list[str], prefix: str) -> str:
    ids = [
        entity_id
        for source_id in source_ids
        if (entity_id := _entity_id_from_source_id(source_id))
        and entity_id.startswith(prefix)
    ]
    if not ids:
        return ""
    return Counter(ids).most_common(1)[0][0]


def _source_entity_ids(source_ids: list[str], prefix: str) -> set[str]:
    return {
        entity_id
        for source_id in source_ids
        if (entity_id := _entity_id_from_source_id(source_id))
        and entity_id.startswith(prefix)
    }


def _entity_id_from_source_id(source_id: str | None) -> str | None:
    if not source_id:
        return None
    match = re.match(
        r"((?:project|projects|exp|experience)[a-z0-9_-]*)", source_id.casefold()
    )
    if not match:
        return None
    value = match.group(1)
    if value.startswith("projects."):
        return value.replace("projects.", "project_", 1)
    if value.startswith("experience."):
        return value.replace("experience.", "exp_", 1)
    return value


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).casefold()).strip()
