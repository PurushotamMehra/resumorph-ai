from __future__ import annotations

from typing import Any

from app.schemas.generated_resume import (
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeExperienceItem,
    ResumeLink,
    ResumeProjectItem,
    ResumeSkillGroup,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_fit import FitCandidatePool


def build_fit_candidate_pool(profile: MasterProfile) -> FitCandidatePool:
    pool = FitCandidatePool()
    for group, skills in profile.skills.items():
        if skills:
            pool.skill_groups.append(
                (
                    f"skills.{group}",
                    ResumeSkillGroup(label=group.title(), skills=skills),
                )
            )
    for index, item in enumerate(profile.certifications):
        if not item.name:
            continue
        source_id = item.id or f"certifications.{index}"
        pool.certifications.append(
            (
                source_id,
                ResumeCertificationItem(
                    name=item.name,
                    issuer=item.issuer or None,
                    date=item.issue_date or None,
                    expiry=item.expiry_date or None,
                    credential_url=item.credential_url,
                    skills=item.skills,
                ),
            )
        )
    for index, item in enumerate(profile.projects):
        if not item.name:
            continue
        source_id = item.id or f"projects.{index}"
        bullets = _project_bullets(source_id, item)
        bullet_limit = 4 if index == 0 else 3
        pool.project_bullets.extend(
            (bullet.source_ids[0] if bullet.source_ids else source_id, bullet)
            for bullet in bullets[:bullet_limit]
        )
        pool.projects.append(
            (
                source_id,
                ResumeProjectItem(
                    name=item.name,
                    technologies=item.tech_stack[:6],
                    links=_project_links(item),
                    bullets=bullets[:bullet_limit],
                ),
            )
        )
    for index, item in enumerate(profile.experience):
        if not item.role and not item.company:
            continue
        source_id = item.id or f"experience.{index}"
        bullets = _experience_bullets(source_id, item)
        entry_limit = 5 if index == 0 else 2 if "intern" in item.role.casefold() else 3
        if bullets:
            pool.experience_bullets.extend(
                (bullet.source_ids[0] if bullet.source_ids else source_id, bullet)
                for bullet in bullets[:entry_limit]
            )
        pool.experience_entries.append(
            (
                source_id,
                ResumeExperienceItem(
                    title=item.role or "Experience",
                    company=item.company or None,
                    location=item.location or None,
                    start_date=item.start_date or None,
                    end_date=item.end_date or None,
                    bullets=bullets[:entry_limit],
                ),
            )
        )
    for index, item in enumerate(profile.education):
        source_id = item.id or f"education.{index}"
        details = " | ".join(
            part
            for part in [item.degree, item.branch, item.location, item.notes]
            if part
        )
        if details:
            pool.education_details.append((source_id, details))
    for index, value in enumerate(profile.achievements):
        text = _achievement_text(value)
        if text:
            pool.achievements.append((f"achievements.{index}", text))
    return pool


def _project_bullets(source_id: str, item) -> list[ResumeBulletItem]:
    values = [*item.features, *item.impact, *item.metrics]
    if not values and item.description:
        values = [item.description]
    return [
        ResumeBulletItem(
            text=value,
            source_evidence=[value],
            source_ids=[f"{source_id}.candidate.{index}"],
            confidence=1.0,
        )
        for index, value in enumerate(values)
        if value
    ]


def _experience_bullets(source_id: str, item) -> list[ResumeBulletItem]:
    values = [*item.achievements, *item.responsibilities]
    if not values and item.summary:
        values = [item.summary]
    return [
        ResumeBulletItem(
            text=value,
            source_evidence=[value],
            source_ids=[f"{source_id}.candidate.{index}"],
            confidence=1.0,
        )
        for index, value in enumerate(values)
        if value
    ]


def _project_links(item) -> list[ResumeLink]:
    links = []
    if item.github_url:
        links.append(ResumeLink(label="GitHub", url=item.github_url))
    if item.live_url:
        links.append(ResumeLink(label="Live", url=item.live_url))
    if item.demo_url:
        links.append(ResumeLink(label="Demo", url=item.demo_url))
    return links


def _achievement_text(value: str | dict[str, Any]) -> str:
    if isinstance(value, str):
        return value
    parts = [
        str(value.get(key) or "")
        for key in ["title", "description", "metric", "metrics", "impact"]
    ]
    return " ".join(part for part in parts if part).strip()
