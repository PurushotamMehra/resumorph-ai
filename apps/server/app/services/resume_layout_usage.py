from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from app.schemas.generated_resume import StructuredResume
from app.services.resume_markdown_renderer import render_resume_markdown

ContentFullness = Literal["too_sparse", "balanced", "too_dense"]


@dataclass(frozen=True)
class ResumeLayoutUsageConfig:
    chars_per_line: int = 94
    target_min_lines: int = 54
    target_max_lines: int = 64
    resume_header_overhead: int = 4
    section_heading_overhead: int = 1
    section_spacing_penalty: int = 3
    bullet_marker_chars: int = 3
    bullet_continuation_penalty: int = 0
    min_bullet_lines: int = 2
    item_spacing_penalty: int = 1


@dataclass(frozen=True)
class ResumeLayoutUsageReport:
    page_count_estimate: int
    usage_ratio: float
    content_fullness: ContentFullness
    estimated_total_lines: int
    target_min_lines: int
    target_max_lines: int
    estimated_remaining_lines: int
    section_line_counts: dict[str, int]
    notes: list[str] = field(default_factory=list)

    def model_dump(self) -> dict:
        return {
            "page_count_estimate": self.page_count_estimate,
            "usage_ratio": self.usage_ratio,
            "content_fullness": self.content_fullness,
            "estimated_total_lines": self.estimated_total_lines,
            "target_min_lines": self.target_min_lines,
            "target_max_lines": self.target_max_lines,
            "estimated_remaining_lines": self.estimated_remaining_lines,
            "section_line_counts": dict(self.section_line_counts),
            "notes": list(self.notes),
        }


def estimate_resume_layout_usage(
    resume: StructuredResume,
    rendered_text: str | None = None,
    config: ResumeLayoutUsageConfig | None = None,
) -> ResumeLayoutUsageReport:
    cfg = config or ResumeLayoutUsageConfig()
    notes: list[str] = []
    markdown = (
        rendered_text if rendered_text is not None else render_resume_markdown(resume)
    )
    section_counts = {
        "summary": _summary_lines(resume, cfg),
        "skills": _skills_lines(resume, cfg),
        "experience": _experience_lines(resume, cfg),
        "projects": _project_lines(resume, cfg),
        "education": _education_lines(resume, cfg),
        "certifications": _certification_lines(resume, cfg),
    }
    if resume.extra_sections:
        section_counts["extra_sections"] = _extra_section_lines(resume, cfg)

    visible_sections = sum(1 for value in section_counts.values() if value > 0)
    estimated_total = (
        cfg.resume_header_overhead
        + sum(section_counts.values())
        + max(0, visible_sections - 1) * cfg.section_spacing_penalty
    )
    markdown_line_floor = _markdown_line_floor(markdown)
    if markdown_line_floor > estimated_total:
        notes.append(
            "Markdown line count exceeded structured estimate; using markdown floor."
        )
        estimated_total = markdown_line_floor

    if estimated_total < cfg.target_min_lines:
        fullness: ContentFullness = "too_sparse"
    elif estimated_total > cfg.target_max_lines:
        fullness = "too_dense"
    else:
        fullness = "balanced"

    page_count = max(1, math.ceil(estimated_total / cfg.target_max_lines))
    remaining = max(0, cfg.target_min_lines - estimated_total)
    return ResumeLayoutUsageReport(
        page_count_estimate=page_count,
        usage_ratio=round(min(1.25, estimated_total / cfg.target_max_lines), 2),
        content_fullness=fullness,
        estimated_total_lines=estimated_total,
        target_min_lines=cfg.target_min_lines,
        target_max_lines=cfg.target_max_lines,
        estimated_remaining_lines=remaining,
        section_line_counts=section_counts,
        notes=notes,
    )


def _summary_lines(resume: StructuredResume, cfg: ResumeLayoutUsageConfig) -> int:
    if not resume.summary:
        return 0
    return cfg.section_heading_overhead + _wrap_lines(resume.summary, cfg)


def _skills_lines(resume: StructuredResume, cfg: ResumeLayoutUsageConfig) -> int:
    groups = [group for group in resume.skills if group.skills]
    if not groups:
        return 0
    return cfg.section_heading_overhead + sum(
        _wrap_lines(f"{group.label}: {', '.join(group.skills)}", cfg)
        for group in groups
    )


def _experience_lines(resume: StructuredResume, cfg: ResumeLayoutUsageConfig) -> int:
    if not resume.experience:
        return 0
    lines = cfg.section_heading_overhead
    for item in resume.experience:
        heading = " ".join(
            part
            for part in [
                item.title,
                item.company or "",
                item.location or "",
                item.start_date or "",
                item.end_date or "",
            ]
            if part
        )
        lines += max(1, _wrap_lines(heading, cfg))
        lines += sum(_bullet_lines(bullet.text, cfg) for bullet in item.bullets)
        lines += cfg.item_spacing_penalty
    return lines


def _project_lines(resume: StructuredResume, cfg: ResumeLayoutUsageConfig) -> int:
    if not resume.projects:
        return 0
    lines = cfg.section_heading_overhead
    for item in resume.projects:
        heading = " ".join(
            part
            for part in [
                item.name,
                item.project_type or "",
                ", ".join(item.technologies),
                item.start_date or "",
                item.end_date or "",
            ]
            if part
        )
        lines += max(1, _wrap_lines(heading, cfg))
        lines += sum(_bullet_lines(bullet.text, cfg) for bullet in item.bullets)
        lines += cfg.item_spacing_penalty
    return lines


def _education_lines(resume: StructuredResume, cfg: ResumeLayoutUsageConfig) -> int:
    if not resume.education:
        return 0
    lines = cfg.section_heading_overhead
    for item in resume.education:
        heading = " ".join(
            part
            for part in [
                item.institution,
                item.degree or "",
                item.location or "",
                item.graduation_date or "",
            ]
            if part
        )
        lines += max(1, _wrap_lines(heading, cfg))
        lines += sum(_bullet_lines(detail, cfg) for detail in item.details)
    return lines


def _certification_lines(resume: StructuredResume, cfg: ResumeLayoutUsageConfig) -> int:
    if not resume.certifications:
        return 0
    return cfg.section_heading_overhead + sum(
        _bullet_lines(
            " | ".join(
                part
                for part in [
                    item.name,
                    item.issuer or "",
                    item.date or "",
                    ", ".join(item.skills),
                ]
                if part
            ),
            cfg,
        )
        for item in resume.certifications
    )


def _extra_section_lines(resume: StructuredResume, cfg: ResumeLayoutUsageConfig) -> int:
    lines = 0
    for section in resume.extra_sections:
        if not section.items:
            continue
        lines += cfg.section_heading_overhead
        lines += sum(_bullet_lines(item, cfg) for item in section.items)
    return lines


def _bullet_lines(text: str, cfg: ResumeLayoutUsageConfig) -> int:
    wrapped = _wrap_lines(text, cfg, extra_chars=cfg.bullet_marker_chars)
    return (
        max(cfg.min_bullet_lines, wrapped)
        + max(0, wrapped - 1) * cfg.bullet_continuation_penalty
    )


def _wrap_lines(text: str, cfg: ResumeLayoutUsageConfig, extra_chars: int = 0) -> int:
    stripped = " ".join(text.split())
    if not stripped:
        return 0
    return max(1, math.ceil((len(stripped) + extra_chars) / cfg.chars_per_line))


def _markdown_line_floor(markdown: str) -> int:
    visible = [line for line in markdown.splitlines() if line.strip()]
    return max(0, len(visible))
