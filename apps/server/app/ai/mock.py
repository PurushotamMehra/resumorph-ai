import re
from collections import Counter
from typing import Any

from app.ai.base import BaseAIProvider
from app.schemas.analysis import ResumeAnalysisResult
from app.schemas.generated_resume import (
    GeneratedResumeResult,
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeContact,
    ResumeEducationItem,
    ResumeExperienceItem,
    ResumeGenerationOptions,
    ResumeLink,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)

STOP_WORDS = {
    "and",
    "are",
    "for",
    "from",
    "that",
    "the",
    "this",
    "with",
    "you",
    "your",
}


class MockProvider(BaseAIProvider):
    @property
    def name(self) -> str:
        return "mock"

    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        return {"provider": self.name, "prompt": prompt, "metadata": kwargs}

    async def analyze_resume(
        self, resume_text: str, job_description: str
    ) -> ResumeAnalysisResult:
        resume_keywords = set(_keywords(resume_text))
        jd_keywords = _keywords(job_description)
        jd_unique = list(dict.fromkeys(jd_keywords))

        matched = [keyword for keyword in jd_unique if keyword in resume_keywords][:12]
        missing = [keyword for keyword in jd_unique if keyword not in resume_keywords][
            :12
        ]
        score = round((len(matched) / max(len(jd_unique), 1)) * 100, 1)
        weak_bullets = _weak_bullets(resume_text)

        return ResumeAnalysisResult(
            overall_score=score,
            summary=(
                f"Mock analysis found {len(matched)} matched JD keywords and "
                f"{len(missing)} likely gaps. Add evidence and metrics before using "
                "any generated rewrite."
            ),
            matched_keywords=matched,
            missing_keywords=missing,
            weak_bullets=weak_bullets,
            rewritten_bullets=[_rewrite_bullet(bullet) for bullet in weak_bullets],
            profile_gaps=[
                f"Add truthful evidence for '{keyword}'." for keyword in missing[:5]
            ],
            ats_notes=[
                "Use exact JD terminology only where it matches real experience.",
                "Avoid keyword stuffing or hidden text.",
            ],
            next_actions=[
                "Confirm which missing keywords reflect real experience.",
                "Add metrics for high-impact bullets where available.",
                "Prioritize the top JD skills in the summary and recent experience.",
            ],
        )

    async def generate_resume(
        self,
        resume_text: str,
        job_description: str,
        analysis: ResumeAnalysisResult | None = None,
        options: ResumeGenerationOptions | None = None,
    ) -> GeneratedResumeResult:
        analysis = analysis or await self.analyze_resume(resume_text, job_description)
        options = options or ResumeGenerationOptions()
        matched = ", ".join(analysis.matched_keywords[:8]) or "relevant role keywords"
        source_bullets = _source_bullets(resume_text)
        source_projects = _source_projects(resume_text)
        source_certifications = _source_certifications(resume_text)
        retained_bullets = source_bullets[:2]
        if options.target_page_count == 1 and options.page_limit_mode == "strict":
            retained_bullets = source_bullets[:1]
        missing_note = ""
        if analysis.missing_keywords:
            missing_note = (
                "\n\n> Review before use: add only truthful evidence for "
                f"{', '.join(analysis.missing_keywords[:5])}."
            )

        detail_line = (
            "This compact draft prioritizes the most relevant evidence for a strict one-page resume."
            if options.target_page_count == 1 and options.page_limit_mode == "strict"
            else "This fuller draft may include additional relevant evidence while staying ATS-friendly."
        )

        markdown = f"""# [Your Name]

[City, State] | [email@example.com] | [phone] | [LinkedIn/GitHub]

## Summary

ATS-friendly resume draft aligned to the target role using confirmed resume details and JD keywords including {matched}. {detail_line}

## Skills

- Confirmed strengths from source resume and job description: {matched}
- Tools, languages, and platforms: preserve only tools already present in the original resume
- Metrics: use source-provided numbers only; otherwise use scope and technical context

## Experience

### [Most Recent Role] | [Company] | [Dates]

{_markdown_bullets(retained_bullets)}

## Projects

### [Relevant Project From Original Resume]

- Preserve source-supported project scope and technical context without adding unsupported metrics.

## Education

- [Use education exactly as listed in the original resume]

## Certifications

- [Include only certifications present in the original resume]{missing_note}
"""
        structured_bullets = [
            ResumeBulletItem(
                text=_mock_bullet_text(bullet),
                source_evidence=[bullet],
                source_ids=_source_ids(bullet),
                confidence=0.9,
                needs_user_metric=not bool(re.search(r"\d|%|\$", bullet)),
            )
            for bullet in retained_bullets
        ] or [
            ResumeBulletItem(
                text=(
                    "Preserved source-supported resume evidence with technical scope and context."
                ),
                source_evidence=[],
                confidence=0.2,
                needs_user_metric=True,
            )
        ]
        structured_resume = StructuredResume(
            contact=ResumeContact(
                name="[Your Name]",
                email="[email@example.com]",
                phone="[phone]",
                location="[City, State]",
            ),
            summary=(
                "Backend engineer aligned to the target role using confirmed "
                f"resume evidence and JD keywords including {matched}."
            ),
            skills=[
                ResumeSkillGroup(
                    label="Relevant Skills",
                    skills=analysis.matched_keywords[:8]
                    or ["Python", "FastAPI", "SQL"],
                )
            ],
            experience=[
                ResumeExperienceItem(
                    title="[Most Recent Role]",
                    company="[Company]",
                    start_date="[Dates]",
                    bullets=structured_bullets,
                )
            ],
            projects=[
                source_projects[0]
                if source_projects
                else ResumeProjectItem(
                    name="[Relevant Project From Original Resume]",
                    bullets=[
                        ResumeBulletItem(
                            text=(
                                "Preserve source-supported project scope and technical context without adding unsupported metrics."
                            ),
                            source_evidence=[],
                            confidence=0.2,
                            needs_user_metric=True,
                        )
                    ],
                )
            ],
            education=[
                ResumeEducationItem(
                    institution="[Use education exactly as listed in the original resume]"
                )
            ],
            certifications=source_certifications
            or [
                ResumeCertificationItem(
                    name="[Include only certifications present in the original resume]"
                )
            ],
        )
        length_warnings = []
        if options.target_page_count == 1 and options.page_limit_mode == "strict":
            length_warnings.append(
                "Mock one-page strict mode omitted lower-priority details before rewriting retained bullets."
            )
        return GeneratedResumeResult(
            generated_resume_markdown=markdown.strip(),
            structured_resume=structured_resume,
            warnings=[
                "Mock draft uses placeholders where the source resume lacks exact details."
            ],
            length_warnings=length_warnings,
        )


def _keywords(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{2,}", text.lower())
    counts = Counter(word for word in words if word not in STOP_WORDS)
    return [word for word, _ in counts.most_common(40)]


def _weak_bullets(resume_text: str) -> list[str]:
    candidates = _source_bullets(resume_text)
    weak = [
        bullet
        for bullet in candidates
        if not re.search(
            r"\d|%|\$|users|requests|tickets|latency|revenue", bullet, re.I
        )
    ]
    if weak:
        return weak[:3]
    return candidates[:2] or [
        "Improve the strongest relevant resume bullet with measurable impact."
    ]


def _rewrite_bullet(bullet: str) -> str:
    cleaned = bullet.rstrip(".")
    return (
        f"Strengthened {cleaned} with clearer scope, technical context, "
        "and outcome-oriented wording."
    )


def _source_bullets(resume_text: str) -> list[str]:
    return [
        line.strip(" -*\t")
        for line in resume_text.splitlines()
        if line.strip().startswith(("-", "*", "•"))
    ]


def _mock_bullet_text(source_bullet: str) -> str:
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", source_bullet.rstrip("."))
    if re.search(r"\d|%|\$", cleaned):
        return f"{cleaned}."
    return f"{cleaned} with clear technical scope and delivery context."


def _source_ids(source_bullet: str) -> list[str]:
    return re.findall(r"\[([a-zA-Z0-9_.-]+)\]", source_bullet)


def _source_projects(resume_text: str) -> list[ResumeProjectItem]:
    projects: dict[str, dict[str, Any]] = {}
    for line in resume_text.splitlines():
        line = line.strip()
        match = re.match(r"(?:-\s*)?\[(projects\.\d+)(?:\.([^\]]+))?\]\s*(.*)", line)
        if not match:
            continue
        project_id, field_path, value = match.groups()
        value = value.strip()
        project = projects.setdefault(
            project_id,
            {
                "name": "",
                "type": "",
                "technologies": [],
                "links": [],
                "bullets": [],
            },
        )
        if not field_path:
            parts = [part.strip() for part in value.split("|") if part.strip()]
            if parts:
                project["name"] = parts[0]
            if len(parts) > 1:
                project["type"] = parts[1]
        elif field_path.startswith("tech_stack."):
            project["technologies"].append(value)
        elif field_path.startswith(("features.", "impact.", "metrics.")):
            project["bullets"].append(
                ResumeBulletItem(
                    text=_mock_bullet_text(value),
                    source_evidence=[value],
                    source_ids=[f"{project_id}.{field_path}"],
                    confidence=0.9,
                    needs_user_metric=not bool(re.search(r"\d|%|\$", value)),
                )
            )
        elif field_path in {"github_url", "live_url", "demo_url"} and value:
            label = {
                "github_url": "GitHub",
                "live_url": "Live",
                "demo_url": "Demo",
            }[field_path]
            project["links"].append(ResumeLink(label=label, url=value))

    return [
        ResumeProjectItem(
            name=str(project["name"] or "[Relevant Project From Original Resume]"),
            technologies=list(project["technologies"]),
            links=list(project["links"]),
            bullets=list(project["bullets"])
            or [
                ResumeBulletItem(
                    text=(
                        f"Built {project['name']} with source-supported technical scope and delivery context."
                    ),
                    source_evidence=[str(project["name"])],
                    source_ids=[project_id],
                    confidence=0.6,
                )
            ],
        )
        for project_id, project in projects.items()
        if project["name"] or project["bullets"] or project["technologies"]
    ][:2]


def _source_certifications(resume_text: str) -> list[ResumeCertificationItem]:
    certifications: dict[str, dict[str, Any]] = {}
    for line in resume_text.splitlines():
        line = line.strip()
        match = re.match(
            r"\[(certifications\.\d+|cert_[^\]]+)(?:\.([^\]]+))?\]\s*(.*)",
            line,
        )
        if not match:
            continue
        cert_id, field_name, value = match.groups()
        value = value.strip()
        certification = certifications.setdefault(
            cert_id,
            {
                "name": "",
                "issuer": None,
                "date": None,
                "expiry": None,
                "credential_url": None,
                "skills": [],
            },
        )
        if not field_name:
            parts = [part.strip() for part in value.split("|") if part.strip()]
            if parts:
                certification["name"] = parts[0]
            if len(parts) > 1:
                certification["issuer"] = parts[1]
            if len(parts) > 2:
                certification["date"] = parts[2]
            if len(parts) > 3:
                certification["expiry"] = parts[3].removeprefix("Expires ").strip()
        elif field_name == "credential_url":
            certification["credential_url"] = value
        elif field_name == "skills":
            certification["skills"] = [
                skill.strip() for skill in value.split(",") if skill.strip()
            ]

    return [
        ResumeCertificationItem(
            name=str(certification["name"]),
            issuer=certification["issuer"],
            date=certification["date"],
            expiry=certification["expiry"],
            credential_url=certification["credential_url"],
            skills=list(certification["skills"]),
        )
        for certification in certifications.values()
        if certification["name"]
    ]


def _markdown_bullets(source_bullets: list[str]) -> str:
    if not source_bullets:
        return "- Preserve source-supported resume evidence with clear technical scope and delivery context."
    return "\n".join(f"- {_mock_bullet_text(bullet)}" for bullet in source_bullets)
