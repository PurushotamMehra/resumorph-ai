from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ProfileLink(BaseModel):
    model_config = ConfigDict(extra="allow")

    label: str = ""
    url: str | None = None


class ProfilePersonalInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    links: list[ProfileLink | str] = Field(default_factory=list)


class ProfileExperienceItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    company: str = ""
    role: str = ""
    location: str = ""
    start_date: str = ""
    end_date: str = ""
    domain: str = ""
    summary: str = ""
    responsibilities: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    notes: str = ""


class ProfileProjectItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    name: str = ""
    type: str = ""
    description: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    role: str = ""
    features: list[str] = Field(default_factory=list)
    impact: list[str] = Field(default_factory=list)
    github_url: str | None = None
    live_url: str | None = None
    demo_url: str | None = None
    ai_concepts: list[str] = Field(default_factory=list)
    backend_concepts: list[str] = Field(default_factory=list)
    mobile_concepts: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_project_keys(cls, value):
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if not normalized.get("description") and normalized.get("summary"):
            normalized["description"] = normalized.get("summary")
        if not normalized.get("tech_stack") and normalized.get("technologies"):
            normalized["tech_stack"] = normalized.get("technologies")
        if not normalized.get("features") and normalized.get("resume_bullets"):
            normalized["features"] = normalized.get("resume_bullets")
        if not normalized.get("impact") and normalized.get("metrics"):
            normalized["impact"] = normalized.get("metrics")
        if not any(
            normalized.get(key) for key in ("github_url", "live_url", "demo_url")
        ):
            for link in normalized.get("links") or []:
                label = ""
                url = ""
                if isinstance(link, str):
                    label = link
                    url = link
                elif isinstance(link, dict):
                    label = str(link.get("label") or "")
                    url = str(link.get("url") or "")
                lower = f"{label} {url}".casefold()
                if "github" in lower and not normalized.get("github_url"):
                    normalized["github_url"] = url
                elif "demo" in lower and not normalized.get("demo_url"):
                    normalized["demo_url"] = url
                elif url and not normalized.get("live_url"):
                    normalized["live_url"] = url
        return normalized


class ProfileCertificationItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    name: str = ""
    issuer: str = ""
    issue_date: str = ""
    expiry_date: str = ""
    credential_url: str | None = None
    skills: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_certification_keys(cls, value):
        if isinstance(value, str):
            return {"name": value}
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if not normalized.get("expiry_date") and normalized.get("expiry"):
            normalized["expiry_date"] = normalized.get("expiry")
        if not normalized.get("issue_date") and normalized.get("date"):
            normalized["issue_date"] = normalized.get("date")
        return normalized


class ProfileEducationItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    institution: str = ""
    degree: str = ""
    branch: str = ""
    location: str = ""
    start_date: str = ""
    end_date: str = ""
    notes: str = ""


class MasterProfile(BaseModel):
    model_config = ConfigDict(extra="allow")

    personal: ProfilePersonalInfo = Field(default_factory=ProfilePersonalInfo)
    summary: str = ""
    skills: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "languages": [],
            "ai": [],
            "backend": [],
            "mobile": [],
            "frontend": [],
            "databases": [],
            "cloud": [],
            "devops": [],
            "testing": [],
            "tools": [],
            "concepts": [],
        }
    )
    experience: list[ProfileExperienceItem] = Field(default_factory=list)
    projects: list[ProfileProjectItem] = Field(default_factory=list)
    education: list[ProfileEducationItem] = Field(default_factory=list)
    certifications: list[ProfileCertificationItem] = Field(default_factory=list)
    achievements: list[str | dict[str, Any]] = Field(default_factory=list)
    extra_notes: list[str | dict[str, Any]] = Field(default_factory=list)
    career_notes: list[str | dict[str, Any]] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)
    resume_targets: list[str | dict[str, Any]] = Field(default_factory=list)

    @field_validator("skills")
    @classmethod
    def validate_skills(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        for group, skills in value.items():
            if not isinstance(group, str):
                raise ValueError("Skill group names must be strings.")
            if not isinstance(skills, list) or not all(
                isinstance(skill, str) for skill in skills
            ):
                raise ValueError("Each skill group must be a list of strings.")
        return value


class MasterProfileResponse(BaseModel):
    profile: MasterProfile
    path: str
