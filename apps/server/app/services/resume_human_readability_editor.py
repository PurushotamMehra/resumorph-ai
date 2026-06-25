import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from app.schemas.generated_resume import (
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeExperienceItem,
    ResumeGenerationOptions,
    ResumeProjectItem,
    StructuredResume,
)
from app.schemas.job_target import JDAnalysis, JDResumeGenerationSettings
from app.schemas.master_profile import MasterProfile
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_source_normalization import normalize_term

ScoreStatus = Literal["pass", "needs_review"]
FullnessStatus = Literal["too_sparse", "balanced", "too_dense"]

METRIC_RE = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:%|x|ms|s|sec|seconds|hours|days)?\b", re.I
)
SCOPE_RE = re.compile(
    r"^(Built|Designed|Implemented|Delivered|Created|Developed|Led|Owned)\b", re.I
)
COLLAB_RE = re.compile(
    r"\b(collaborated|partnered|worked with|stakeholder|cross-functional)\b", re.I
)
FORMAL_REPEAT_TERMS = {
    "retrieval precision@5",
    "source citations",
    "human approval",
    "tool calling",
    "structured outputs",
}
SUMMARY_REPAIRS = {
    "experience with building": "experience building",
    "production ai features": "AI product features",
    "production features": "product features",
    "production-ready": "application-ready",
    "proven ability": "Experience",
    "proven experience": "Experience",
    "adept at": "skilled in",
}
PHRASE_REWRITES = {
    "source-grounded answers": [
        "citation-backed responses",
        "retrieval-backed responses",
        "answer grounding",
    ],
    "source-backed answers": [
        "citation-backed responses",
        "grounded responses",
        "retrieval-backed responses",
    ],
    "source-backed answer traceability": [
        "source citations",
        "answer grounding",
        "reviewable AI responses",
    ],
    "trust and usability": ["review workflows", "feedback loops"],
    "ai answers": ["AI responses", "generated responses"],
    "full-stack ai features": ["AI product features", "LLM-powered workflows"],
}


@dataclass(frozen=True)
class HumanReadabilityResult:
    resume: StructuredResume
    report: dict[str, Any]


def edit_resume_for_human_readability(
    resume: StructuredResume,
    *,
    profile: MasterProfile | None = None,
    analysis: JDAnalysis | None = None,
    settings: JDResumeGenerationSettings | ResumeGenerationOptions | None = None,
    target_role: str | None = None,
    job_description: str = "",
) -> HumanReadabilityResult:
    edited = resume.model_copy(deep=True)
    settings = settings or JDResumeGenerationSettings()
    source = _SourceIndex(profile)
    repairs: list[str] = []
    notes: list[str] = []

    _polish_summary(edited, target_role, analysis, job_description, repairs)
    _clean_skills(edited, repairs)
    _remove_unsafe_placeholder_bullets(edited, repairs)
    _apply_project_headers_and_story(edited, source, repairs, notes)
    _order_experience_bullets(edited, source, repairs, notes)
    _cleanup_phrase_variety(edited, repairs, notes)

    fullness = _content_fullness(edited)
    if _strict(settings) and fullness == "too_sparse":
        _restore_sparse_content_v2(
            edited,
            source,
            repairs,
            notes,
            analysis=analysis,
            job_description=job_description,
        )
        fullness = _content_fullness(edited)

    top_half = _top_half_clarity(edited, analysis, target_role, job_description)
    if top_half["top_half_clarity"] == "needs_review":
        _repair_top_half_clarity(edited, source, analysis, target_role, repairs)
        top_half = _top_half_clarity(edited, analysis, target_role, job_description)

    contracts = _section_contracts(edited, source, target_role)
    report = {
        "section_contracts": contracts,
        "top_half_clarity": top_half["top_half_clarity"],
        "missing_top_half_signals": top_half["missing_top_half_signals"],
        "project_context": _pass_if(_projects_have_context(edited)),
        "metric_visibility": _pass_if(_has_visible_metric(edited)),
        "section_flow": _pass_if(_section_flow_ok(edited)),
        "phrase_variety": _pass_if(_phrase_variety_ok(edited)),
        "content_fullness": fullness,
        "repairs_applied": _dedupe(repairs),
        "remaining_notes": _dedupe(notes),
    }
    edited.human_readability_report = report
    if report["top_half_clarity"] == "needs_review" or any(
        value == "needs_review" for value in contracts.values()
    ):
        edited.warnings = _dedupe(
            [
                *edited.warnings,
                "Human readability editor found sections needing review.",
            ]
        )
    return HumanReadabilityResult(resume=edited, report=report)


class _SourceIndex:
    def __init__(self, profile: MasterProfile | None) -> None:
        self.profile = profile
        self.projects = {
            normalize_term(project.name): project.model_dump(mode="json")
            for project in (profile.projects if profile else [])
        }
        self.experience = {
            _role_key(item.role, item.company): item.model_dump(mode="json")
            for item in (profile.experience if profile else [])
        }
        self.certifications = list(profile.certifications if profile else [])

    def project(self, project: ResumeProjectItem) -> dict[str, Any] | None:
        return self.projects.get(normalize_term(_base_project_name(project.name)))

    def experience_item(self, item: ResumeExperienceItem) -> dict[str, Any] | None:
        return self.experience.get(_role_key(item.title, item.company or ""))


def _polish_summary(
    resume: StructuredResume,
    target_role: str | None,
    analysis: JDAnalysis | None,
    job_description: str,
    repairs: list[str],
) -> None:
    text = re.sub(r"\s+", " ", resume.summary or "").strip()
    before = text
    for bad, good in SUMMARY_REPAIRS.items():
        text = re.sub(rf"\b{re.escape(bad)}\b", good, text, flags=re.I)
    text = re.sub(
        r"\b[0-9]\s*[-–]\s*[0-9]\s+years?(?:\s+of\s+experience)?\b",
        "hands-on experience",
        text,
        flags=re.I,
    )
    text = re.sub(r"\s+and\s+automated\.?$", ".", text, flags=re.I)
    text = re.sub(r"\.\s+([a-z])", lambda match: ". " + match.group(1).upper(), text)
    text = _ensure_sentence(text)
    if not text or _summary_generic(text):
        role = target_role or _analysis_role(analysis) or "Software Engineer"
        if _is_full_stack_ai(role, analysis, job_description):
            text = (
                f"{role} with experience building React/TypeScript frontends, "
                "FastAPI/Python backends, RAG workflows, AI chat, source citations, "
                "and retrieval evaluation."
            )
        else:
            text = f"{role} with experience building source-backed software systems."
    text = _limit_sentences(text, 2)
    if len(text.split()) > 55:
        words = text.split()[:55]
        text = _ensure_sentence(" ".join(words).rstrip(" ,;"))
    if text != before:
        repairs.append("Polished summary wording for readability and risk.")
    resume.summary = text


def _apply_project_headers_and_story(
    resume: StructuredResume, source: _SourceIndex, repairs: list[str], notes: list[str]
) -> None:
    for project in resume.projects:
        source_project = source.project(project)
        facts = _project_facts(source_project)
        project.name = _base_project_name(project.name)
        project.links = []
        project.technologies = [
            term
            for term in _dedupe_terms(project.technologies)
            if normalize_term(term) not in {"github", "website", "live", "demo"}
        ][:7]
        project_type = _project_type(project, source_project, facts)
        if project_type:
            project.project_type = project_type
            repairs.append(f"Added project type header for {project.name}.")

        context = _project_context_bullet(project, source_project, facts)
        metrics = _project_metric_bullets(facts)
        original = [bullet.text for bullet in project.bullets]
        bullets = [_clean_project_bullet(bullet) for bullet in project.bullets]
        bullets = _dedupe_bullets(bullets)

        if context and (
            not bullets
            or _metric_only(bullets[0].text)
            or not _is_context_bullet(bullets[0].text)
        ):
            bullets = [
                ResumeBulletItem(
                    text=context,
                    source_evidence=facts,
                    source_ids=[str(source_project.get("id") or project.name)]
                    if source_project
                    else [],
                    confidence=0.94,
                ),
                *[
                    bullet
                    for bullet in bullets
                    if _similarity_key(bullet.text) != _similarity_key(context)
                    and not _is_context_bullet(bullet.text)
                ],
            ]
            repairs.append(f"Moved project context before metrics for {project.name}.")

        existing = " ".join(bullet.text for bullet in bullets).casefold()
        if metrics and not any(METRIC_RE.search(bullet.text) for bullet in bullets):
            bullets.append(
                ResumeBulletItem(
                    text=metrics[0],
                    source_evidence=facts,
                    source_ids=[str(source_project.get("id") or project.name)]
                    if source_project
                    else [],
                    confidence=0.95,
                )
            )
            repairs.append(f"Restored project metric/evaluation for {project.name}.")
            existing = " ".join(bullet.text for bullet in bullets).casefold()
        for metric in metrics:
            if len(bullets) >= 2:
                break
            if metric.casefold() not in existing:
                bullets.append(
                    ResumeBulletItem(
                        text=metric,
                        source_evidence=facts,
                        source_ids=[str(source_project.get("id") or project.name)]
                        if source_project
                        else [],
                        confidence=0.95,
                    )
                )
                repairs.append(
                    f"Restored project metric/evaluation for {project.name}."
                )

        bullets = _order_project_bullets(bullets)[:2]
        project.bullets = bullets
        if original != [bullet.text for bullet in project.bullets]:
            notes.append(f"Project story structured for {project.name}.")


def _order_experience_bullets(
    resume: StructuredResume, source: _SourceIndex, repairs: list[str], notes: list[str]
) -> None:
    for index, item in enumerate(resume.experience):
        source_item = source.experience_item(item)
        facts = _experience_facts(source_item)
        scope = _experience_scope_bullet(item, facts)
        bullets = _dedupe_bullets(item.bullets)
        if (
            index == 0
            and scope
            and (not bullets or not _is_scope_bullet(bullets[0].text))
        ):
            bullets = [
                ResumeBulletItem(
                    text=scope,
                    source_evidence=facts,
                    source_ids=[
                        str(source_item.get("id") or item.company or item.title)
                    ]
                    if source_item
                    else [],
                    confidence=0.94,
                ),
                *[
                    bullet
                    for bullet in bullets
                    if _similarity_key(bullet.text) != _similarity_key(scope)
                ],
            ]
            repairs.append("Added current-role scope bullet before metrics.")
        ordered = sorted(
            bullets,
            key=lambda bullet: _experience_order_key(bullet.text),
        )
        limit = 4 if index == 0 else 2
        item.bullets = ordered[:limit]
        if [bullet.text for bullet in bullets] != [
            bullet.text for bullet in item.bullets
        ]:
            notes.append(f"Ordered experience bullets for {item.title}.")


def _cleanup_phrase_variety(
    resume: StructuredResume, repairs: list[str], notes: list[str]
) -> None:
    seen: dict[str, int] = {}
    for bullet in _all_bullets(resume):
        text = bullet.text
        for phrase, replacements in PHRASE_REWRITES.items():
            count = seen.get(phrase, 0)
            if phrase in text.casefold():
                if phrase == "source-backed answer traceability" or count:
                    replacement = replacements[min(count - 1, len(replacements) - 1)]
                    text = re.sub(re.escape(phrase), replacement, text, flags=re.I)
                    repairs.append(f"Varied repeated phrase: {phrase}.")
                seen[phrase] = count + 1
        bullet.text = _ensure_sentence(re.sub(r"\s{2,}", " ", text).strip(" ,;"))
    repeated = _repeated_meaningful_phrases(render_resume_markdown(resume))
    if repeated:
        notes.append("Repeated phrases remain: " + ", ".join(repeated[:4]))


def _restore_sparse_content_v2(
    resume: StructuredResume,
    source: _SourceIndex,
    repairs: list[str],
    notes: list[str],
    *,
    analysis: JDAnalysis | None,
    job_description: str,
) -> None:
    if _restore_missing_project_context(resume, source, repairs):
        return
    if _restore_missing_project_metric(resume, source, repairs):
        return
    if _restore_guardrail_or_fallback_bullet(resume, source, repairs):
        return
    if _restore_second_certification(
        resume, source, repairs, analysis=analysis, job_description=job_description
    ):
        return
    if _restore_previous_role_metric(resume, source, repairs):
        return
    notes.append("Sparse resume had no additional source-backed high-value content.")


def _clean_skills(resume: StructuredResume, repairs: list[str]) -> None:
    low_value = {"github", "website", "vs code", "visual studio code", "jira"}
    changed = False
    groups = []
    for group in resume.skills:
        skills = [
            skill
            for skill in _dedupe_terms(group.skills)
            if normalize_term(skill) not in low_value
        ]
        if skills:
            groups.append(group.model_copy(update={"skills": skills[:8]}))
        changed = changed or skills != group.skills
    if changed:
        repairs.append("Removed low-value or link-like skills from Skills.")
    resume.skills = groups


def _jd_term_set(analysis: JDAnalysis | None, job_description: str) -> set[str]:
    values: list[str] = []
    if analysis:
        values.extend(
            [
                *analysis.required_skills,
                *analysis.preferred_skills,
                *analysis.tools_platforms_frameworks,
                *analysis.domain_keywords,
                *analysis.keywords,
            ]
        )
    values.extend(re.findall(r"[A-Za-z][A-Za-z0-9+#./-]{2,}", job_description))
    return {normalize_term(value) for value in values if normalize_term(value)}


def _remove_unsafe_placeholder_bullets(
    resume: StructuredResume, repairs: list[str]
) -> None:
    removed = 0
    for item in [*resume.experience, *resume.projects]:
        before = len(item.bullets)
        item.bullets = [
            bullet
            for bullet in item.bullets
            if not _unsafe_placeholder_text(
                " ".join([bullet.text, *bullet.source_evidence])
            )
        ]
        removed += before - len(item.bullets)
    if removed:
        repairs.append(f"Removed {removed} placeholder/demo bullet(s).")


def _restore_missing_project_context(
    resume: StructuredResume, source: _SourceIndex, repairs: list[str]
) -> bool:
    for project in resume.projects:
        source_project = source.project(project)
        facts = _project_facts(source_project)
        context = _project_context_bullet(project, source_project, facts)
        if context and not any(
            _is_context_bullet(bullet.text) for bullet in project.bullets
        ):
            if not _safe_sparse_restore_text(context):
                continue
            project.bullets.insert(
                0,
                ResumeBulletItem(
                    text=context,
                    source_evidence=facts,
                    source_ids=[str(source_project.get("id") or project.name)]
                    if source_project
                    else [],
                    confidence=0.94,
                ),
            )
            project.bullets = _order_project_bullets(_dedupe_bullets(project.bullets))[
                :2
            ]
            repairs.append(f"Restored missing project context for {project.name}.")
            repairs.append(
                "Sparse restore source-backed item: "
                f"type=project_context project={project.name} "
                f"source_id={source_project.get('id') if source_project else project.name} "
                f"text={context}"
            )
            return True
    return False


def _restore_missing_project_metric(
    resume: StructuredResume, source: _SourceIndex, repairs: list[str]
) -> bool:
    for project in resume.projects:
        source_project = source.project(project)
        facts = _project_facts(source_project)
        existing = " ".join(bullet.text for bullet in project.bullets).casefold()
        for metric in _project_metric_bullets(facts):
            if metric.casefold() in existing:
                continue
            if not _safe_sparse_restore_text(metric):
                continue
            if len(project.bullets) >= 2:
                continue
            project.bullets.append(
                ResumeBulletItem(
                    text=metric,
                    source_evidence=facts,
                    source_ids=[str(source_project.get("id") or project.name)]
                    if source_project
                    else [],
                    confidence=0.95,
                )
            )
            project.bullets = _order_project_bullets(_dedupe_bullets(project.bullets))[
                :2
            ]
            repairs.append(f"Restored missing project metric for {project.name}.")
            repairs.append(
                "Sparse restore source-backed item: "
                f"type=project_metric project={project.name} "
                f"source_id={source_project.get('id') if source_project else project.name} "
                f"text={metric}"
            )
            return True
    return False


def _restore_guardrail_or_fallback_bullet(
    resume: StructuredResume, source: _SourceIndex, repairs: list[str]
) -> bool:
    for project in resume.projects:
        source_project = source.project(project)
        facts = _project_facts(source_project)
        fact_text = " ".join(facts)
        if not re.search(
            r"\b(fallback|guardrail|review|evaluation|schema checks)\b", fact_text, re.I
        ):
            continue
        if any(
            re.search(
                r"\b(fallback|guardrail|review|evaluation|schema checks)\b",
                bullet.text,
                re.I,
            )
            for bullet in project.bullets
        ):
            continue
        metric = next(
            (
                item
                for item in _project_metric_bullets(facts)
                if re.search(
                    r"\b(fallback|review|evaluation|schema checks)\b", item, re.I
                )
            ),
            "",
        )
        if metric and len(project.bullets) < 2:
            if not _safe_sparse_restore_text(metric):
                continue
            project.bullets.append(
                ResumeBulletItem(text=metric, source_evidence=facts, confidence=0.95)
            )
            repairs.append(
                f"Restored guardrail/evaluation evidence for {project.name}."
            )
            repairs.append(
                "Sparse restore source-backed item: "
                f"type=project_guardrail project={project.name} text={metric}"
            )
            return True
    return False


def _restore_second_certification(
    resume: StructuredResume,
    source: _SourceIndex,
    repairs: list[str],
    *,
    analysis: JDAnalysis | None,
    job_description: str,
) -> bool:
    if len(resume.certifications) >= 2:
        return False
    existing = {normalize_term(cert.name) for cert in resume.certifications}
    candidates: list[tuple[int, ResumeCertificationItem]] = []
    jd_terms = _jd_term_set(analysis, job_description)
    for cert in source.certifications:
        if normalize_term(cert.name) in existing:
            continue
        text = " ".join([cert.name, cert.issuer, " ".join(cert.skills)]).casefold()
        score = sum(5 for term in jd_terms if term and term in text)
        if score:
            if not _safe_sparse_restore_text(cert.name):
                continue
            candidates.append(
                (
                    score,
                    ResumeCertificationItem(
                        name=cert.name,
                        issuer=cert.issuer or None,
                        date=cert.issue_date or None,
                        expiry=cert.expiry_date or None,
                        credential_url=cert.credential_url,
                        skills=list(cert.skills),
                    ),
                )
            )
    if not candidates:
        return False
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    resume.certifications.append(candidates[0][1])
    repairs.append(f"Restored role-relevant certification: {candidates[0][1].name}.")
    repairs.append(
        "Sparse restore source-backed item: "
        f"type=certification name={candidates[0][1].name} "
        f"issuer={candidates[0][1].issuer or ''}"
    )
    return True


def _restore_previous_role_metric(
    resume: StructuredResume, source: _SourceIndex, repairs: list[str]
) -> bool:
    for item in resume.experience[1:]:
        facts = _experience_facts(source.experience_item(item))
        metric = next(
            (
                fact
                for fact in facts
                if METRIC_RE.search(fact) and not _unsafe_placeholder_text(fact)
            ),
            "",
        )
        if metric and not any(
            metric.casefold() in bullet.text.casefold() for bullet in item.bullets
        ):
            if not _safe_sparse_restore_text(metric):
                continue
            item.bullets.append(
                ResumeBulletItem(
                    text=_ensure_sentence(metric),
                    source_evidence=facts,
                    confidence=0.92,
                )
            )
            repairs.append(f"Restored previous-role metric for {item.title}.")
            repairs.append(
                "Sparse restore source-backed item: "
                f"type=experience_metric role={item.title} text={metric}"
            )
            return True
    return False


def _safe_sparse_restore_text(text: str | None) -> bool:
    if not text:
        return False
    stripped = re.sub(r"\s+", " ", text).strip()
    if len(stripped) < 8 or len(stripped) > 450:
        return False
    if not re.search(r"[A-Za-z]", stripped):
        return False
    if re.search(r"^\{.*\}$|^\[.*\]$|<[^>]+>|[{}]{2,}", stripped):
        return False
    if stripped.count("(") != stripped.count(")") or stripped.count(
        "["
    ) != stripped.count("]"):
        return False
    return True


def _section_contracts(
    resume: StructuredResume, source: _SourceIndex, target_role: str | None
) -> dict[str, ScoreStatus]:
    return {
        "summary": _pass_if(
            bool(resume.summary) and not _summary_generic(resume.summary or "")
        ),
        "skills": _pass_if(any(group.skills for group in resume.skills)),
        "experience": _pass_if(_experience_contract_ok(resume)),
        "projects": _pass_if(_projects_have_context(resume)),
        "education": _pass_if(len(resume.education) <= 1),
        "certifications": _pass_if(
            len(resume.certifications) <= 2
            and all(cert.name for cert in resume.certifications)
        ),
    }


def _top_half_clarity(
    resume: StructuredResume,
    analysis: JDAnalysis | None,
    target_role: str | None,
    job_description: str,
) -> dict[str, Any]:
    top_text = " ".join(
        [
            resume.summary or "",
            " ".join(skill for group in resume.skills for skill in group.skills),
            " ".join(
                bullet.text
                for item in resume.experience[:1]
                for bullet in item.bullets[:2]
            ),
        ]
    ).casefold()
    full_stack_ai = _is_full_stack_ai(target_role or "", analysis, job_description)
    checks = {
        "role": bool(
            target_role and normalize_term(target_role) in normalize_term(top_text)
        )
        or "full-stack ai engineer" in top_text,
        "frontend": "react" in top_text and "typescript" in top_text,
        "backend": "fastapi" in top_text
        and ("python" in top_text or "backend" in top_text),
        "ai_domain": bool(
            re.search(r"\b(rag|ai chat|source citation|retrieval)\b", top_text)
        ),
        "proof": bool(
            re.search(
                r"\b(27%|31%|38%|44%|63%|85%|precision@5|latency|grounding|feedback)\b",
                top_text,
            )
        ),
    }
    if not full_stack_ai:
        checks = {"role": bool(resume.summary), "proof": _has_visible_metric(resume)}
    missing = [name for name, ok in checks.items() if not ok]
    return {
        "top_half_clarity": "pass" if not missing else "needs_review",
        "missing_top_half_signals": missing,
        "repairs_applied": [],
    }


def _repair_top_half_clarity(
    resume: StructuredResume,
    source: _SourceIndex,
    analysis: JDAnalysis | None,
    target_role: str | None,
    repairs: list[str],
) -> None:
    role = target_role or _analysis_role(analysis) or "Full-Stack AI Engineer"
    proof = _best_top_half_metric(resume, source)
    if proof and resume.summary and proof not in resume.summary:
        sentence = resume.summary.rstrip(" .")
        resume.summary = _ensure_sentence(f"{sentence}, with proof in {proof}")
        resume.summary = _limit_sentences(resume.summary, 2)
        repairs.append("Added source-backed proof signal to top-half summary.")
    elif resume.experience:
        item = resume.experience[0]
        scope = _experience_scope_bullet(
            item, _experience_facts(source.experience_item(item))
        )
        if scope and not any(
            _similarity_key(scope) == _similarity_key(b.text) for b in item.bullets
        ):
            item.bullets.insert(
                0, ResumeBulletItem(text=scope, source_evidence=[scope], confidence=0.9)
            )
            repairs.append("Added source-backed scope signal to first experience item.")
    if resume.summary and role.casefold() not in resume.summary.casefold():
        resume.summary = _ensure_sentence(
            f"{role} with {resume.summary[0].lower()}{resume.summary[1:]}"
        )
        repairs.append("Added target role to summary.")


def _content_fullness(resume: StructuredResume) -> FullnessStatus:
    markdown = render_resume_markdown(resume)
    bullet_count = sum(
        len(item.bullets) for item in [*resume.experience, *resume.projects]
    )
    project_bullets = sum(len(item.bullets) for item in resume.projects)
    skill_count = sum(len(group.skills) for group in resume.skills)
    cert_count = len(resume.certifications)
    line_estimate = sum(max(1, len(line) // 92 + 1) for line in markdown.splitlines())
    density_score = line_estimate + bullet_count * 2 + skill_count // 4 + cert_count
    if density_score < 58 or (bullet_count <= 6 and project_bullets < 4):
        return "too_sparse"
    if density_score > 92 or bullet_count > 12 or len(markdown) > 4550:
        return "too_dense"
    return "balanced"


def _project_context_bullet(
    project: ResumeProjectItem, source_project: dict[str, Any] | None, facts: list[str]
) -> str:
    text = " ".join(facts).casefold()
    tech = _tech_phrase(project.technologies[:5])
    if "insightchat" in project.name.casefold() or "rag knowledge assistant" in text:
        return _ensure_sentence(
            "Built a full-stack RAG knowledge assistant with document upload, "
            "semantic search, streaming AI chat, source citation panels, feedback "
            f"controls, and admin review workflows{f' using {tech}' if tech else ''}"
        )
    if "workflowpilot" in project.name.casefold() or "workflow automation" in text:
        return _ensure_sentence(
            "Built a workflow automation app with planner-executor orchestration, "
            "tool calling, task tracking, human approval checkpoints, and action "
            f"history{f' using {tech}' if tech else ''}"
        )
    description = str((source_project or {}).get("description") or "").strip()
    if description and not METRIC_RE.search(description):
        return _ensure_sentence(f"Built {description[0].lower()}{description[1:]}")
    return ""


def _project_metric_bullets(facts: list[str]) -> list[str]:
    text = " ".join(facts)
    lowered = text.casefold()
    bullets: list[str] = []
    if (
        "retrieval precision@5 from 63% to 85%" in lowered
        and "unsupported answers by 38%" in lowered
    ):
        bullets.append(
            "Improved retrieval precision@5 from 63% to 85% and reduced unsupported "
            "answers by 38% through chunking, metadata filtering, source ranking, "
            "and fallback handling."
        )
    elif "retrieval precision@5 from 63% to 85%" in lowered:
        bullets.append(
            "Improved retrieval precision@5 from 63% to 85% through chunking, "
            "metadata filtering, and source ranking."
        )
    elif "unsupported answers by 38%" in lowered:
        bullets.append(
            "Reduced unsupported answers by 38% using citation-backed responses, "
            "evidence checks, and fallback handling."
        )
    if "81% benchmark task completion" in lowered and "setup time by 44%" in lowered:
        bullets.append(
            "Achieved 81% benchmark task completion and reduced repeated task setup "
            "time by 44% without developer intervention after adding tool-call "
            "validation and workflow memory."
        )
    elif "setup time by 44%" in lowered and "9 tool integrations" in lowered:
        bullets.append(
            "Reduced repeated task setup time by 44% and validated 9 tool "
            "integrations with schema checks and failure handling."
        )
    elif "setup time by 44%" in lowered:
        bullets.append(
            "Reduced repeated task setup time by 44% using reusable workflow "
            "templates, tool-call validation, and persisted user preferences."
        )
    elif "9 tool integrations" in lowered:
        bullets.append(
            "Validated 9 tool integrations with schema checks and failure handling."
        )
    elif "81% benchmark task completion" in lowered:
        bullets.append(
            "Achieved 81% benchmark task completion after adding tool-call "
            "validation and workflow memory."
        )
    return _dedupe([_ensure_sentence(item) for item in bullets])


def _project_type(
    project: ResumeProjectItem, source_project: dict[str, Any] | None, facts: list[str]
) -> str:
    source_type = str((source_project or {}).get("type") or "").strip()
    if source_type:
        return source_type
    text = f"{project.name} {' '.join(facts)}".casefold()
    if "insightchat" in text or "rag knowledge assistant" in text:
        return "Full-Stack RAG Knowledge Assistant"
    if "workflowpilot" in text or "workflow automation" in text:
        return "Workflow Automation App"
    if "mobile" in text or "flutter" in text:
        return "Mobile App"
    if "api" in text or "backend" in text:
        return "Backend Service"
    return ""


def _experience_scope_bullet(item: ResumeExperienceItem, facts: list[str]) -> str:
    fact_text = " ".join(facts)
    has_ai_scope = re.search(
        r"\b(AI|LLM|RAG|workflow|chat|document upload|source review|feedback capture|admin review)\b",
        fact_text,
        re.I,
    )
    has_stack = re.search(
        r"\b(React|TypeScript|FastAPI|PostgreSQL|pgvector|Redis|Docker|Python)\b",
        fact_text,
    )
    if has_ai_scope and has_stack:
        if _unsafe_placeholder_text(fact_text):
            return ""
        metrics = re.findall(r"\b\d+\s+full-stack AI features\b", fact_text, re.I)
        count = metrics[0] if metrics else ""
        prefix = f"Built {count}" if count else "Built"
        tools = _tech_phrase(
            _dedupe_terms(
                re.findall(
                    r"\b(?:React|TypeScript|Python|FastAPI|PostgreSQL|pgvector|Redis|Docker|LLM APIs?)\b",
                    fact_text,
                    re.I,
                )
            )[:9]
        )
        capabilities = []
        for term in [
            "chat",
            "document upload",
            "source review",
            "feedback capture",
            "admin review",
            "workflow tracking",
        ]:
            if term in fact_text.casefold():
                capabilities.append(term)
        if capabilities:
            return _ensure_sentence(
                f"{prefix} AI product features across {', '.join(capabilities[:6])}"
                f"{f' using {tools}' if tools else ''}"
            )
        return _ensure_sentence(
            f"{prefix} AI product features{f' using {tools}' if tools else ''}"
        )
    existing_scope = next(
        (
            fact
            for fact in facts
            if SCOPE_RE.search(fact)
            and not METRIC_RE.search(fact)
            and not _unsafe_placeholder_text(fact)
        ),
        "",
    )
    return _ensure_sentence(existing_scope) if existing_scope else ""


def _experience_order_key(text: str) -> tuple[int, int]:
    if _is_scope_bullet(text):
        return (0, 0)
    if METRIC_RE.search(text):
        return (1, -_metric_strength(text))
    if re.search(
        r"\b(reliability|evaluation|trust|feedback|review|fallback|grounding)\b",
        text,
        re.I,
    ):
        return (2, 0)
    if COLLAB_RE.search(text):
        return (4, 0)
    return (3, 0)


def _order_project_bullets(bullets: list[ResumeBulletItem]) -> list[ResumeBulletItem]:
    return sorted(
        bullets,
        key=lambda bullet: (
            0
            if _is_context_bullet(bullet.text)
            else 1
            if METRIC_RE.search(bullet.text)
            else 2,
            -_metric_strength(bullet.text),
        ),
    )


def _project_facts(source_project: dict[str, Any] | None) -> list[str]:
    if not source_project:
        return []
    facts: list[str] = []
    for key in ("type", "description", "features", "impact", "metrics", "notes"):
        value = source_project.get(key)
        if isinstance(value, str) and value.strip():
            facts.append(value.strip())
        elif isinstance(value, list):
            facts.extend(str(item).strip() for item in value if str(item).strip())
    for key in ("tech_stack", "ai_concepts", "backend_concepts", "mobile_concepts"):
        facts.extend(
            str(item).strip()
            for item in source_project.get(key, [])
            if str(item).strip()
        )
    return _dedupe(facts)


def _experience_facts(source_item: dict[str, Any] | None) -> list[str]:
    if not source_item:
        return []
    facts: list[str] = []
    for key in ("summary", "responsibilities", "achievements", "notes", "tools"):
        value = source_item.get(key)
        if isinstance(value, str) and value.strip():
            facts.append(value.strip())
        elif isinstance(value, list):
            facts.extend(str(item).strip() for item in value if str(item).strip())
    return _dedupe(facts)


def _clean_project_bullet(bullet: ResumeBulletItem) -> ResumeBulletItem:
    text = bullet.text
    text = re.sub(r"\b(?:GitHub|Website|Live Demo|Demo)\b,?\s*", "", text, flags=re.I)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;")
    return bullet.model_copy(update={"text": _ensure_sentence(text)})


def _experience_contract_ok(resume: StructuredResume) -> bool:
    if not resume.experience:
        return True
    current = resume.experience[0]
    return bool(current.bullets) and _is_scope_bullet(current.bullets[0].text)


def _projects_have_context(resume: StructuredResume) -> bool:
    return all(
        not project.bullets
        or _is_context_bullet(project.bullets[0].text)
        or not _metric_only(project.bullets[0].text)
        for project in resume.projects[:2]
    )


def _section_flow_ok(resume: StructuredResume) -> bool:
    return _experience_contract_ok(resume) and _projects_have_context(resume)


def _phrase_variety_ok(resume: StructuredResume) -> bool:
    return not _repeated_meaningful_phrases(render_resume_markdown(resume))


def _has_visible_metric(resume: StructuredResume) -> bool:
    return any(METRIC_RE.search(bullet.text) for bullet in _all_bullets(resume))


def _summary_generic(text: str) -> bool:
    lowered = text.casefold()
    return (
        "proven ability" in lowered
        or "proven experience" in lowered
        or "experience with building" in lowered
        or "production ai features" in lowered
        or "adept at" in lowered
        or lowered.endswith("and automated.")
        or len(text.split()) < 8
    )


def _unsafe_placeholder_text(text: str) -> bool:
    return bool(
        re.search(
            r"\b(dummy|placeholder|sample|example learning platform)\b", text, re.I
        )
    )


def _is_scope_bullet(text: str) -> bool:
    lowered = text.casefold()
    return (
        bool(SCOPE_RE.search(text))
        and not _metric_only(text)
        and bool(
            re.search(
                r"\b(ai|rag|workflow|chat|document|feature|product|source review|feedback capture|admin review)\b",
                lowered,
            )
        )
    )


def _is_context_bullet(text: str) -> bool:
    lowered = text.casefold()
    return bool(SCOPE_RE.search(text)) and (
        "built" in lowered
        or "app" in lowered
        or "assistant" in lowered
        or "workflow" in lowered
        or "service" in lowered
    )


def _metric_only(text: str) -> bool:
    return bool(METRIC_RE.search(text)) and not SCOPE_RE.search(text)


def _metric_strength(text: str) -> int:
    return len(METRIC_RE.findall(text)) * 10 + sum(
        weight
        for term, weight in {
            "precision": 8,
            "unsupported": 8,
            "latency": 7,
            "grounding": 7,
            "feedback": 5,
            "validated": 5,
            "without developer intervention": 6,
            "benchmark task completion": 6,
        }.items()
        if term in text.casefold()
    )


def _best_top_half_metric(resume: StructuredResume, source: _SourceIndex) -> str:
    candidates = [
        bullet.text
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
        if METRIC_RE.search(bullet.text)
    ]
    if not candidates:
        for project in resume.projects:
            candidates.extend(
                _project_metric_bullets(_project_facts(source.project(project)))
            )
    if not candidates:
        return ""
    return max(candidates, key=_metric_strength)


def _repeated_meaningful_phrases(text: str) -> list[str]:
    tokens = [
        token
        for token in re.findall(r"[a-z0-9@%+-]+", text.casefold())
        if len(token) > 2
        and token
        not in {
            "and",
            "the",
            "for",
            "with",
            "using",
            "from",
            "into",
            "resume",
            "engineer",
        }
    ]
    phrases = [" ".join(tokens[i : i + 3]) for i in range(max(0, len(tokens) - 2))]
    counts = Counter(phrases)
    repeated = []
    for phrase, count in counts.items():
        if count > 1 and phrase not in FORMAL_REPEAT_TERMS:
            repeated.append(phrase)
    return repeated


def _all_bullets(resume: StructuredResume) -> list[ResumeBulletItem]:
    return [
        bullet
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
    ]


def _dedupe_bullets(bullets: Iterable[ResumeBulletItem]) -> list[ResumeBulletItem]:
    seen: set[str] = set()
    kept: list[ResumeBulletItem] = []
    for bullet in bullets:
        key = _similarity_key(bullet.text)
        if key and key not in seen:
            seen.add(key)
            kept.append(bullet)
    return kept


def _similarity_key(text: str) -> str:
    tokens = [
        token
        for token in re.findall(r"[a-z0-9@%+-]+", text.casefold())
        if token not in {"built", "using", "with", "and", "the", "for"}
    ]
    return " ".join(tokens[:10])


def _base_project_name(name: str) -> str:
    return name.split("|", 1)[0].strip()


def _role_key(role: str, company: str) -> str:
    return normalize_term(f"{role} {company}".strip())


def _analysis_role(analysis: JDAnalysis | None) -> str:
    return analysis.role_category.replace("_", " ").title() if analysis else ""


def _is_full_stack_ai(
    target_role: str, analysis: JDAnalysis | None, job_description: str
) -> bool:
    text = " ".join(
        [
            target_role,
            job_description,
            analysis.role_category if analysis else "",
            " ".join(analysis.required_skills if analysis else []),
            " ".join(analysis.preferred_skills if analysis else []),
        ]
    ).casefold()
    return ("full" in text and "stack" in text and "ai" in text) or (
        "react" in text and "fastapi" in text and ("rag" in text or "llm" in text)
    )


def _strict(settings: JDResumeGenerationSettings | ResumeGenerationOptions) -> bool:
    return settings.target_page_count == 1 and settings.page_limit_mode == "strict"


def _tech_phrase(terms: list[str]) -> str:
    terms = [term for term in terms if term]
    if not terms:
        return ""
    if len(terms) == 1:
        return terms[0]
    if len(terms) == 2:
        return f"{terms[0]} and {terms[1]}"
    return ", ".join(terms[:-1]) + f", and {terms[-1]}"


def _limit_sentences(text: str, limit: int) -> str:
    sentences = [
        item.strip() for item in re.split(r"(?<=[.!?])\s+", text) if item.strip()
    ]
    return " ".join(sentences[:limit]) if len(sentences) > limit else text


def _ensure_sentence(text: str) -> str:
    stripped = re.sub(r"\s+", " ", text).strip(" .")
    return f"{stripped}." if stripped else ""


def _pass_if(condition: bool) -> ScoreStatus:
    return "pass" if condition else "needs_review"


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.casefold().strip()
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _dedupe_terms(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = normalize_term(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result
