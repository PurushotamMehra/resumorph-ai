import re
from dataclasses import dataclass
from typing import Iterable

from app.schemas.generated_resume import ResumeBulletItem, StructuredResume
from app.schemas.job_target import (
    JDAnalysis,
    JDResumeGenerationSettings,
    ResumeGuardrailReport,
    ResumeReviewLoopResult,
    SelectedProfileContent,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_evidence_cards import (
    extract_evidence_cards,
    validate_metric_usage,
)
from app.services.resume_final_text_quality import enforce_final_text_quality
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_source_normalization import (
    expand_supported_terms,
    is_supported_term,
    normalize_term,
    unsupported_term_components,
)
from app.services.resume_writing_policy import (
    cleanup_repeated_outcome_phrases,
    find_inflated_phrases,
    sanitize_resume_style,
)

PLACEHOLDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dummy", re.compile(r"\bdummy\b", re.I)),
    ("placeholder", re.compile(r"\bplaceholder\b", re.I)),
    ("fake", re.compile(r"\bfake\b", re.I)),
    ("lorem", re.compile(r"\blorem\b", re.I)),
    ("test data", re.compile(r"\btest data\b", re.I)),
    ("example company", re.compile(r"\bexample company\b", re.I)),
    ("example learning platform", re.compile(r"\bexample learning platform\b", re.I)),
    ("example university", re.compile(r"\bexample university\b", re.I)),
    ("example project", re.compile(r"\bexample project\b", re.I)),
    ("example.com", re.compile(r"\bexample\.com\b", re.I)),
    ("your name", re.compile(r"\byour name\b", re.I)),
    ("your email", re.compile(r"\byour email\b", re.I)),
    ("insert here", re.compile(r"\binsert here\b", re.I)),
    ("tbd", re.compile(r"\btbd\b", re.I)),
    ("n/a", re.compile(r"(^|\s)n/a($|[\s.,;:])", re.I)),
)
METRIC_PATTERN = re.compile(
    r"\b(?:from\s+)?\d[\d,]*(?:\.\d+)?\s*(?:%|\+|x|ms|s|sec|secs|seconds|minutes|mins|hours|hrs|days|users?|customers?|requests?|chunks?|templates?|endpoints?|screens?|prototypes?|apps?|flows?|apis?|tickets?|deliverables?|documents?|queries?|calls?|dollars?|\$|latency|accuracy|score|revenue|cost)?(?:\s+to\s+\d[\d,]*(?:\.\d+)?\s*%?)?",
    re.I,
)
DATE_PATTERN = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4}\b|\b\d{4}\s*[-–]\s*(?:present|\d{4})\b|\b\d{4}\b",
    re.I,
)
PHONE_PATTERN = re.compile(r"\+?\d[\d\s().-]{7,}\d")
VERSION_PATTERN = re.compile(
    r"\b(?:java|python|node|react|angular)\s*\d+(?:\.\d+)?\b", re.I
)
ALIASES = {
    "openai": "openai api",
    "openai api": "openai api",
    "gemini": "gemini api",
    "gemini api": "gemini api",
    "claude": "claude api",
    "claude api": "claude api",
    "deepseek": "deepseek api",
    "deepseek api": "deepseek api",
    "ollama": "ollama",
    "llm": "llm apis",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "llm api": "llm apis",
    "llm apis": "llm apis",
    "llm apis openai gemini claude": "llm apis",
    "microservice": "microservice basics",
    "microservices": "microservice basics",
    "microservice basics": "microservice basics",
    "rest": "rest apis",
    "rest api": "rest apis",
    "rest apis": "rest apis",
    "postgresql pgvector": "pgvector",
    "pgvector": "pgvector",
    "function calling": "function calling",
    "tool use": "tool calling",
    "tool calling": "tool calling",
    "human approval": "human-in-the-loop review",
    "human review": "human-in-the-loop review",
    "human-in-the-loop review": "human-in-the-loop review",
    "guardrails": "ai guardrails",
    "ai guardrails": "ai guardrails",
    "rag pipelines": "rag",
    "rag pipeline": "rag",
    "rag": "rag",
    "embedding pipelines": "embeddings",
    "embedding pipeline": "embeddings",
    "embeddings": "embeddings",
    "vector db": "vector search",
    "vector database": "vector search",
    "vector databases": "vector search",
    "vector search": "vector search",
}
OVERCONFIDENT_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bextensive experience\b", re.I), "hands-on experience"),
    (re.compile(r"\bproven track record of\b", re.I), "experience"),
    (re.compile(r"\bproven track record\b", re.I), "experience"),
    (re.compile(r"\bexpertise in\b", re.I), "hands-on experience with"),
    (re.compile(r"\bexpert in\b", re.I), "skilled in"),
    (re.compile(r"\bexpert\b", re.I), "experienced"),
    (re.compile(r"\bmastery\b", re.I), "hands-on experience"),
    (re.compile(r"\bworld[- ]class\b", re.I), "strong"),
    (re.compile(r"\badvanced expert\b", re.I), "experienced"),
    (re.compile(r"\bindustry[- ]leading\b", re.I), "well-structured"),
    (re.compile(r"\bproven leader\b", re.I), "hands-on contributor"),
    (re.compile(r"\bproduction[- ]grade\b", re.I), "production-style"),
    (re.compile(r"\benterprise[- ]grade\b", re.I), "backend-focused"),
    (re.compile(r"\bhighly scalable\b", re.I), "reliability-focused"),
    (re.compile(r"\bmission[- ]critical\b", re.I), "reliability-focused"),
    (
        re.compile(r"\bautonomous production deployment\b", re.I),
        "workflow automation",
    ),
)
GENERIC_BULLET_PATTERN = re.compile(
    r"\b(clear technical scope|source-supported impact|worked on|helped with|responsible for)\b",
    re.I,
)
REPEATED_OUTCOME_PATTERN = re.compile(
    r"\b(to improve|to make|to ensure|for better)\s+[^.]+", re.I
)


@dataclass(frozen=True)
class GuardrailResult:
    final_resume: StructuredResume
    guardrail_report: ResumeGuardrailReport


def apply_resume_output_guardrails(
    final_resume: StructuredResume,
    initial_resume: StructuredResume | None,
    master_profile: MasterProfile,
    selected_profile_content: SelectedProfileContent,
    jd_analysis: JDAnalysis,
    settings: JDResumeGenerationSettings,
    review_loop: ResumeReviewLoopResult | None,
) -> GuardrailResult:
    del initial_resume, settings, review_loop
    cleaned = final_resume.model_copy(deep=True)
    source_text = _source_text(master_profile, selected_profile_content)
    supported_terms = _supported_terms(master_profile, selected_profile_content)
    supported_metrics = _metric_set(_extract_metrics(source_text))
    source_metric_claims = _source_metric_claims(source_text)
    supported_companies = _profile_names(master_profile.experience, ["company"])
    supported_schools = _profile_names(master_profile.education, ["institution"])
    supported_projects = _profile_names(master_profile.projects, ["name"])
    supported_certs = _profile_names(master_profile.certifications, ["name", "issuer"])

    placeholder_terms_found = _scan_placeholder_terms(render_resume_markdown(cleaned))
    removed_or_rewritten: list[str] = []
    unsupported_metrics: list[str] = []
    unsupported_skills: list[str] = []
    unsupported_tools: list[str] = []
    unsupported_certifications: list[str] = []
    unsupported_entities: list[str] = []
    removed_duplicates: list[str] = []
    style_adjustments: list[str] = []
    repeated_phrases_removed: list[str] = []
    metric_label_fixes: list[str] = []
    rewritten_bullets: list[str] = []
    fallback_bullets_used: list[str] = []
    rejected_bullets: list[str] = []
    bullet_validation_failures: list[str] = []
    unresolved_issues: list[str] = []
    for warning in cleaned.warnings:
        if warning.startswith("Bullet rewrite accepted: "):
            rewritten_bullets.append(warning.removeprefix("Bullet rewrite accepted: "))
        elif warning.startswith("Bullet rewrite fallback: "):
            fallback_bullets_used.append(
                warning.removeprefix("Bullet rewrite fallback: ")
            )
        elif warning.startswith("Bullet rewrite rejected: "):
            rejected_bullets.append(warning.removeprefix("Bullet rewrite rejected: "))
        elif warning.startswith("Bullet validation failure: "):
            bullet_validation_failures.append(
                warning.removeprefix("Bullet validation failure: ")
            )

    evidence_cards = extract_evidence_cards(master_profile)
    style_adjustments.extend(_sanitize_overconfident_style(cleaned, source_text))
    removed_duplicates.extend(_remove_duplicate_bullets(cleaned))
    metric_label_fixes.extend(_fix_metric_label_drift(cleaned, source_metric_claims))
    metric_validation = validate_metric_usage(
        render_resume_markdown(cleaned), evidence_cards
    )
    metric_label_fixes.extend(metric_validation.metric_label_drifts)
    unsupported_skills.extend(
        _remove_unsupported_skills(cleaned, supported_terms, removed_or_rewritten)
    )
    unsupported_tools.extend(
        _remove_unsupported_project_tools(
            cleaned, supported_terms, removed_or_rewritten
        )
    )
    unsupported_metrics.extend(
        _sanitize_bullets(cleaned, supported_metrics, removed_or_rewritten)
    )
    removed_or_rewritten.extend(_polish_source_backed_bullets(cleaned))
    repeated_phrases_removed.extend(_cleanup_repeated_outcome_phrases(cleaned))
    final_quality = enforce_final_text_quality(cleaned)
    cleaned = final_quality.resume
    removed_or_rewritten.extend(
        f"Repaired malformed final bullet: {item}"
        for item in final_quality.repaired_bullets
    )
    removed_or_rewritten.extend(
        f"Removed malformed final bullet: {item}"
        for item in final_quality.removed_bullets
    )
    removed_duplicates.extend(final_quality.removed_duplicates)
    bullet_validation_failures.extend(final_quality.remaining_malformed)
    unsupported_certifications.extend(
        _remove_placeholder_or_unsupported_certifications(
            cleaned,
            supported_certs,
            removed_or_rewritten,
        )
    )
    unsupported_entities.extend(
        _flag_unsupported_entities(
            cleaned,
            supported_companies,
            supported_schools,
            supported_projects,
        )
    )

    _remove_dummy_from_remaining_text(cleaned, removed_or_rewritten)
    remaining_placeholders = _scan_placeholder_terms(render_resume_markdown(cleaned))
    remaining_unsupported_metrics = []
    for bullet in _all_bullets(cleaned):
        remaining_unsupported_metrics.extend(
            _unsupported_metrics_for_text(bullet.text, supported_metrics)
        )
    jd_only_terms = _jd_only_terms(jd_analysis, supported_terms)
    unsupported_remaining_skills = _resume_terms_present(cleaned, jd_only_terms)
    unsupported_skills.extend(unsupported_remaining_skills)
    remaining_duplicate_count = _count_duplicate_bullets(cleaned)

    if remaining_placeholders:
        unresolved_issues.append(
            "Placeholder/demo content remains: " + ", ".join(remaining_placeholders)
        )
    if remaining_unsupported_metrics:
        unresolved_issues.append(
            "Unsupported generated metrics remain: "
            + ", ".join(remaining_unsupported_metrics)
        )
    if unsupported_remaining_skills:
        unresolved_issues.append(
            "Unsupported JD-only skills remain: "
            + ", ".join(unsupported_remaining_skills)
        )
    if remaining_duplicate_count:
        unresolved_issues.append("Duplicate or redundant bullets remain.")
    if final_quality.remaining_malformed:
        unresolved_issues.append(
            "Malformed internal metadata remains: "
            + ", ".join(final_quality.remaining_malformed)
        )
    remaining_inflated = _remaining_inflated_phrases(cleaned)
    if remaining_inflated:
        unresolved_issues.append(
            "Inflated style wording remains: " + ", ".join(remaining_inflated)
        )

    warnings: list[str] = []
    suggested_actions: list[str] = []
    if placeholder_terms_found:
        warnings.append("Placeholder/demo content was found in the generated resume.")
        suggested_actions.append(
            "Review placeholder/demo items in the Master Profile before applying."
        )
    if unsupported_metrics:
        warnings.append("Some generated metrics were not source-backed.")
        suggested_actions.append(
            "Add real metric evidence to the Master Profile or keep the conservative rewrite."
        )
    if unsupported_skills or unsupported_tools:
        warnings.append("Some JD skills or tools were not source-backed.")
        suggested_actions.append(
            "Keep missing JD skills in gap notes until the Master Profile has evidence."
        )
    if unsupported_certifications or unsupported_entities:
        warnings.append(
            "Some generated entities were not source-backed or looked like placeholders."
        )
        suggested_actions.append(
            "Confirm certifications, companies, schools, and project names before export."
        )

    if removed_duplicates:
        warnings.append("Duplicate or redundant bullets were removed.")
    if style_adjustments:
        warnings.append("Overconfident wording was adjusted to safer language.")
    if repeated_phrases_removed:
        warnings.append("Repeated outcome wording was removed.")
    if metric_label_fixes:
        warnings.append("Metric wording was corrected to match source evidence.")

    application_ready = not (
        remaining_placeholders
        or remaining_unsupported_metrics
        or unsupported_remaining_skills
        or remaining_duplicate_count
        or final_quality.remaining_malformed
    )
    severity = "pass"
    if warnings:
        severity = "warning"
    if (
        remaining_placeholders
        or remaining_unsupported_metrics
        or unsupported_remaining_skills
        or remaining_duplicate_count
        or final_quality.remaining_malformed
    ):
        severity = "block"
        application_ready = False

    report = ResumeGuardrailReport(
        application_ready=application_ready,
        severity=severity,
        placeholder_terms_found=_dedupe(placeholder_terms_found),
        unsupported_metrics=_dedupe(unsupported_metrics),
        unsupported_skills=_dedupe(unsupported_skills),
        unsupported_tools=_dedupe(unsupported_tools),
        unsupported_certifications=_dedupe(unsupported_certifications),
        unsupported_companies_or_schools=_dedupe(unsupported_entities),
        removed_or_rewritten_claims=_dedupe(removed_or_rewritten),
        final_resume_issues=_dedupe(unresolved_issues),
        resolved_generation_issues=_dedupe(
            [
                *removed_or_rewritten,
                *removed_duplicates,
                *style_adjustments,
                *repeated_phrases_removed,
                *metric_label_fixes,
            ]
        ),
        source_review_notes=_dedupe(
            [
                warning
                for warning in warnings
                if warning
                not in {
                    "Some JD skills or tools were not source-backed.",
                    "Some generated metrics were not source-backed.",
                }
            ]
        ),
        strongest_sections=_strongest_sections(cleaned, jd_analysis),
        weakest_sections=_weakest_sections(cleaned),
        removed_duplicates=_dedupe(removed_duplicates),
        repeated_phrases_removed=_dedupe(repeated_phrases_removed),
        rewritten_bullets=_dedupe(rewritten_bullets),
        fallback_bullets_used=_dedupe(fallback_bullets_used),
        rejected_bullets=_dedupe(rejected_bullets),
        bullet_validation_failures=_dedupe(bullet_validation_failures),
        metric_label_fixes=_dedupe(metric_label_fixes),
        style_adjustments=_dedupe(style_adjustments),
        source_backed_claim_count=sum(
            1 for bullet in _all_bullets(cleaned) if bullet.source_evidence
        ),
        unresolved_guardrail_issues=_dedupe(unresolved_issues),
        warnings=_dedupe(warnings),
        suggested_user_actions=_dedupe(suggested_actions),
    )
    return GuardrailResult(final_resume=cleaned, guardrail_report=report)


def _sanitize_overconfident_style(
    resume: StructuredResume, source_text: str = ""
) -> list[str]:
    changes: list[str] = []
    if resume.summary:
        result = sanitize_resume_style(resume.summary, source_text)
        if result.text != resume.summary:
            changes.append(f"Adjusted overconfident summary wording: {resume.summary}")
            resume.summary = result.text
    for bullet in _all_bullets(resume):
        result = sanitize_resume_style(bullet.text, source_text)
        if result.text != bullet.text:
            changes.append(f"Adjusted overconfident bullet wording: {bullet.text}")
            bullet.text = result.text
    return changes


def _replace_overconfident_terms(text: str) -> str:
    return sanitize_resume_style(text).text


def _remove_duplicate_bullets(resume: StructuredResume) -> list[str]:
    removed: list[str] = []
    for bullets in _bullet_lists(resume):
        kept: list[ResumeBulletItem] = []
        for bullet in bullets:
            duplicate_index = _find_duplicate_index(kept, bullet)
            if duplicate_index is None:
                kept.append(bullet)
                continue
            existing = kept[duplicate_index]
            stronger = _stronger_bullet(existing, bullet)
            weaker = bullet if stronger is existing else existing
            kept[duplicate_index] = stronger
            removed.append(weaker.text)
        bullets[:] = kept
    return removed


def _find_duplicate_index(
    kept: list[ResumeBulletItem], candidate: ResumeBulletItem
) -> int | None:
    candidate_norm = _normalize_bullet_claim(candidate.text)
    for index, existing in enumerate(kept):
        existing_norm = _normalize_bullet_claim(existing.text)
        if candidate_norm == existing_norm:
            return index
        if _token_similarity(existing_norm, candidate_norm) >= 0.72:
            return index
    return None


def _stronger_bullet(
    first: ResumeBulletItem, second: ResumeBulletItem
) -> ResumeBulletItem:
    first_score = _bullet_strength(first.text)
    second_score = _bullet_strength(second.text)
    return second if second_score > first_score else first


def _bullet_strength(text: str) -> int:
    return (
        len(set(_claim_tokens(text)))
        + (8 if _extract_metrics(text) else 0)
        + (5 if _has_implementation_detail(text) else 0)
        - (4 if GENERIC_BULLET_PATTERN.search(text) else 0)
    )


def _count_duplicate_bullets(resume: StructuredResume) -> int:
    count = 0
    for bullets in _bullet_lists(resume):
        seen: list[ResumeBulletItem] = []
        for bullet in bullets:
            if _find_duplicate_index(seen, bullet) is None:
                seen.append(bullet)
            else:
                count += 1
    return count


def _polish_source_backed_bullets(resume: StructuredResume) -> list[str]:
    changes: list[str] = []
    for bullet in _all_bullets(resume):
        source = " ".join(bullet.source_evidence)
        combined = f"{bullet.text} {source}".casefold()
        if (
            "source citation" in combined
            or "source citations" in combined
            or "citation display" in combined
        ) and "traceability" not in bullet.text.casefold():
            original = bullet.text
            bullet.text = _append_outcome(
                bullet.text,
                "for source-grounded answers",
            )
            changes.append(f"Polished source-backed bullet: {original}")
        elif (
            "guardrail" in combined
            or "unsupported suggestion" in combined
            or "validation" in combined
        ) and "unsupported" not in bullet.text.casefold():
            original = bullet.text
            bullet.text = _append_outcome(
                bullet.text,
                "to make AI suggestions easier to review before use",
            )
            changes.append(f"Polished source-backed bullet: {original}")
    return changes


def _cleanup_repeated_outcome_phrases(resume: StructuredResume) -> list[str]:
    removed: list[str] = []
    bullets = _all_bullets(resume)
    results = cleanup_repeated_outcome_phrases(bullet.text for bullet in bullets)
    for bullet, result in zip(bullets, results, strict=False):
        if result.text != bullet.text:
            bullet.text = result.text
            removed.extend(result.repeated_phrases_removed)
    return removed


def _normalize_repeated_phrase(phrase: str) -> str:
    return " ".join(_claim_tokens(phrase))


def _fix_metric_label_drift(
    resume: StructuredResume, source_metric_claims: dict[str, set[str]]
) -> list[str]:
    fixes: list[str] = []
    for bullet in _all_bullets(resume):
        for metric in _extract_metrics(bullet.text):
            number = _metric_number_key(metric)
            source_concepts = source_metric_claims.get(number)
            if not source_concepts:
                continue
            generated_concept = _metric_concept(bullet.text, metric)
            if any(
                _metric_concepts_compatible(generated_concept, source_concept)
                for source_concept in source_concepts
            ):
                continue
            source_concept = sorted(source_concepts, key=len, reverse=True)[0]
            original = bullet.text
            bullet.text = _replace_metric_concept(
                bullet.text, metric, generated_concept, source_concept
            )
            if bullet.text != original:
                fixes.append(
                    f"Corrected metric label near {metric}: {generated_concept} -> {source_concept}"
                )
    return fixes


def _append_outcome(text: str, outcome: str) -> str:
    clean = text.strip().rstrip(".")
    if clean.casefold().endswith(outcome.casefold()):
        return f"{clean}."
    return f"{clean} {outcome}."


def _sanitize_bullets(
    resume: StructuredResume,
    supported_metrics: set[str],
    removed_or_rewritten: list[str],
) -> list[str]:
    unsupported: list[str] = []
    for bullet in _all_bullets(resume):
        metrics = _unsupported_metrics_for_text(bullet.text, supported_metrics)
        if metrics:
            unsupported.extend(metrics)
            original = bullet.text
            bullet.text = _remove_metrics_from_bullet(bullet.text, metrics)
            if bullet.text != original:
                removed_or_rewritten.append(
                    f"Rewrote unsupported metric bullet: {original}"
                )
        if re.search(r"\bdummy\b", bullet.text, re.I):
            original = bullet.text
            bullet.text = re.sub(r"\bdummy\s+", "", bullet.text, flags=re.I)
            bullet.text = re.sub(r"\s{2,}", " ", bullet.text).strip()
            if bullet.text != original:
                removed_or_rewritten.append(
                    f"Removed demo wording from bullet: {original}"
                )
    return unsupported


def _remove_unsupported_skills(
    resume: StructuredResume,
    supported_terms: set[str],
    removed_or_rewritten: list[str],
) -> list[str]:
    unsupported: list[str] = []
    for group in resume.skills:
        kept = []
        for skill in group.skills:
            if is_supported_term(skill, supported_terms):
                kept.append(skill)
            else:
                unsupported.append(skill)
                removed_or_rewritten.append(
                    f"Removed unsupported skill from Skills section: {skill}"
                )
        group.skills = kept
    return unsupported


def _remove_unsupported_project_tools(
    resume: StructuredResume,
    supported_terms: set[str],
    removed_or_rewritten: list[str],
) -> list[str]:
    unsupported: list[str] = []
    for project in resume.projects:
        kept = []
        for tool in project.technologies:
            if is_supported_term(tool, supported_terms):
                kept.append(tool)
            else:
                unsupported.append(tool)
                removed_or_rewritten.append(
                    f"Removed unsupported project tool from {project.name}: {tool}"
                )
        project.technologies = kept
    return unsupported


def _remove_placeholder_or_unsupported_certifications(
    resume: StructuredResume,
    supported_certs: set[str],
    removed_or_rewritten: list[str],
) -> list[str]:
    unsupported: list[str] = []
    kept = []
    for cert in resume.certifications:
        cert_text = " ".join(
            part
            for part in [cert.name, cert.issuer, cert.date, cert.credential_url]
            if part
        )
        normalized_name = _normalize_entity(cert.name)
        normalized_issuer = _normalize_entity(cert.issuer or "")
        if _scan_placeholder_terms(cert_text):
            unsupported.append(cert.name)
            removed_or_rewritten.append(
                f"Removed placeholder-looking certification: {cert.name}"
            )
            continue
        if (
            normalized_name not in supported_certs
            and normalized_issuer not in supported_certs
        ):
            unsupported.append(cert.name)
            removed_or_rewritten.append(
                f"Removed unsupported certification: {cert.name}"
            )
            continue
        kept.append(cert)
    resume.certifications = kept
    return unsupported


def _flag_unsupported_entities(
    resume: StructuredResume,
    supported_companies: set[str],
    supported_schools: set[str],
    supported_projects: set[str],
) -> list[str]:
    unsupported: list[str] = []
    for item in resume.experience:
        if item.company and _normalize_entity(item.company) not in supported_companies:
            unsupported.append(item.company)
    for item in resume.education:
        if _normalize_entity(item.institution) not in supported_schools:
            unsupported.append(item.institution)
    for item in resume.projects:
        if _normalize_entity(item.name) not in supported_projects:
            unsupported.append(item.name)
    return unsupported


def _remove_dummy_from_remaining_text(
    resume: StructuredResume, removed_or_rewritten: list[str]
) -> None:
    if resume.summary and re.search(r"\bdummy\b", resume.summary, re.I):
        original = resume.summary
        resume.summary = re.sub(r"\bdummy\s+", "", resume.summary, flags=re.I)
        resume.summary = re.sub(r"\s{2,}", " ", resume.summary).strip()
        removed_or_rewritten.append(f"Removed demo wording from summary: {original}")
    for section in resume.extra_sections:
        updated = []
        for item in section.items:
            if re.search(r"\bdummy\b", item, re.I):
                original = item
                item = re.sub(r"\bdummy\s+", "", item, flags=re.I)
                item = re.sub(r"\s{2,}", " ", item).strip()
                removed_or_rewritten.append(
                    f"Removed demo wording from extra section: {original}"
                )
            updated.append(item)
        section.items = updated
    for group in resume.skills:
        updated_skills = []
        for skill in group.skills:
            updated = re.sub(r"\bdummy\s+", "", skill, flags=re.I).strip()
            if updated != skill:
                removed_or_rewritten.append(f"Removed demo wording from skill: {skill}")
            if updated:
                updated_skills.append(updated)
        group.skills = updated_skills
    for project in resume.projects:
        if re.search(r"\bdummy\b", project.name, re.I):
            original = project.name
            project.name = re.sub(r"\bdummy\s+", "", project.name, flags=re.I).strip()
            removed_or_rewritten.append(
                f"Removed demo wording from project name: {original}"
            )
        updated_tech = []
        for technology in project.technologies:
            updated = re.sub(r"\bdummy\s+", "", technology, flags=re.I).strip()
            if updated != technology:
                removed_or_rewritten.append(
                    f"Removed demo wording from project technology: {technology}"
                )
            if updated:
                updated_tech.append(updated)
        project.technologies = updated_tech


def _unsupported_metrics_for_text(text: str, supported_metrics: set[str]) -> list[str]:
    unsupported: list[str] = []
    for metric in _extract_metrics(text):
        normalized = _normalize_metric(metric)
        if not normalized:
            continue
        if normalized not in supported_metrics:
            unsupported.append(metric)
    return unsupported


def _extract_metrics(text: str) -> list[str]:
    metrics: list[str] = []
    for match in METRIC_PATTERN.finditer(text):
        metric = match.group(0).strip()
        if not metric or _is_non_metric_number(metric, text):
            continue
        metrics.append(metric)
    return metrics


def _remove_metrics_from_bullet(text: str, metrics: Iterable[str]) -> str:
    rewritten = text
    for metric in sorted(metrics, key=len, reverse=True):
        rewritten = re.sub(re.escape(metric), "", rewritten, flags=re.I)
    rewritten = re.sub(
        r"\bby\s+(?:through|using|with)\b", "through", rewritten, flags=re.I
    )
    rewritten = re.sub(r"\bfrom\s+to\b", "", rewritten, flags=re.I)
    rewritten = re.sub(r"\b(for|by|from|to)\s*\.", ".", rewritten, flags=re.I)
    rewritten = re.sub(r"\s{2,}", " ", rewritten)
    rewritten = re.sub(r"\s+([,.;:])", r"\1", rewritten).strip(" ,")
    return rewritten or text


def _is_non_metric_number(metric: str, full_text: str) -> bool:
    if DATE_PATTERN.fullmatch(metric.strip()):
        return True
    if PHONE_PATTERN.search(metric):
        return True
    if VERSION_PATTERN.search(full_text):
        return True
    return False


def _source_metric_claims(source_text: str) -> dict[str, set[str]]:
    claims: dict[str, set[str]] = {}
    for sentence in re.split(r"(?<=[.!?])\s+|\n", source_text):
        for metric in _extract_metrics(sentence):
            number = _metric_number_key(metric)
            concept = _metric_concept(sentence, metric)
            if number and concept:
                claims.setdefault(number, set()).add(concept)
    return claims


def _metric_number_key(metric: str) -> str:
    match = re.search(r"\d[\d,]*(?:\.\d+)?(?:\s*%|\+)?", metric)
    if not match:
        return ""
    return re.sub(r"[\s,]", "", match.group(0).casefold())


def _metric_concept(text: str, metric: str) -> str:
    metric_index = text.casefold().find(metric.casefold())
    if metric_index < 0:
        metric_index = 0
    before = text[:metric_index]
    if re.search(r"\bby\s*$|\bfrom\s*$", before, re.I):
        before = before[: before.lower().rfind(" ")]
    tokens = _claim_tokens(before)[-5:]
    concept_tokens = [
        token
        for token in tokens
        if token
        not in {
            "improved",
            "increased",
            "reduced",
            "achieved",
            "boosted",
            "raised",
            "from",
            "rate",
        }
    ]
    return " ".join(concept_tokens[-4:]) or " ".join(tokens)


def _metric_concepts_compatible(generated: str, source: str) -> bool:
    generated_tokens = set(_claim_tokens(generated))
    source_tokens = set(_claim_tokens(source))
    if not generated_tokens or not source_tokens:
        return False
    incompatible_pairs = [
        ({"grounding"}, {"precision"}),
        ({"latency"}, {"throughput"}),
        ({"completion"}, {"accuracy"}),
        ({"validity"}, {"accuracy"}),
        ({"unsupported"}, {"hallucination"}),
    ]
    for left, right in incompatible_pairs:
        if (generated_tokens & left and source_tokens & right) or (
            generated_tokens & right and source_tokens & left
        ):
            return False
    return (
        bool(generated_tokens & source_tokens)
        or _token_similarity(" ".join(generated_tokens), " ".join(source_tokens)) >= 0.5
    )


def _replace_metric_concept(
    text: str, metric: str, generated_concept: str, source_concept: str
) -> str:
    if generated_concept and generated_concept in text.casefold():
        return re.sub(
            re.escape(generated_concept),
            source_concept,
            text,
            count=1,
            flags=re.I,
        )
    metric_index = text.casefold().find(metric.casefold())
    if metric_index <= 0:
        return text
    prefix = text[:metric_index]
    suffix = text[metric_index:]
    replaced_prefix = re.sub(
        r"([A-Za-z][A-Za-z -]{0,80}?)(\s+(?:by|from)\s*)$",
        lambda match: f"{source_concept}{match.group(2)}",
        prefix,
        count=1,
    )
    return replaced_prefix + suffix


def _remaining_inflated_phrases(resume: StructuredResume) -> list[str]:
    return find_inflated_phrases(render_resume_markdown(resume))


def _strongest_sections(resume: StructuredResume, analysis: JDAnalysis) -> list[str]:
    sections: list[str] = []
    jd_terms = {term.casefold() for term in analysis.keywords}
    if any(
        term
        in " ".join(
            skill for group in resume.skills for skill in group.skills
        ).casefold()
        for term in jd_terms
    ):
        sections.append("Skills")
    if resume.projects and any(
        _has_implementation_detail(bullet.text)
        for project in resume.projects
        for bullet in project.bullets
    ):
        sections.append("Projects")
    if resume.experience and any(
        _has_implementation_detail(bullet.text)
        for item in resume.experience
        for bullet in item.bullets
    ):
        sections.append("Experience")
    return sections[:3]


def _weakest_sections(resume: StructuredResume) -> list[str]:
    weak: list[str] = []
    if not resume.summary or len(resume.summary.split()) < 8:
        weak.append("Summary")
    if any(
        GENERIC_BULLET_PATTERN.search(bullet.text) for bullet in _all_bullets(resume)
    ):
        weak.append("Generic bullets")
    if not resume.projects:
        weak.append("Projects")
    return weak


def _has_implementation_detail(text: str) -> bool:
    return bool(
        re.search(
            r"\b(api|rest|sql|query|database|pipeline|rag|embedding|vector|endpoint|validation|mobile|flutter|backend|service|retrieval|memory|guardrail|citation)\b",
            text,
            re.I,
        )
    )


def _normalize_bullet_claim(text: str) -> str:
    return " ".join(sorted(set(_claim_tokens(text))))


def _claim_tokens(text: str) -> list[str]:
    stopwords = {
        "and",
        "the",
        "with",
        "using",
        "for",
        "through",
        "clear",
        "technical",
        "scope",
        "source",
        "supported",
        "impact",
        "a",
        "an",
        "to",
        "of",
        "in",
        "on",
        "by",
    }
    return [
        token
        for token in re.findall(r"[a-z0-9+#.]+", text.casefold())
        if len(token) > 2 and token not in stopwords
    ]


def _token_similarity(first: str, second: str) -> float:
    first_tokens = set(first.split())
    second_tokens = set(second.split())
    if not first_tokens or not second_tokens:
        return 0.0
    return len(first_tokens & second_tokens) / len(first_tokens | second_tokens)


def _metric_set(metrics: list[str]) -> set[str]:
    return {
        _normalize_metric(metric) for metric in metrics if _normalize_metric(metric)
    }


def _normalize_metric(metric: str) -> str:
    normalized = metric.casefold()
    normalized = re.sub(r"\bdummy\b", "", normalized)
    normalized = re.sub(r"[, ]+", "", normalized)
    return normalized.strip()


def _scan_placeholder_terms(text: str) -> list[str]:
    found: list[str] = []
    for label, pattern in PLACEHOLDER_PATTERNS:
        if pattern.search(text):
            found.append(label)
    return found


def _source_text(profile: MasterProfile, selected: SelectedProfileContent) -> str:
    return "\n".join(
        [
            profile.model_dump_json(),
            *selected.selected_profile_facts,
            *[str(item) for item in selected.selected_experience],
            *[str(item) for item in selected.selected_projects],
            *[str(item) for item in selected.selected_certifications],
        ]
    )


def _supported_terms(
    profile: MasterProfile, selected: SelectedProfileContent
) -> set[str]:
    terms = [item for values in profile.skills.values() for item in values]
    terms.extend(selected.selected_skills)
    for project in profile.projects:
        terms.extend(str(item) for item in project.tech_stack)
    for experience in profile.experience:
        terms.extend(str(item) for item in experience.tools)
    for cert in profile.certifications:
        terms.extend(str(item) for item in cert.skills)
    return expand_supported_terms(terms)


def _jd_only_terms(analysis: JDAnalysis, supported_terms: set[str]) -> set[str]:
    terms = [
        *analysis.required_skills,
        *analysis.preferred_skills,
        *analysis.tools_platforms_frameworks,
    ]
    unsupported: set[str] = set()
    for term in terms:
        unsupported.update(unsupported_term_components(term, supported_terms))
    return unsupported


def _resume_terms_present(resume: StructuredResume, terms: set[str]) -> list[str]:
    text = render_resume_markdown(resume)
    return [term for term in terms if re.search(rf"\b{re.escape(term)}\b", text, re.I)]


def _profile_names(items: list, keys: list[str]) -> set[str]:
    names: set[str] = set()
    for item in items:
        for key in keys:
            value = getattr(item, key, None)
            if value:
                names.add(_normalize_entity(str(value)))
    return names


def _normalize_term(term: str) -> str:
    return normalize_term(term)


def _normalize_entity(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold().strip())


def _all_bullets(resume: StructuredResume) -> list[ResumeBulletItem]:
    return [
        bullet
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
    ]


def _bullet_lists(resume: StructuredResume) -> list[list[ResumeBulletItem]]:
    return [item.bullets for item in [*resume.experience, *resume.projects]]


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if not item:
            continue
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result
