import json
import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any

from app.ai.base import AIProviderError, BaseAIProvider
from app.schemas.generated_resume import GeneratedResumeVersion, ResumeBulletItem
from app.schemas.job_target import (
    JDAnalysis,
    JDResumeGenerationSettings,
    JobTarget,
    ProviderRewriteReport,
    SelectedProfileContent,
)
from app.schemas.master_profile import MasterProfile
from app.services.resume_bullet_rewriter import (
    BulletRewriteInput,
    build_bullet_rewrite_prompt,
    rewrite_bullet_with_evidence,
)
from app.services.resume_evidence_cards import EvidenceCard, extract_evidence_cards
from app.services.jd_resume_generator import BulletRewriteJob
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_text_validator import validate_resume_text
from app.services.resume_writing_policy import INFLATED_PHRASES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderRewriteResult:
    version: GeneratedResumeVersion
    report: ProviderRewriteReport


@dataclass(frozen=True)
class PrecomputedBulletRewriteResult:
    llm_outputs_by_key: dict[str, str]
    ai_bullet_status_by_key: dict[str, str]
    ai_bullet_diagnostics_by_key: dict[str, str]
    report: ProviderRewriteReport


@dataclass(frozen=True)
class _RewriteTarget:
    key: str
    section_type: str
    section_context: str
    current_text: str
    source_cards: list[EvidenceCard] = field(default_factory=list)


async def precompute_bullet_rewrite_outputs(
    *,
    jobs: list[BulletRewriteJob],
    provider: BaseAIProvider | None,
    missing_configuration_reason: str | None = None,
) -> PrecomputedBulletRewriteResult:
    if provider is None:
        return _precompute_fallback("Provider rewrite skipped: unknown provider.")
    if provider.name == "mock":
        return _precompute_fallback(
            "Provider rewrite skipped: mock provider uses deterministic fallback."
        )
    if missing_configuration_reason:
        return _precompute_fallback(missing_configuration_reason)
    if not jobs:
        return _precompute_fallback("Provider rewrite skipped: no rewrite targets.")

    llm_outputs_by_key: dict[str, str] = {}
    status_by_key: dict[str, str] = {}
    diagnostics_by_key: dict[str, str] = {}
    failed_reasons: list[str] = []
    logger.info(
        "provider_bullet_precompute_started provider=%s model=%s jobs=%s",
        provider.name,
        provider.model_name or "",
        len(jobs),
    )
    started = time.perf_counter()
    for job in jobs:
        payload = replace(
            job.payload,
            provider=provider.name,
            model=provider.model_name,
        )
        try:
            response = await provider.generate(build_bullet_rewrite_prompt(payload))
            llm_outputs_by_key[job.key] = _provider_text(response)
            status_by_key[job.key] = "generated"
        except Exception as exc:
            reason = str(exc)[:240]
            failed_reasons.append(reason)
            status_by_key[job.key] = "fallback_used"
            diagnostics_by_key[job.key] = (
                "provider_timeout"
                if isinstance(exc, TimeoutError)
                else "provider_error"
            )
            logger.warning(
                "provider_bullet_precompute_failed provider=%s model=%s key=%s reason=%s",
                provider.name,
                provider.model_name or "",
                job.key,
                reason,
            )
    duration_ms = round((time.perf_counter() - started) * 1000)
    logger.info(
        "provider_bullet_precompute_finished provider=%s model=%s duration_ms=%s outputs=%s failures=%s",
        provider.name,
        provider.model_name or "",
        duration_ms,
        len(llm_outputs_by_key),
        len(failed_reasons),
    )
    return PrecomputedBulletRewriteResult(
        llm_outputs_by_key=llm_outputs_by_key,
        ai_bullet_status_by_key=status_by_key,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
        report=ProviderRewriteReport(
            provider_rewrite_attempted=True,
            provider_rewrite_used=bool(llm_outputs_by_key),
            provider_rewrite_failed_reason=None
            if llm_outputs_by_key
            else (
                failed_reasons[0]
                if failed_reasons
                else "Provider output was not usable."
            ),
            fallback_bullets_used=[
                key
                for key, status in status_by_key.items()
                if status == "fallback_used"
            ],
            validation_failures=list(dict.fromkeys(failed_reasons)),
        ),
    )


def provider_rewrite_report_from_statuses(
    *,
    initial_report: ProviderRewriteReport,
    ai_bullet_status_by_key: dict[str, str],
    ai_bullet_diagnostics_by_key: dict[str, str] | None = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    total_bullet_jobs: int | None = None,
    late_provider_rewrite_skipped: bool = False,
) -> ProviderRewriteReport:
    diagnostics_by_key = ai_bullet_diagnostics_by_key or {}
    total_jobs = (
        total_bullet_jobs
        if total_bullet_jobs is not None
        else len(ai_bullet_status_by_key)
    )
    fallback = [
        key
        for key, status in ai_bullet_status_by_key.items()
        if status == "fallback_used"
    ]
    rejected = [
        key for key, status in ai_bullet_status_by_key.items() if status == "rejected"
    ]
    used = any(
        status in {"accepted", "repaired"}
        for status in ai_bullet_status_by_key.values()
    )
    fallback_keys = [
        key
        for key in ai_bullet_status_by_key
        if ai_bullet_status_by_key.get(key) == "fallback_used"
        or diagnostics_by_key.get(key)
        in {
            "deterministic_fallback",
            "provider_error",
            "provider_timeout",
            "invalid_json",
            "validation_failed",
            "section_boundary_rejected",
        }
    ]
    rejected_keys = [
        key
        for key in ai_bullet_status_by_key
        if ai_bullet_status_by_key.get(key) == "rejected"
        or diagnostics_by_key.get(key) == "section_boundary_rejected"
    ]
    provider_error_count = sum(
        1 for reason in diagnostics_by_key.values() if reason == "provider_error"
    )
    provider_timeout_count = sum(
        1 for reason in diagnostics_by_key.values() if reason == "provider_timeout"
    )
    invalid_json_count = sum(
        1 for reason in diagnostics_by_key.values() if reason == "invalid_json"
    )
    validation_failed_count = sum(
        1 for reason in diagnostics_by_key.values() if reason == "validation_failed"
    )
    section_boundary_rejected_count = sum(
        1
        for reason in diagnostics_by_key.values()
        if reason == "section_boundary_rejected"
    )
    deterministic_fallback_count = sum(
        1
        for key, status in ai_bullet_status_by_key.items()
        if status == "fallback_used"
        or diagnostics_by_key.get(key)
        in {
            "deterministic_fallback",
            "provider_error",
            "provider_timeout",
            "invalid_json",
            "validation_failed",
            "section_boundary_rejected",
        }
    )
    return initial_report.model_copy(
        update={
            "provider_rewrite_used": used,
            "provider_rewrite_failed_reason": None
            if used
            else initial_report.provider_rewrite_failed_reason
            or "Provider output was not usable.",
            "fallback_bullets_used": list(
                dict.fromkeys([*initial_report.fallback_bullets_used, *fallback])
            ),
            "rejected_bullets": list(
                dict.fromkeys([*initial_report.rejected_bullets, *rejected])
            ),
            "ai_primary_attempted": initial_report.provider_rewrite_attempted,
            "ai_primary_used": used,
            "provider_name": provider_name,
            "model_name": model_name,
            "total_bullet_jobs": total_jobs,
            "ai_primary_success_count": sum(
                1
                for status in ai_bullet_status_by_key.values()
                if status in {"accepted", "repaired"}
            ),
            "deterministic_fallback_count": deterministic_fallback_count,
            "provider_error_count": provider_error_count,
            "provider_timeout_count": provider_timeout_count,
            "invalid_json_count": invalid_json_count,
            "validation_failed_count": validation_failed_count,
            "section_boundary_rejected_count": section_boundary_rejected_count,
            "fallback_bullet_keys": list(dict.fromkeys(fallback_keys)),
            "rejected_bullet_keys": list(dict.fromkeys(rejected_keys)),
            "late_provider_rewrite_skipped": late_provider_rewrite_skipped,
        }
    )


def _precompute_fallback(reason: str) -> PrecomputedBulletRewriteResult:
    return PrecomputedBulletRewriteResult(
        llm_outputs_by_key={},
        ai_bullet_status_by_key={},
        ai_bullet_diagnostics_by_key={},
        report=ProviderRewriteReport(
            provider_rewrite_attempted=False,
            provider_rewrite_used=False,
            provider_rewrite_failed_reason=reason,
        ),
    )


async def apply_provider_rewrite(
    *,
    version: GeneratedResumeVersion,
    profile: MasterProfile,
    target: JobTarget,
    analysis: JDAnalysis,
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
    provider: BaseAIProvider | None,
    missing_configuration_reason: str | None = None,
) -> ProviderRewriteResult:
    if provider is None:
        return _with_warning(version, "Provider rewrite skipped: unknown provider.")
    if provider.name == "mock":
        return _with_warning(
            version,
            "Provider rewrite skipped: mock provider uses deterministic fallback.",
        )
    if missing_configuration_reason:
        return _with_warning(version, missing_configuration_reason)
    if version.structured_resume is None:
        return _with_warning(
            version, "Provider rewrite skipped: missing structured resume."
        )

    evidence_cards = extract_evidence_cards(profile)
    targets = _rewrite_targets(version, evidence_cards)
    if not targets:
        return _with_warning(version, "Provider rewrite skipped: no rewrite targets.")

    prompt = _provider_rewrite_prompt(
        target=target,
        analysis=analysis,
        selected=selected,
        settings=settings,
        provider=provider,
        targets=targets,
    )
    logger.info(
        "provider_rewrite_started provider=%s model=%s targets=%s",
        provider.name,
        provider.model_name or "",
        len(targets),
    )
    started = time.perf_counter()
    try:
        response = await provider.generate(prompt)
        raw_text = _provider_text(response)
        parsed = _parse_provider_payload(raw_text)
    except Exception as exc:
        reason = str(exc)[:240]
        logger.warning(
            "provider_rewrite_failed provider=%s model=%s reason=%s",
            provider.name,
            provider.model_name or "",
            reason,
        )
        logger.info(
            "provider_rewrite_fallback_used provider=%s model=%s",
            provider.name,
            provider.model_name or "",
        )
        return _with_warning(
            version,
            f"Provider failed, fallback used: {reason}",
            attempted=True,
            failed_reason=reason,
        )

    rewritten = version.model_copy(deep=True)
    assert rewritten.structured_resume is not None
    fallback_bullets: list[str] = []
    rejected_bullets: list[str] = []
    validation_failures: list[str] = []
    used = False

    summary = parsed.get("summary")
    if isinstance(summary, str) and summary.strip():
        summary_text = summary.strip()
        summary_report = validate_resume_text(summary_text, evidence_cards)
        if (
            not summary_report.unsupported_skills
            and not summary_report.unsupported_tools
            and not summary_report.unsupported_metrics
            and not summary_report.inflated_phrases
        ):
            rewritten.structured_resume.summary = summary_text
            used = True
        else:
            validation_failures.append("summary: unsupported or inflated provider text")

    bullets_by_key = parsed.get("bullets")
    if not isinstance(bullets_by_key, dict):
        validation_failures.append("provider JSON missing bullets object")
        bullets_by_key = {}

    for item_index, item in enumerate(rewritten.structured_resume.experience):
        for bullet_index, bullet in enumerate(item.bullets):
            key = f"experience.{item_index}.bullets.{bullet_index}"
            target_payload = next(
                (entry for entry in targets if entry.key == key), None
            )
            output = bullets_by_key.get(key)
            updated = _validated_provider_bullet(
                output,
                target_payload,
                bullet.text,
                target,
                analysis,
                settings,
                provider,
            )
            if updated.rewrite_status == "rejected" or not updated.bullet_text:
                rejected_bullets.append(key)
                validation_failures.extend(updated.validation_report.get("issues", []))
                continue
            if updated.rewrite_status == "fallback_used":
                fallback_bullets.append(key)
                validation_failures.extend(_validation_issue_values(updated))
            elif updated.rewrite_status in {"accepted", "repaired"}:
                used = True
            item.bullets[bullet_index] = _resume_bullet(updated, bullet)

    for item_index, item in enumerate(rewritten.structured_resume.projects):
        for bullet_index, bullet in enumerate(item.bullets):
            key = f"projects.{item_index}.bullets.{bullet_index}"
            target_payload = next(
                (entry for entry in targets if entry.key == key), None
            )
            output = bullets_by_key.get(key)
            updated = _validated_provider_bullet(
                output,
                target_payload,
                bullet.text,
                target,
                analysis,
                settings,
                provider,
            )
            if updated.rewrite_status == "rejected" or not updated.bullet_text:
                rejected_bullets.append(key)
                validation_failures.extend(updated.validation_report.get("issues", []))
                continue
            if updated.rewrite_status == "fallback_used":
                fallback_bullets.append(key)
                validation_failures.extend(_validation_issue_values(updated))
            elif updated.rewrite_status in {"accepted", "repaired"}:
                used = True
            item.bullets[bullet_index] = _resume_bullet(updated, bullet)

    rewritten = rewritten.model_copy(
        update={
            "generated_resume_markdown": render_resume_markdown(
                rewritten.structured_resume
            ),
            "warnings": [
                *version.warnings,
                f"Provider rewrite attempted: {provider.name} {provider.model_name}".strip(),
                *[f"Provider rewrite fallback: {item}" for item in fallback_bullets],
                *[f"Provider rewrite rejected: {item}" for item in rejected_bullets],
                *[
                    f"Provider rewrite validation failure: {item}"
                    for item in validation_failures
                ],
            ],
        }
    )
    duration_ms = round((time.perf_counter() - started) * 1000)
    logger.info(
        "provider_rewrite_finished provider=%s model=%s duration_ms=%s used=%s fallback_count=%s rejected_count=%s",
        provider.name,
        provider.model_name or "",
        duration_ms,
        used,
        len(fallback_bullets),
        len(rejected_bullets),
    )
    if fallback_bullets or not used:
        logger.info(
            "provider_rewrite_fallback_used provider=%s model=%s",
            provider.name,
            provider.model_name or "",
        )
    return ProviderRewriteResult(
        version=rewritten,
        report=ProviderRewriteReport(
            provider_rewrite_attempted=True,
            provider_rewrite_used=used,
            provider_rewrite_failed_reason=None
            if used
            else "Provider output was not usable.",
            fallback_bullets_used=fallback_bullets,
            rejected_bullets=rejected_bullets,
            validation_failures=list(dict.fromkeys(validation_failures)),
        ),
    )


def _with_warning(
    version: GeneratedResumeVersion,
    reason: str,
    *,
    attempted: bool = False,
    failed_reason: str | None = None,
) -> ProviderRewriteResult:
    return ProviderRewriteResult(
        version=version.model_copy(
            update={
                "warnings": [*version.warnings, f"Provider rewrite fallback: {reason}"]
            }
        ),
        report=ProviderRewriteReport(
            provider_rewrite_attempted=attempted,
            provider_rewrite_used=False,
            provider_rewrite_failed_reason=failed_reason or reason,
        ),
    )


def _rewrite_targets(
    version: GeneratedResumeVersion, evidence_cards: list[EvidenceCard]
) -> list[_RewriteTarget]:
    if version.structured_resume is None:
        return []
    targets: list[_RewriteTarget] = []
    for item_index, item in enumerate(version.structured_resume.experience):
        for bullet_index, bullet in enumerate(item.bullets):
            cards = _cards_for_bullet(evidence_cards, bullet)
            targets.append(
                _RewriteTarget(
                    key=f"experience.{item_index}.bullets.{bullet_index}",
                    section_type="experience",
                    section_context=" ".join(
                        part for part in [item.title, item.company or ""] if part
                    ),
                    current_text=bullet.text,
                    source_cards=cards,
                )
            )
    for item_index, item in enumerate(version.structured_resume.projects):
        for bullet_index, bullet in enumerate(item.bullets):
            cards = _cards_for_bullet(evidence_cards, bullet)
            targets.append(
                _RewriteTarget(
                    key=f"projects.{item_index}.bullets.{bullet_index}",
                    section_type="project",
                    section_context=item.name,
                    current_text=bullet.text,
                    source_cards=cards,
                )
            )
    return targets


def _provider_rewrite_prompt(
    *,
    target: JobTarget,
    analysis: JDAnalysis,
    selected: SelectedProfileContent,
    settings: JDResumeGenerationSettings,
    provider: BaseAIProvider,
    targets: list[_RewriteTarget],
) -> str:
    cards = list(
        {card.id: card for item in targets for card in item.source_cards}.values()
    )
    payload = {
        "task": "Polish evidence-backed resume summary and bullets only.",
        "provider": provider.name,
        "model": provider.model_name,
        "target_role": target.title or analysis.role_category,
        "jd_summary": {
            "role_category": analysis.role_category,
            "seniority": analysis.seniority_signal,
            "required_skills": analysis.required_skills,
            "preferred_skills": analysis.preferred_skills,
            "keywords": analysis.keywords,
        },
        "allowed_skills": selected.selected_skills,
        "allowed_tools": sorted({tool for card in cards for tool in card.tools}),
        "allowed_metrics": [
            {
                "number_text": metric.number_text,
                "metric_label": metric.metric_label,
                "source_card_id": metric.source_card_id,
            }
            for card in cards
            for metric in card.metrics
        ],
        "forbidden_phrases": list(INFLATED_PHRASES),
        "hard_rules": [
            "Use only supplied evidence cards.",
            "Do not add new facts, skills, tools, metrics, companies, dates, or outcomes.",
            "Return strict JSON only.",
            "Bullet values must be objects matching the required bullet JSON shape.",
            "If evidence is insufficient for a bullet, return an empty bullet_text and risk_flags.",
        ],
        "required_json_shape": {
            "summary": "One concise summary using only supported evidence.",
            "bullets": {
                "experience.0.bullets.0": {
                    "bullet_text": "...",
                    "used_source_card_ids": ["..."],
                    "used_skills": ["..."],
                    "used_tools": ["..."],
                    "used_metrics": ["..."],
                    "added_claims": [],
                    "risk_flags": [],
                }
            },
        },
        "targets": [
            {
                "key": item.key,
                "section_type": item.section_type,
                "section_context": item.section_context,
                "current_text": item.current_text,
                "bullet_prompt_contract": json.loads(
                    build_bullet_rewrite_prompt(
                        BulletRewriteInput(
                            target_role=target.title or analysis.role_category,
                            job_title=target.title,
                            company=target.company or None,
                            section_type=item.section_type,  # type: ignore[arg-type]
                            section_context=item.section_context,
                            source_evidence_cards=item.source_cards,
                            original_bullet=item.current_text,
                            generation_settings=settings,
                            jd_analysis=analysis,
                            provider=provider.name,
                            model=provider.model_name,
                        )
                    )
                ),
            }
            for item in targets
        ],
    }
    return json.dumps(payload, indent=2)


def _provider_text(response: dict[str, Any]) -> str:
    if "choices" in response:
        return str(response["choices"][0]["message"]["content"])
    if "candidates" in response:
        text = response["candidates"][0]["content"]["parts"][0]["text"]
        return text if isinstance(text, str) else json.dumps(text)
    if "text" in response:
        return str(response["text"])
    raise AIProviderError("Provider response did not include generated text.")


def _parse_provider_payload(raw_text: str) -> dict[str, Any]:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise AIProviderError("Provider rewrite returned non-JSON output.") from exc
    if not isinstance(payload, dict):
        raise AIProviderError("Provider rewrite JSON must be an object.")
    return payload


def _validated_provider_bullet(
    output: Any,
    target_payload: _RewriteTarget | None,
    fallback_text: str,
    target: JobTarget,
    analysis: JDAnalysis,
    settings: JDResumeGenerationSettings,
    provider: BaseAIProvider,
):
    if target_payload is None:
        output = None
        cards: list[EvidenceCard] = []
        section_type = "experience"
        context = ""
    else:
        cards = target_payload.source_cards
        section_type = target_payload.section_type
        context = target_payload.section_context
    return rewrite_bullet_with_evidence(
        BulletRewriteInput(
            target_role=target.title or analysis.role_category,
            job_title=target.title,
            company=target.company or None,
            section_type=section_type,  # type: ignore[arg-type]
            section_context=context,
            source_evidence_cards=cards,
            original_bullet=fallback_text,
            max_length_chars=190 if settings.content_density == "concise" else 230,
            generation_settings=settings,
            jd_analysis=analysis,
            provider=provider.name,
            model=provider.model_name,
        ),
        json.dumps(output) if isinstance(output, dict) else None,
    )


def _resume_bullet(output, fallback: ResumeBulletItem) -> ResumeBulletItem:
    return ResumeBulletItem(
        text=output.bullet_text,
        source_evidence=fallback.source_evidence,
        source_ids=output.used_source_card_ids or fallback.source_ids,
        confidence=fallback.confidence,
        needs_user_metric=fallback.needs_user_metric,
    )


def _validation_issue_values(output) -> list[str]:
    values: list[str] = []
    for item in output.validation_report.values():
        if isinstance(item, list):
            values.extend(str(value) for value in item)
    return values


def _cards_for_bullet(
    evidence_cards: list[EvidenceCard], bullet: ResumeBulletItem
) -> list[EvidenceCard]:
    by_id = {card.id: card for card in evidence_cards}
    matched = [
        by_id[source_id] for source_id in bullet.source_ids if source_id in by_id
    ]
    if matched:
        return matched
    evidence_text = " ".join(bullet.source_evidence).casefold()
    return [
        card
        for card in evidence_cards
        if card.fact_text and card.fact_text.casefold() in evidence_text
    ][:3]
