import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from app.schemas.job_target import JDAnalysis, JDResumeGenerationSettings
from app.services.resume_evidence_cards import (
    EvidenceCard,
    MetricEvidence,
    validate_section_evidence_boundary,
    validate_metric_usage,
)
from app.services.resume_source_normalization import (
    expand_supported_terms,
    normalize_term,
)
from app.services.resume_text_validator import validate_resume_text
from app.services.resume_writing_policy import (
    INFLATED_PHRASES,
    PREFERRED_STYLE,
    PREFERRED_VERBS,
    cleanup_repeated_outcome_phrase,
    sanitize_resume_style,
)

SectionType = Literal["experience", "project", "summary"]
RewriteStatus = Literal["accepted", "repaired", "fallback_used", "rejected"]

PLACEHOLDER_PATTERN = re.compile(
    r"\b(dummy|placeholder|fake|lorem|test data|example company|example project)\b",
    re.I,
)
TECH_TERM_PATTERN = re.compile(
    r"\b(?:OpenAI|Gemini|Claude|DeepSeek|Ollama|LLM APIs?(?:\s*\([^)]+\))?|Python|FastAPI|LangGraph|LangChain|RAG|Embeddings|Vector Search|pgvector|Postgres(?:ql)?|Redis|Docker|REST APIs?|AWS(?:\s*\([^)]+\)|\s+[A-Z0-9/]+)?|Kubernetes|Tool Calling|tool use|Function Calling|human approval|Human-in-the-loop Review|AI Guardrails|Retrieval Evaluation|Prompt Regression Testing|Structured JSON Outputs?)\b",
    re.I,
)
MALFORMED_BULLET_PATTERN = re.compile(
    r"\b(?:tools developer exp|developer exp|exp\s+[a-z0-9_-]+|project\s+[a-z0-9_-]+|source_path|source_id|resume_bullets|raw_details|[a-z]+_[a-z0-9_]+)\b",
    re.I,
)
STRONG_BULLET_START_PATTERN = re.compile(
    r"^(Built|Designed|Implemented|Improved|Reduced|Optimized|Integrated|Created|Developed|Collaborated|Engineered|Orchestrated|Delivered|Added|Refined|Validated|Automated|Led|Owned)\b",
    re.I,
)


@dataclass(frozen=True)
class BulletRewriteInput:
    target_role: str = ""
    job_title: str = ""
    company: str | None = None
    section_type: SectionType = "experience"
    current_source_id: str = ""
    section_context: str = ""
    source_evidence_cards: list[EvidenceCard] = field(default_factory=list)
    original_bullet: str | None = None
    desired_angle: str | None = None
    max_length_chars: int | None = None
    generation_settings: JDResumeGenerationSettings | None = None
    jd_analysis: JDAnalysis | None = None
    provider: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class BulletRewriteOutput:
    bullet_text: str
    used_source_card_ids: list[str] = field(default_factory=list)
    used_skills: list[str] = field(default_factory=list)
    used_tools: list[str] = field(default_factory=list)
    used_metrics: list[str] = field(default_factory=list)
    added_claims: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    validation_report: dict = field(default_factory=dict)
    rewrite_status: RewriteStatus = "accepted"


def build_bullet_rewrite_prompt(payload: BulletRewriteInput) -> str:
    cards = [
        {
            "id": card.id,
            "source_type": card.source_type,
            "source_label": card.source_label,
            "source_path": card.source_path,
            "fact_text": card.fact_text,
            "skills": card.skills,
            "tools": card.tools,
            "metrics": [
                {
                    "number_text": metric.number_text,
                    "metric_label": metric.metric_label,
                    "direction": metric.direction,
                }
                for metric in card.metrics
            ],
        }
        for card in payload.source_evidence_cards
    ]
    instructions = {
        "task": "Rewrite only one resume bullet.",
        "target_role": payload.target_role,
        "job_title": payload.job_title,
        "company": payload.company,
        "section_type": payload.section_type,
        "current_source_id": payload.current_source_id,
        "section_context": payload.section_context,
        "desired_angle": payload.desired_angle,
        "original_bullet": payload.original_bullet,
        "preferred_style": list(PREFERRED_STYLE),
        "preferred_verbs": list(PREFERRED_VERBS),
        "forbidden_phrases": list(INFLATED_PHRASES),
        "hard_rules": [
            "Use only the supplied evidence cards.",
            "Do not add tools, skills, metrics, deployment details, business outcomes, observability tools, users, scale, or cloud platforms unless present in the evidence cards.",
            "Preserve metric labels exactly.",
            "Do not change answer grounding score to retrieval precision.",
            "Do not change workflow task completion rate to accuracy.",
            "Do not change production-style to production-grade.",
            "Use action + technical scope + source-backed result.",
            "Return JSON only.",
        ],
        "required_json_shape": {
            "bullet_text": "...",
            "used_source_card_ids": ["..."],
            "used_skills": ["..."],
            "used_tools": ["..."],
            "used_metrics": ["..."],
            "added_claims": [],
            "risk_flags": [],
        },
        "insufficient_evidence_json": {
            "bullet_text": "",
            "used_source_card_ids": [],
            "used_skills": [],
            "used_tools": [],
            "used_metrics": [],
            "added_claims": [],
            "risk_flags": ["insufficient_evidence"],
        },
        "evidence_cards": cards,
    }
    return json.dumps(instructions, indent=2)


def parse_bullet_rewrite_output(raw_output: str) -> BulletRewriteOutput | None:
    try:
        parsed = json.loads(_json_object_text(raw_output))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    bullet_text = parsed.get("bullet_text")
    if not isinstance(bullet_text, str):
        return None
    return BulletRewriteOutput(
        bullet_text=bullet_text.strip(),
        used_source_card_ids=_string_list(parsed.get("used_source_card_ids")),
        used_skills=_string_list(parsed.get("used_skills")),
        used_tools=_string_list(parsed.get("used_tools")),
        used_metrics=_string_list(parsed.get("used_metrics")),
        added_claims=_string_list(parsed.get("added_claims")),
        risk_flags=_string_list(parsed.get("risk_flags")),
        rewrite_status="accepted",
    )


def _json_object_text(raw_output: str) -> str:
    text = raw_output.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S | re.I)
    if fenced:
        return fenced.group(1).strip()
    return text


def rewrite_bullet_with_evidence(
    payload: BulletRewriteInput, llm_output: str | None = None
) -> BulletRewriteOutput:
    parsed = parse_bullet_rewrite_output(llm_output) if llm_output else None
    if parsed is None:
        parsed = deterministic_fallback_bullet(payload)
        parsed = _copy_output(parsed, rewrite_status="fallback_used")
    return validate_and_repair_bullet(parsed, payload)


def deterministic_fallback_bullet(payload: BulletRewriteInput) -> BulletRewriteOutput:
    source = _best_source_card(payload.source_evidence_cards)
    if source is None:
        return BulletRewriteOutput(
            bullet_text="",
            risk_flags=["insufficient_evidence"],
            rewrite_status="rejected",
        )
    text = payload.original_bullet or source.fact_text
    if source.source_path and "resume_bullets" in source.source_path:
        text = source.fact_text
    text = _polish_source_text(text, payload)
    return BulletRewriteOutput(
        bullet_text=text,
        used_source_card_ids=[source.id],
        used_skills=_dedupe([*source.skills, *source.allowed_terms]),
        used_tools=_dedupe(source.tools),
        used_metrics=[_metric_display(metric) for metric in source.metrics],
        rewrite_status="accepted",
    )


def validate_and_repair_bullet(
    output: BulletRewriteOutput, payload: BulletRewriteInput
) -> BulletRewriteOutput:
    validated = _validation_issues(output, payload)
    if not validated:
        return _copy_output(
            output,
            rewrite_status=output.rewrite_status,
            validation_report={"issues": []},
        )

    repaired_text = _repair_text(output.bullet_text, payload.source_evidence_cards)
    repaired = _copy_output(
        output, bullet_text=repaired_text, rewrite_status="repaired"
    )
    repaired_issues = _validation_issues(repaired, payload)
    if not repaired_issues:
        return _copy_output(repaired, validation_report={"repaired": validated})

    fallback = deterministic_fallback_bullet(payload)
    fallback_issues = _validation_issues(fallback, payload)
    if not fallback_issues:
        return _copy_output(
            fallback,
            rewrite_status="fallback_used",
            validation_report={"fallback_after": repaired_issues},
        )

    return BulletRewriteOutput(
        bullet_text="",
        used_source_card_ids=[],
        risk_flags=_dedupe([*output.risk_flags, *fallback_issues]),
        validation_report={"issues": fallback_issues},
        rewrite_status="rejected",
    )


def _validation_issues(
    output: BulletRewriteOutput, payload: BulletRewriteInput
) -> list[str]:
    issues: list[str] = []
    text = output.bullet_text.strip()
    if not text:
        issues.append("insufficient_evidence")
    if not output.used_source_card_ids:
        issues.append("missing_source_card_ids")
    known_ids = {card.id for card in payload.source_evidence_cards}
    unknown_ids = [
        source_id
        for source_id in output.used_source_card_ids
        if source_id not in known_ids
    ]
    if payload.current_source_id and unknown_ids:
        issues.append("unknown_source_card_ids")
    if output.added_claims:
        issues.append("added_claims")
    if PLACEHOLDER_PATTERN.search(text):
        issues.append("placeholder_terms")
    if is_malformed_bullet_text(text):
        issues.append("malformed_internal_metadata")
    if text and not STRONG_BULLET_START_PATTERN.search(text):
        issues.append("weak_or_malformed_bullet_start")
    validator_report = validate_resume_text(text, payload.source_evidence_cards)
    if validator_report.inflated_phrases:
        issues.append("inflated_phrases")
    if validator_report.repeated_phrases:
        issues.append("repeated_generic_suffix")
    metric_report = validate_metric_usage(text, payload.source_evidence_cards)
    if metric_report.unsupported_metrics:
        issues.append("unsupported_metrics")
    if metric_report.metric_label_drifts:
        issues.append("metric_label_drift")
    if payload.current_source_id:
        boundary_report = validate_section_evidence_boundary(
            text,
            payload.section_type,
            payload.current_source_id,
            [
                card
                for card in payload.source_evidence_cards
                if not output.used_source_card_ids
                or card.id in output.used_source_card_ids
            ],
        )
        if not boundary_report.valid:
            issues.extend(boundary_report.issues)
    unsupported_terms = _unsupported_terms(text, payload.source_evidence_cards)
    if unsupported_terms:
        issues.append("unsupported_tools")
    return _dedupe(issues)


def _repair_text(text: str, cards: list[EvidenceCard]) -> str:
    clean_source = _best_clean_source_text(cards)
    if is_malformed_bullet_text(text) and clean_source:
        return _clean_bullet(_start_with_action(clean_source))
    source_text = " ".join(card.fact_text for card in cards)
    style = sanitize_resume_style(text, source_text)
    cleaned = cleanup_repeated_outcome_phrase(style.text).text
    metric_report = validate_metric_usage(cleaned, cards)
    for suggestion in metric_report.suggested_rewrites:
        if suggestion:
            cleaned = suggestion
            break
    return _clean_bullet(cleaned)


def _polish_source_text(text: str, payload: BulletRewriteInput) -> str:
    if is_malformed_bullet_text(text):
        text = _best_clean_source_text(payload.source_evidence_cards) or text
    source_text = " ".join(card.fact_text for card in payload.source_evidence_cards)
    cleaned = sanitize_resume_style(text, source_text).text
    cleaned = cleanup_repeated_outcome_phrase(cleaned).text
    cleaned = _start_with_action(cleaned)
    cleaned = _trim_to_limit(cleaned, payload.max_length_chars)
    return _clean_bullet(cleaned)


def _best_source_card(cards: list[EvidenceCard]) -> EvidenceCard | None:
    if not cards:
        return None

    def score(card: EvidenceCard) -> int:
        return (
            _source_path_priority(card.source_path)
            + (30 if card.metrics else 0)
            + (15 if card.source_type in {"experience", "project"} else 0)
            + min(len(card.fact_text), 160) // 20
        )

    return sorted(cards, key=score, reverse=True)[0]


def _source_path_priority(source_path: str) -> int:
    ordered = [
        ("experience", "resume_bullets", 120),
        ("experience", "achievements", 100),
        ("experience", "responsibilities", 90),
        ("experience", "raw_details", 70),
        ("experience", "summary", 50),
        ("projects", "features", 120),
        ("projects", "impact", 110),
        ("projects", "description", 80),
        ("projects", "notes", 50),
    ]
    for section, source_field, score in ordered:
        if section in source_path and source_field in source_path:
            return score
    if any(
        blocked in source_path
        for blocked in ["tools", "tech_stack", "skills", "source_label"]
    ):
        return -100
    return 0


def _unsupported_terms(text: str, cards: list[EvidenceCard]) -> list[str]:
    supported = expand_supported_terms(
        term
        for card in cards
        for term in [*card.allowed_terms, *card.skills, *card.tools]
    )
    source_text = " ".join(card.fact_text for card in cards).casefold()
    found = TECH_TERM_PATTERN.findall(text)
    return _dedupe(
        term
        for term in found
        if normalize_term(term) not in supported and term.casefold() not in source_text
    )


def is_malformed_bullet_text(text: str) -> bool:
    stripped = text.strip()
    if MALFORMED_BULLET_PATTERN.search(stripped):
        return True
    if re.match(r"^[a-z]{2,}\s+[a-z]{2,}\s+(?:exp|project|source)\b", stripped):
        return True
    return False


def _start_with_action(text: str) -> str:
    cleaned = text.strip().rstrip(".")
    if re.match(r"^\d+\s+prompt templates\b", cleaned, re.I):
        return f"Created {cleaned}"
    if re.match(
        STRONG_BULLET_START_PATTERN,
        cleaned,
    ):
        return cleaned
    if re.match(r"^(Worked on|Responsible for|Helped with)\b", cleaned, re.I):
        cleaned = re.sub(
            r"^(Worked on|Responsible for|Helped with)\b",
            "Built",
            cleaned,
            count=1,
            flags=re.I,
        )
        return cleaned
    return f"Built {cleaned[0].lower()}{cleaned[1:]}" if cleaned else cleaned


def _trim_to_limit(text: str, max_length_chars: int | None) -> str:
    if not max_length_chars or len(text) <= max_length_chars:
        return text
    trimmed = text[:max_length_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
    return trimmed or text


def _clean_bullet(text: str) -> str:
    cleaned = re.sub(r"\s{2,}", " ", text).strip(" .")
    cleaned = re.sub(r"\bexamples\b", "samples", cleaned, flags=re.I)
    cleaned = re.sub(r"\bexample\b", "sample", cleaned, flags=re.I)
    return f"{cleaned}." if cleaned else ""


def _best_clean_source_text(cards: list[EvidenceCard]) -> str:
    clean_cards = [
        card
        for card in cards
        if card.fact_text.strip() and not is_malformed_bullet_text(card.fact_text)
    ]
    source = _best_source_card(clean_cards)
    return source.fact_text if source else ""


def _metric_display(metric: MetricEvidence) -> str:
    if metric.metric_label:
        return f"{metric.metric_label} {metric.number_text}".strip()
    return metric.number_text


def _string_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _copy_output(output: BulletRewriteOutput, **updates) -> BulletRewriteOutput:
    data = {
        "bullet_text": output.bullet_text,
        "used_source_card_ids": output.used_source_card_ids,
        "used_skills": output.used_skills,
        "used_tools": output.used_tools,
        "used_metrics": output.used_metrics,
        "added_claims": output.added_claims,
        "risk_flags": output.risk_flags,
        "validation_report": output.validation_report,
        "rewrite_status": output.rewrite_status,
    }
    data.update(updates)
    return BulletRewriteOutput(**data)


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result
