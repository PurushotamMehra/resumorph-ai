import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from app.schemas.master_profile import MasterProfile
from app.services.resume_source_normalization import expand_supported_terms

EvidenceSourceType = Literal[
    "summary",
    "skill",
    "experience",
    "project",
    "education",
    "certification",
    "achievement",
    "career_note",
    "extra_note",
    "resume_target",
]

METRIC_NUMBER_PATTERN = re.compile(
    r"\b(?:from\s+)?(?P<before>\d[\d,]*(?:\.\d+)?\s*%?)\s+to\s+"
    r"(?P<after>\d[\d,]*(?:\.\d+)?\s*%?)(?=\W|$)|"
    r"\bby\s+(?P<by>\d[\d,]*(?:\.\d+)?\s*(?:%|x|ms|s|sec|secs|seconds|minutes|mins|hours|hrs|days)?)(?=\W|$)|"
    r"\b(?P<plain>\d[\d,]*(?:\.\d+)?\s*(?:%|x|ms|s|sec|secs|seconds|minutes|mins|hours|hrs|days))(?=\W|$)",
    re.I,
)
DATE_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
DIRECTION_WORDS = (
    "improved",
    "increased",
    "reduced",
    "decreased",
    "optimized",
    "raised",
    "lowered",
    "cut",
    "accelerated",
    "achieved",
)
METHOD_HINTS = (
    "by ",
    "through ",
    "using ",
    "with ",
    "via ",
)
INCOMPATIBLE_METRIC_LABEL_PAIRS = (
    ({"grounding"}, {"precision"}),
    ({"latency"}, {"throughput"}),
    ({"completion"}, {"accuracy"}),
    ({"validity"}, {"accuracy"}),
    ({"unsupported"}, {"hallucination"}),
)


@dataclass(frozen=True)
class MetricEvidence:
    raw_text: str
    number_text: str
    unit: str = ""
    metric_label: str = ""
    direction: str = ""
    before_value: str | None = None
    after_value: str | None = None
    source_card_id: str | None = None
    source_context: str = ""


@dataclass(frozen=True)
class EvidenceCard:
    id: str
    source_type: EvidenceSourceType
    source_id: str = ""
    source_label: str = ""
    section: str = ""
    role: str = ""
    company: str = ""
    project_name: str = ""
    fact_text: str = ""
    allowed_terms: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    metrics: list[MetricEvidence] = field(default_factory=list)
    metric_labels: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    outcomes: list[str] = field(default_factory=list)
    business_value: list[str] = field(default_factory=list)
    collaboration_signals: list[str] = field(default_factory=list)
    deployment_signals: list[str] = field(default_factory=list)
    observability_signals: list[str] = field(default_factory=list)
    jd_relevance_tags: list[str] = field(default_factory=list)
    source_path: str = ""


@dataclass(frozen=True)
class MetricValidationReport:
    supported_metrics: list[MetricEvidence] = field(default_factory=list)
    unsupported_metrics: list[MetricEvidence] = field(default_factory=list)
    metric_label_drifts: list[str] = field(default_factory=list)
    suggested_rewrites: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SectionEvidenceBoundaryReport:
    valid: bool
    issues: list[str] = field(default_factory=list)


def extract_evidence_cards(profile: MasterProfile) -> list[EvidenceCard]:
    cards: list[EvidenceCard] = []
    if profile.summary.strip():
        cards.append(
            _card(
                cards,
                "summary",
                fact_text=profile.summary,
                source_label="Summary",
                section="summary",
                source_path="summary",
            )
        )

    for group, skills in profile.skills.items():
        for index, skill in enumerate(skills):
            cards.append(
                _card(
                    cards,
                    "skill",
                    fact_text=skill,
                    source_label=group,
                    section="skills",
                    skills=[skill],
                    allowed_terms=[skill],
                    source_path=f"skills.{group}[{index}]",
                )
            )

    for exp_index, item in enumerate(profile.experience):
        base = {
            "source_id": item.id or f"experience-{exp_index}",
            "source_label": _join_present([item.role, item.company]),
            "section": "experience",
            "role": item.role,
            "company": item.company,
            "tools": list(item.tools),
            "allowed_terms": list(item.tools),
        }
        _append_text_cards(
            cards,
            item.responsibilities,
            "experience",
            base,
            f"experience[{exp_index}].responsibilities",
        )
        _append_text_cards(
            cards,
            item.achievements,
            "experience",
            base,
            f"experience[{exp_index}].achievements",
        )
        _append_extra_card(
            cards,
            getattr(item, "raw_details", ""),
            "experience",
            base,
            f"experience[{exp_index}].raw_details",
        )
        _append_extra_card(
            cards,
            getattr(item, "resume_bullets", ""),
            "experience",
            base,
            f"experience[{exp_index}].resume_bullets",
        )
        _append_extra_card(
            cards, item.summary, "experience", base, f"experience[{exp_index}].summary"
        )
        _append_extra_card(
            cards, item.notes, "experience", base, f"experience[{exp_index}].notes"
        )
        for tool_index, tool in enumerate(item.tools):
            cards.append(
                _card(
                    cards,
                    "experience",
                    fact_text=tool,
                    skills=[tool],
                    source_path=f"experience[{exp_index}].tools[{tool_index}]",
                    **{**base, "tools": [tool], "allowed_terms": [tool]},
                )
            )

    for project_index, item in enumerate(profile.projects):
        base = {
            "source_id": item.id or f"project-{project_index}",
            "source_label": item.name,
            "section": "projects",
            "project_name": item.name,
            "role": item.role,
            "tools": list(item.tech_stack),
            "allowed_terms": [
                *item.tech_stack,
                *item.ai_concepts,
                *item.backend_concepts,
                *item.mobile_concepts,
            ],
        }
        _append_extra_card(
            cards,
            item.description,
            "project",
            base,
            f"projects[{project_index}].description",
        )
        _append_text_cards(
            cards, item.features, "project", base, f"projects[{project_index}].features"
        )
        _append_text_cards(
            cards, item.impact, "project", base, f"projects[{project_index}].impact"
        )
        _append_text_cards(
            cards, item.metrics, "project", base, f"projects[{project_index}].metrics"
        )
        _append_extra_card(
            cards, item.notes, "project", base, f"projects[{project_index}].notes"
        )
        for tech_index, tech in enumerate(item.tech_stack):
            cards.append(
                _card(
                    cards,
                    "project",
                    fact_text=tech,
                    skills=[tech],
                    source_path=f"projects[{project_index}].tech_stack[{tech_index}]",
                    **{**base, "tools": [tech], "allowed_terms": [tech]},
                )
            )

    for edu_index, item in enumerate(profile.education):
        fact = _join_present([item.degree, item.branch, item.institution, item.notes])
        cards.append(
            _card(
                cards,
                "education",
                fact_text=fact,
                source_label=item.institution,
                section="education",
                dates=[item.start_date, item.end_date],
                source_path=f"education[{edu_index}]",
            )
        )

    for cert_index, item in enumerate(profile.certifications):
        fact = _join_present([item.name, item.issuer, item.notes])
        cards.append(
            _card(
                cards,
                "certification",
                fact_text=fact,
                source_id=item.id or item.name or f"certification-{cert_index}",
                source_label=item.name,
                section="certifications",
                skills=list(item.skills),
                allowed_terms=list(item.skills),
                dates=[item.issue_date, item.expiry_date],
                source_path=f"certifications[{cert_index}]",
            )
        )

    _append_note_cards(cards, profile.achievements, "achievement", "achievements")
    _append_note_cards(cards, profile.extra_notes, "extra_note", "extra_notes")
    _append_note_cards(cards, profile.career_notes, "career_note", "career_notes")
    _append_note_cards(cards, profile.resume_targets, "resume_target", "resume_targets")
    return cards


def extract_metrics_from_text(
    text: str, source_card_id: str | None = None, source_context: str = ""
) -> list[MetricEvidence]:
    metrics: list[MetricEvidence] = []
    for sentence in _sentences(text):
        for match in METRIC_NUMBER_PATTERN.finditer(sentence):
            number_text, before_value, after_value = _number_parts(match)
            if not number_text:
                continue
            direction = _direction(sentence)
            label = _metric_label(sentence, match, direction)
            metrics.append(
                MetricEvidence(
                    raw_text=sentence.strip(),
                    number_text=number_text,
                    unit=_unit(number_text),
                    metric_label=label,
                    direction=direction,
                    before_value=before_value,
                    after_value=after_value,
                    source_card_id=source_card_id,
                    source_context=source_context,
                )
            )
    return metrics


def validate_metric_usage(
    generated_text: str, evidence_cards: Iterable[EvidenceCard]
) -> MetricValidationReport:
    generated_metrics = extract_metrics_from_text(generated_text)
    source_metrics = [metric for card in evidence_cards for metric in card.metrics]
    supported: list[MetricEvidence] = []
    unsupported: list[MetricEvidence] = []
    drifts: list[str] = []
    rewrites: list[str] = []

    for generated in generated_metrics:
        same_number = [
            source
            for source in source_metrics
            if _number_key(source.number_text) == _number_key(generated.number_text)
        ]
        if not same_number:
            unsupported.append(generated)
            continue
        compatible = [
            source
            for source in same_number
            if metric_labels_compatible(generated.metric_label, source.metric_label)
        ]
        if compatible:
            supported.append(generated)
            continue
        source = sorted(
            same_number, key=lambda item: len(item.metric_label), reverse=True
        )[0]
        drifts.append(
            f"Metric wording drift: {generated.metric_label} -> {source.metric_label} near {generated.number_text}"
        )
        rewrites.append(
            generated.raw_text.replace(generated.metric_label, source.metric_label, 1)
            if generated.metric_label
            else source.raw_text
        )

    _detect_source_phrase_drift(generated_text, evidence_cards, drifts, rewrites)
    return MetricValidationReport(
        supported_metrics=supported,
        unsupported_metrics=unsupported,
        metric_label_drifts=_dedupe(drifts),
        suggested_rewrites=_dedupe(rewrites),
    )


def validate_section_evidence_boundary(
    bullet: str,
    section_type: str,
    current_source_id: str,
    used_evidence_cards: Iterable[EvidenceCard],
) -> SectionEvidenceBoundaryReport:
    cards = list(used_evidence_cards)
    issues: list[str] = []
    normalized_section = "project" if section_type == "projects" else section_type
    current_key = _source_key(current_source_id)

    if normalized_section not in {"experience", "project", "summary", "skills"}:
        return SectionEvidenceBoundaryReport(valid=True, issues=[])

    if normalized_section in {"summary", "skills"}:
        return SectionEvidenceBoundaryReport(valid=True, issues=[])

    if not current_key:
        issues.append("missing_current_source_id")

    compatible_cards: list[EvidenceCard] = []
    for card in cards:
        if card.source_type == "skill":
            compatible_cards.append(card)
            continue
        if card.source_type != normalized_section:
            issues.append(f"cross_section_source:{card.id}")
            continue
        if _source_key(card.source_id) != current_key:
            issues.append(f"cross_source_evidence:{card.id}")
            continue
        compatible_cards.append(card)

    metric_report = validate_metric_usage(bullet, compatible_cards)
    if metric_report.unsupported_metrics:
        issues.append("cross_source_or_unsupported_metrics")
    if metric_report.metric_label_drifts:
        issues.append("metric_label_drift")

    return SectionEvidenceBoundaryReport(valid=not issues, issues=_dedupe(issues))


def metric_labels_compatible(generated: str, source: str) -> bool:
    generated_tokens = set(_tokens(generated))
    source_tokens = set(_tokens(source))
    if not generated_tokens or not source_tokens:
        return False
    for left, right in INCOMPATIBLE_METRIC_LABEL_PAIRS:
        if (generated_tokens & left and source_tokens & right) or (
            generated_tokens & right and source_tokens & left
        ):
            return False
    return (
        bool(generated_tokens & source_tokens)
        or _token_similarity(generated_tokens, source_tokens) >= 0.5
    )


def _source_key(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _card(
    existing: list[EvidenceCard],
    source_type: EvidenceSourceType,
    fact_text: str,
    source_path: str,
    source_id: str = "",
    source_label: str = "",
    section: str = "",
    role: str = "",
    company: str = "",
    project_name: str = "",
    allowed_terms: list[str] | None = None,
    skills: list[str] | None = None,
    tools: list[str] | None = None,
    dates: list[str] | None = None,
) -> EvidenceCard:
    card_id = f"evidence-{len(existing) + 1}"
    metrics = extract_metrics_from_text(fact_text, card_id, source_path)
    allowed = sorted(
        expand_supported_terms(
            [*(allowed_terms or []), *(skills or []), *(tools or [])]
        )
    )
    metric_labels = [metric.metric_label for metric in metrics if metric.metric_label]
    return EvidenceCard(
        id=card_id,
        source_type=source_type,
        source_id=source_id,
        source_label=source_label,
        section=section,
        role=role,
        company=company,
        project_name=project_name,
        fact_text=fact_text,
        allowed_terms=allowed,
        skills=skills or [],
        tools=tools or [],
        metrics=metrics,
        metric_labels=_dedupe(metric_labels),
        dates=_dedupe([*(dates or []), *DATE_PATTERN.findall(fact_text)]),
        methods=_extract_after_hints(fact_text),
        outcomes=[fact_text] if metrics else [],
        business_value=_business_value_terms(fact_text),
        collaboration_signals=_signals(
            fact_text, ("collaborated", "stakeholder", "reviewer", "approval")
        ),
        deployment_signals=_signals(
            fact_text, ("production", "production-style", "deployed", "docker", "ci/cd")
        ),
        observability_signals=_signals(
            fact_text, ("monitoring", "logging", "latency", "evaluation", "score")
        ),
        jd_relevance_tags=[],
        source_path=source_path,
    )


def _append_text_cards(
    cards: list[EvidenceCard],
    values: Iterable[str],
    source_type: EvidenceSourceType,
    base: dict[str, Any],
    source_prefix: str,
) -> None:
    for index, value in enumerate(values):
        _append_extra_card(cards, value, source_type, base, f"{source_prefix}[{index}]")


def _append_extra_card(
    cards: list[EvidenceCard],
    value: Any,
    source_type: EvidenceSourceType,
    base: dict[str, Any],
    source_path: str,
) -> None:
    if isinstance(value, list):
        for index, item in enumerate(value):
            _append_extra_card(
                cards, item, source_type, base, f"{source_path}[{index}]"
            )
        return
    fact = _fact_text(value)
    if not fact:
        return
    cards.append(
        _card(cards, source_type, fact_text=fact, source_path=source_path, **base)
    )


def _append_note_cards(
    cards: list[EvidenceCard],
    values: Iterable[str | dict[str, Any]],
    source_type: EvidenceSourceType,
    source_prefix: str,
) -> None:
    for index, value in enumerate(values):
        fact = _fact_text(value)
        if fact:
            cards.append(
                _card(
                    cards,
                    source_type,
                    fact_text=fact,
                    source_label=source_prefix,
                    section=source_prefix,
                    source_path=f"{source_prefix}[{index}]",
                )
            )


def _fact_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in (
            "bullet",
            "text",
            "fact_text",
            "achievement",
            "responsibility",
            "impact",
            "description",
            "summary",
            "value",
        ):
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                return item.strip()
        metadata_keys = {
            "id",
            "source_id",
            "source_type",
            "source_label",
            "source_path",
            "section",
            "role",
            "company",
            "project",
            "project_name",
            "label",
            "category",
            "type",
        }
        return " ".join(
            str(item)
            for key, item in value.items()
            if key not in metadata_keys and isinstance(item, str) and item.strip()
        ).strip()
    return ""


def _number_parts(match: re.Match[str]) -> tuple[str, str | None, str | None]:
    before = match.group("before")
    after = match.group("after")
    if before and after:
        return f"{before.strip()} to {after.strip()}", before.strip(), after.strip()
    value = match.group("by") or match.group("plain") or ""
    return value.strip(), None, None


def _direction(sentence: str) -> str:
    for word in DIRECTION_WORDS:
        if re.search(rf"\b{word}\b", sentence, re.I):
            return word
    return ""


def _metric_label(sentence: str, match: re.Match[str], direction: str) -> str:
    before = sentence[: match.start()]
    before = re.sub(r"\b(?:by|from)\s*$", "", before, flags=re.I).strip()
    if direction:
        parts = re.split(rf"\b{re.escape(direction)}\b", before, maxsplit=1, flags=re.I)
        before = parts[-1].strip()
    before = re.split(
        r"\b(?:by|through|using|with|via)\b", before, maxsplit=1, flags=re.I
    )[0]
    tokens = _tokens(before)
    return " ".join(tokens[-6:])


def _sentences(text: str) -> list[str]:
    return [
        item.strip() for item in re.split(r"(?<=[.!?])\s+|\n", text) if item.strip()
    ]


def _unit(number_text: str) -> str:
    match = re.search(
        r"(%|x|ms|s|sec|secs|seconds|minutes|mins|hours|hrs|days)\b", number_text, re.I
    )
    return match.group(1) if match else ""


def _number_key(number_text: str) -> str:
    return re.sub(r"[\s,]", "", number_text.casefold())


def _extract_after_hints(text: str) -> list[str]:
    lowered = text.casefold()
    methods = []
    for hint in METHOD_HINTS:
        index = lowered.find(hint)
        if index >= 0:
            methods.append(text[index:].strip(" ."))
    return _dedupe(methods)


def _business_value_terms(text: str) -> list[str]:
    return _signals(
        text, ("review effort", "workflow", "latency", "cost", "completion", "business")
    )


def _signals(text: str, keywords: Iterable[str]) -> list[str]:
    return [keyword for keyword in keywords if keyword in text.casefold()]


def _detect_source_phrase_drift(
    generated_text: str,
    evidence_cards: Iterable[EvidenceCard],
    drifts: list[str],
    rewrites: list[str],
) -> None:
    source_text = " ".join(card.fact_text for card in evidence_cards).casefold()
    generated_lower = generated_text.casefold()
    if (
        "production-grade" in generated_lower
        and "production-style" in source_text
        and "production-grade" not in source_text
    ):
        drifts.append("Metric wording drift: production-style -> production-grade")
        rewrites.append(
            re.sub("production-grade", "production-style", generated_text, flags=re.I)
        )


def _tokens(text: str) -> list[str]:
    stopwords = {
        "the",
        "a",
        "an",
        "by",
        "from",
        "to",
        "of",
        "and",
        "with",
        "using",
        "through",
        "score",
    }
    return [
        token
        for token in re.findall(r"[a-z0-9@+#.-]+", text.casefold())
        if len(token) > 1 and token not in stopwords
    ]


def _token_similarity(first: set[str], second: set[str]) -> float:
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def _join_present(values: Iterable[str | None]) -> str:
    return " - ".join(value for value in values if value)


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
