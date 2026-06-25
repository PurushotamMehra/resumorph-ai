from __future__ import annotations

import re
from collections import Counter
from typing import Any

from app.schemas.job_target import (
    EvidenceRetrievalResult,
    JDAnalysis,
    JDResumeScoringRubric,
    RankedEvidenceCard,
)
from app.services.resume_evidence_cards import EvidenceCard
from app.services.resume_source_normalization import normalize_term

TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9+#./-]*", re.I)
YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")
DEFAULT_SAFE_SECTIONS = {
    "summary": ["summary"],
    "skill": ["skills", "summary"],
    "experience": ["experience"],
    "project": ["projects"],
    "certification": ["certifications"],
    "education": ["education"],
    "achievement": ["summary"],
    "career_note": ["summary"],
    "extra_note": ["summary"],
    "resume_target": ["summary"],
}
LOW_SIGNAL_TOKENS = {
    "and",
    "the",
    "with",
    "for",
    "from",
    "into",
    "that",
    "this",
    "role",
    "work",
    "build",
    "built",
    "using",
    "experience",
    "developer",
    "engineer",
}


def retrieve_relevant_evidence(
    *,
    evidence_cards: list[EvidenceCard],
    analysis: JDAnalysis,
    rubric: JDResumeScoringRubric | None = None,
    disabled: bool = False,
    limit: int = 40,
) -> EvidenceRetrievalResult:
    if disabled:
        return EvidenceRetrievalResult(
            attempted=False,
            used=False,
            retrieval_mode="lexical",
            fallback_used=True,
            fallback_reason="Evidence retrieval disabled.",
        )
    if not evidence_cards:
        return EvidenceRetrievalResult(
            attempted=True,
            used=False,
            retrieval_mode="lexical",
            fallback_used=True,
            fallback_reason="No evidence cards available.",
        )

    query = _build_query_terms(analysis, rubric)
    if not query.all_terms and not query.tokens:
        return EvidenceRetrievalResult(
            attempted=True,
            used=False,
            retrieval_mode="lexical",
            fallback_used=True,
            fallback_reason="No JD query terms available.",
        )

    ranked: list[RankedEvidenceCard] = []
    for card in evidence_cards:
        item = _rank_card(card, query)
        if item.relevance_score > 0:
            ranked.append(item)
    ranked.sort(
        key=lambda item: (
            item.relevance_score,
            item.metric_score,
            item.recency_score,
            item.source_quality_score,
            item.source_label.casefold(),
        ),
        reverse=True,
    )
    ranked = ranked[:limit]
    return EvidenceRetrievalResult(
        attempted=True,
        used=bool(ranked),
        retrieval_mode="lexical",
        fallback_used=not bool(ranked),
        fallback_reason=None if ranked else "No evidence card matched JD terms.",
        ranked_cards=ranked,
        matched_terms_summary=_matched_terms_summary(ranked),
    )


def compact_evidence_retrieval_diagnostics(
    result: EvidenceRetrievalResult,
) -> dict[str, Any]:
    return {
        "evidence_retrieval_attempted": result.attempted,
        "evidence_retrieval_used": result.used,
        "retrieval_mode": result.retrieval_mode,
        "retrieval_fallback_used": result.fallback_used,
        "fallback_reason": result.fallback_reason,
        "top_experience_evidence": _compact_top(result, "experience"),
        "top_project_evidence": _compact_top(result, "project"),
        "top_certification_evidence": _compact_top(result, "certification"),
        "matched_terms_summary": result.matched_terms_summary[:16],
    }


class _QueryTerms:
    def __init__(
        self,
        *,
        required: list[str],
        preferred: list[str],
        responsibilities: list[str],
        clusters: dict[str, list[str]],
        ats: list[str],
        role_terms: list[str],
        strategies: list[str],
    ) -> None:
        self.required = _dedupe(required)
        self.preferred = _dedupe(preferred)
        self.responsibilities = _dedupe(responsibilities)
        self.clusters = {key: _dedupe(values) for key, values in clusters.items()}
        self.ats = _dedupe(ats)
        self.role_terms = _dedupe(role_terms)
        self.strategies = _dedupe(strategies)
        self.keyword_terms = _dedupe(
            [
                *self.required,
                *self.preferred,
                *self.ats,
                *[term for terms in self.clusters.values() for term in terms],
            ]
        )
        self.all_terms = _dedupe(
            [
                *self.keyword_terms,
                *self.responsibilities,
                *self.role_terms,
                *self.strategies,
            ]
        )
        self.tokens = _tokens(" ".join(self.all_terms))
        self.keyword_tokens = _tokens(" ".join(self.keyword_terms))
        self.responsibility_tokens = _tokens(" ".join(self.responsibilities))


def _build_query_terms(
    analysis: JDAnalysis, rubric: JDResumeScoringRubric | None
) -> _QueryTerms:
    clusters = rubric.keyword_clusters if rubric else {}
    ats_keywords = analysis.keywords
    role_family = rubric.role_family if rubric else analysis.role_category
    strategies: list[str] = []
    if rubric:
        strategies = [
            *rubric.evidence_selection_strategy,
            *rubric.project_selection_strategy,
            *rubric.certification_selection_strategy,
            *rubric.experience_strategy,
        ]
    return _QueryTerms(
        required=[
            *analysis.required_skills,
            *(rubric.required_keywords if rubric else []),
        ],
        preferred=[
            *analysis.preferred_skills,
            *analysis.tools_platforms_frameworks,
            *(rubric.preferred_keywords if rubric else []),
            *(rubric.high_value_keywords if rubric else []),
        ],
        responsibilities=analysis.responsibilities,
        clusters=clusters,
        ats=ats_keywords,
        role_terms=role_family.replace("_", " ").split(),
        strategies=strategies,
    )


def _rank_card(card: EvidenceCard, query: _QueryTerms) -> RankedEvidenceCard:
    text = _card_text(card)
    normalized = normalize_term(text)
    card_tokens = _tokens(text)
    matched_keywords = _matched_terms(normalized, query.keyword_terms)
    matched_responsibilities = _matched_terms(normalized, query.responsibilities)
    matched_role = _matched_terms(normalized, query.role_terms)
    token_overlap = card_tokens & query.tokens
    keyword_token_overlap = card_tokens & query.keyword_tokens
    responsibility_token_overlap = card_tokens & query.responsibility_tokens

    lexical_score = _ratio_score(len(token_overlap), max(len(query.tokens), 1), 18.0)
    keyword_score = min(
        34.0,
        len(matched_keywords) * 7.0
        + _ratio_score(
            len(keyword_token_overlap), max(len(query.keyword_tokens), 1), 10.0
        ),
    )
    responsibility_score = min(
        18.0,
        len(matched_responsibilities) * 6.0
        + _ratio_score(
            len(responsibility_token_overlap),
            max(len(query.responsibility_tokens), 1),
            8.0,
        ),
    )
    metric_score = 8.0 if card.metrics else 0.0
    if card.metric_labels:
        metric_score += 2.0
    recency_score = _recency_score(card)
    source_quality_score = _source_quality_score(card, len(matched_keywords))
    relevance = (
        lexical_score
        + keyword_score
        + responsibility_score
        + metric_score
        + recency_score
        + source_quality_score
        + min(len(matched_role) * 2.0, 4.0)
    )
    matched_terms = _dedupe(
        [
            *matched_keywords,
            *matched_responsibilities,
            *matched_role,
            *sorted(token_overlap)[:8],
        ]
    )
    reason = _reason(
        matched_keywords=matched_keywords,
        matched_responsibilities=matched_responsibilities,
        card=card,
    )
    return RankedEvidenceCard(
        evidence_card_id=card.id,
        source_type=card.source_type,
        source_id=card.source_id,
        source_label=card.source_label,
        source_path=card.source_path,
        relevance_score=round(relevance, 2),
        lexical_score=round(lexical_score, 2),
        keyword_score=round(keyword_score, 2),
        responsibility_score=round(responsibility_score, 2),
        metric_score=round(metric_score, 2),
        recency_score=round(recency_score, 2),
        source_quality_score=round(source_quality_score, 2),
        matched_terms=matched_terms[:12],
        reason=reason,
        safe_for_sections=DEFAULT_SAFE_SECTIONS.get(card.source_type, []),
        confidence=round(min(1.0, relevance / 70.0), 2),
    )


def _card_text(card: EvidenceCard) -> str:
    return " ".join(
        [
            card.source_label,
            card.role,
            card.company,
            card.project_name,
            card.fact_text,
            " ".join(card.allowed_terms),
            " ".join(card.skills),
            " ".join(card.tools),
            " ".join(card.metric_labels),
            " ".join(card.methods),
            " ".join(card.business_value),
            " ".join(card.deployment_signals),
            " ".join(card.observability_signals),
        ]
    )


def _matched_terms(normalized_text: str, terms: list[str]) -> list[str]:
    matched: list[str] = []
    for term in terms:
        normalized = normalize_term(term)
        if normalized and normalized in normalized_text:
            matched.append(term)
    return _dedupe(matched)


def _tokens(text: str) -> set[str]:
    return {
        normalize_term(match.group(0))
        for match in TOKEN_PATTERN.finditer(text)
        if len(normalize_term(match.group(0))) > 1
        and normalize_term(match.group(0)) not in LOW_SIGNAL_TOKENS
    }


def _ratio_score(overlap: int, total: int, weight: float) -> float:
    if overlap <= 0 or total <= 0:
        return 0.0
    return min(weight, weight * overlap / total)


def _source_quality_score(card: EvidenceCard, keyword_matches: int) -> float:
    score = 0.0
    if card.source_id:
        score += 2.0
    if card.source_path:
        score += 2.0
    if card.fact_text and len(card.fact_text.split()) >= 5:
        score += 2.0
    if card.allowed_terms:
        score += 2.0
    if keyword_matches:
        score += min(4.0, keyword_matches)
    return score


def _recency_score(card: EvidenceCard) -> float:
    years = [
        int(match)
        for value in [*card.dates, card.fact_text]
        for match in YEAR_PATTERN.findall(value or "")
    ]
    if not years:
        return 1.5 if "present" in card.fact_text.casefold() else 0.0
    newest = max(years)
    if newest >= 2025:
        return 6.0
    if newest >= 2023:
        return 4.5
    if newest >= 2020:
        return 2.5
    return 1.0


def _reason(
    *,
    matched_keywords: list[str],
    matched_responsibilities: list[str],
    card: EvidenceCard,
) -> str:
    parts: list[str] = []
    if matched_keywords:
        parts.append("keyword overlap: " + ", ".join(matched_keywords[:3]))
    if matched_responsibilities:
        parts.append("responsibility overlap")
    if card.metrics:
        parts.append("metric-backed")
    if card.source_path:
        parts.append("source-backed")
    return "; ".join(parts) or "lexical JD overlap"


def _matched_terms_summary(ranked: list[RankedEvidenceCard]) -> list[str]:
    counts: Counter[str] = Counter()
    for item in ranked[:20]:
        counts.update(item.matched_terms)
    return [term for term, _ in counts.most_common(16)]


def _compact_top(
    result: EvidenceRetrievalResult, source_type: str
) -> list[dict[str, Any]]:
    return [
        {
            "evidence_card_id": item.evidence_card_id,
            "source_id": item.source_id,
            "source_label": item.source_label,
            "source_path": item.source_path,
            "relevance_score": item.relevance_score,
            "matched_terms": item.matched_terms[:6],
            "reason": item.reason,
            "safe_for_sections": item.safe_for_sections,
        }
        for item in result.ranked_cards
        if item.source_type == source_type
    ][:5]


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        key = normalize_term(cleaned)
        if cleaned and key and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result
