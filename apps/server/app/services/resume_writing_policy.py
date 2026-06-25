import re
from collections.abc import Iterable
from dataclasses import dataclass, field


PREFERRED_STYLE = (
    "concise",
    "specific",
    "source-backed",
    "technical but recruiter-readable",
    "strong but not exaggerated",
    "action + technical scope + source-backed outcome",
    "evidence over hype",
)

PREFERRED_VERBS = (
    "built",
    "designed",
    "implemented",
    "improved",
    "reduced",
    "optimized",
    "integrated",
    "created",
    "developed",
    "collaborated",
    "engineered",
    "orchestrated",
)

RISKY_PHRASE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("extensive experience", "hands-on experience"),
    ("proven track record of", "experience"),
    ("proven track record", "experience"),
    ("expertise in", "experience with"),
    ("expert in", "experienced in"),
    ("expert", "experienced"),
    ("mastery", "hands-on experience"),
    ("world-class", "strong"),
    ("industry-leading", "well-structured"),
    ("production-grade", "production-style"),
    ("enterprise-grade", "production-style"),
    ("high-throughput", "throughput-focused"),
    ("highly scalable", "scalable"),
    ("mission-critical", "reliability-focused"),
    ("fully autonomous", "approval-gated"),
    ("autonomous", "tool-using"),
    ("architected and deployed", "built"),
    ("slashed", "reduced"),
    ("pioneered", "created"),
    ("guaranteed deterministic behavior", "validated deterministic behavior"),
    ("guaranteed", "checked"),
    ("cutting-edge", "modern"),
)

VAGUE_HYPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\badvanced\s+(?:systems?|solutions?|platforms?|workflows?)\b", re.I),
)

GENERIC_SUFFIX_STARTERS = (
    "to make",
    "to improve",
    "to ensure",
    "to reduce",
    "to drive",
    "for better",
    "enabling",
    "resulting in",
)

GENERIC_SUFFIXES = {
    "to make ai suggestions easier to review before use",
    "to improve user experience",
    "to ensure better performance",
    "for better results",
    "to drive business value",
    "to improve efficiency",
}

RESUME_POLICY_EXAMPLES = (
    {
        "bad": "Architected production-grade autonomous AI agents that guarantee deterministic workflow execution.",
        "good": "Built production-style agentic workflows with retrieval, tool calling, structured outputs, and human approval checkpoints.",
    },
    {
        "bad": "Improved retrieval precision by 29%.",
        "good": "Improved answer grounding score by 29% by refining chunking strategy, source ranking, and metadata filtering.",
    },
    {
        "bad": "Slashed manual review cycles.",
        "good": "Reduced manual document review effort by 42% through extraction prompts, confidence scoring, and reviewer approval queues.",
    },
)

INFLATED_PHRASES = tuple(phrase for phrase, _ in RISKY_PHRASE_REPLACEMENTS) + (
    "advanced",
    "cutting-edge",
)


@dataclass(frozen=True)
class StyleSanitizerResult:
    text: str
    style_rewrites: list[str] = field(default_factory=list)
    inflated_phrases: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RepeatedPhraseCleanupResult:
    text: str
    repeated_phrases_removed: list[str] = field(default_factory=list)


def find_inflated_phrases(text: str) -> list[str]:
    found: list[str] = []
    for phrase in INFLATED_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", text, re.I):
            found.append(phrase)
    for pattern in VAGUE_HYPE_PATTERNS:
        match = pattern.search(text)
        if match:
            found.append(match.group(0))
    return _dedupe(found)


def sanitize_resume_style(text: str, source_text: str = "") -> StyleSanitizerResult:
    updated = text
    rewrites: list[str] = []
    inflated: list[str] = []
    source_lower = source_text.casefold()
    for phrase, replacement in RISKY_PHRASE_REPLACEMENTS:
        if phrase in {"production-grade", "enterprise-grade", "autonomous"}:
            if phrase in source_lower:
                continue
        pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.I)
        if not pattern.search(updated):
            continue
        inflated.append(phrase)
        updated = pattern.sub(replacement, updated)
        rewrites.append(f"Style softened: {phrase} -> {replacement}")

    for pattern in VAGUE_HYPE_PATTERNS:
        match = pattern.search(updated)
        if match:
            inflated.append(match.group(0))
            updated = pattern.sub(
                lambda item: item.group(0).replace("advanced ", ""), updated
            )
            rewrites.append(f"Style softened: {match.group(0)}")

    updated = _fix_replacement_grammar(updated)
    return StyleSanitizerResult(
        text=updated,
        style_rewrites=_dedupe(rewrites),
        inflated_phrases=_dedupe(inflated),
    )


def cleanup_repeated_outcome_phrases(
    texts: Iterable[str],
) -> list[RepeatedPhraseCleanupResult]:
    seen: set[str] = set()
    results: list[RepeatedPhraseCleanupResult] = []
    for text in texts:
        updated = text
        removed: list[str] = []
        for match in list(_outcome_clause_pattern().finditer(text)):
            phrase = match.group(0).strip().rstrip(".")
            key = _normalize_phrase(phrase)
            generic = key in GENERIC_SUFFIXES or _is_generic_suffix(phrase)
            if key in seen or generic:
                updated = updated.replace(match.group(0), "", 1)
                removed.append(phrase)
            else:
                seen.add(key)
        results.append(
            RepeatedPhraseCleanupResult(
                text=_clean_sentence_spacing(updated),
                repeated_phrases_removed=_dedupe(removed),
            )
        )
    return results


def cleanup_repeated_outcome_phrase(text: str) -> RepeatedPhraseCleanupResult:
    return cleanup_repeated_outcome_phrases([text])[0]


def _fix_replacement_grammar(text: str) -> str:
    updated = _clean_sentence_spacing(text)
    updated = re.sub(
        r"(\.\s*)experience improving\b",
        lambda match: f"{match.group(1)}Focused on improving",
        updated,
        flags=re.I,
    )
    updated = re.sub(
        r"^experience improving\b",
        "Focused on improving",
        updated,
        flags=re.I,
    )
    updated = re.sub(
        r"\bwith\s+([0-9]+(?:\.[0-9]+)?\+?\s+years?)\s+(?:of\s+)?hands-on experience\b",
        r"with \1 of hands-on experience",
        updated,
        flags=re.I,
    )
    updated = re.sub(r"\s{2,}", " ", updated).strip()
    return updated


def _outcome_clause_pattern() -> re.Pattern[str]:
    starters = "|".join(re.escape(starter) for starter in GENERIC_SUFFIX_STARTERS)
    return re.compile(rf"\b(?:{starters})\b[^.;]*", re.I)


def _is_generic_suffix(phrase: str) -> bool:
    normalized = _normalize_phrase(phrase)
    return normalized in GENERIC_SUFFIXES or bool(
        re.fullmatch(
            r"(?:to improve|to ensure|for better|to drive)\s+(?:user experience|performance|results|business value|efficiency)",
            normalized,
        )
    )


def _normalize_phrase(phrase: str) -> str:
    return re.sub(r"\s+", " ", phrase.casefold().strip(" .,:;"))


def _clean_sentence_spacing(text: str) -> str:
    updated = re.sub(r"\s{2,}", " ", text)
    updated = re.sub(r"\s+([,.;:])", r"\1", updated)
    updated = re.sub(r"\s+\.", ".", updated)
    updated = updated.strip(" ,")
    if text.strip().endswith(".") and updated and not updated.endswith("."):
        updated = f"{updated}."
    return updated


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
