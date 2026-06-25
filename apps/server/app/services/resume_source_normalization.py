import re
from collections.abc import Iterable


TERM_ALIASES: dict[str, str] = {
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
    "llm api": "llm apis",
    "llm apis": "llm apis",
    "llm apis openai gemini claude": "llm apis",
    "llm apis openai gemini claude deepseek": "llm apis",
    "microservice": "microservice basics",
    "microservices": "microservice basics",
    "microservice basics": "microservice basics",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "postgresql pgvector": "postgresql pgvector",
    "pgvector": "pgvector",
    "rest": "rest apis",
    "rest api": "rest apis",
    "rest apis": "rest apis",
    "function calling": "function calling",
    "tool use": "tool calling",
    "tool calling": "tool calling",
    "human approval": "human-in-the-loop review",
    "human review": "human-in-the-loop review",
    "human-in-the-loop review": "human-in-the-loop review",
    "guardrails": "ai guardrails",
    "ai guardrails": "ai guardrails",
    "rag pipeline": "rag",
    "rag pipelines": "rag",
    "rag": "rag",
    "embedding pipeline": "embeddings",
    "embedding pipelines": "embeddings",
    "embeddings": "embeddings",
    "vector db": "vector databases",
    "vector database": "vector databases",
    "vector databases": "vector databases",
    "vector search": "vector search",
    "source-grounded responses": "source-grounded answers",
    "source grounded responses": "source-grounded answers",
    "source-grounded answers": "source-grounded answers",
    "citation generation": "source citations",
    "source citations": "source citations",
}

AWS_SERVICE_ALIASES = {
    "ec2": "aws ec2",
    "s3": "aws s3",
    "rds": "aws rds",
    "lambda": "aws lambda",
}


def normalize_term(term: str) -> str:
    normalized = term.casefold().strip()
    normalized = re.sub(r"[\u2013\u2014-]", "-", normalized)
    normalized = re.sub(r"[()/,]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if normalized.startswith("llm apis ") and any(
        provider in normalized for provider in ["openai", "gemini", "claude"]
    ):
        return "llm apis"
    return TERM_ALIASES.get(normalized, normalized)


def normalize_terms(term: str) -> set[str]:
    normalized = normalize_term(term)
    terms = {normalized} if normalized else set()
    terms.update(_split_aws_terms(term))
    if normalized == "postgresql pgvector":
        terms.update({"postgresql", "pgvector"})
    if normalized == "vector databases":
        terms.update({"vector search", "pgvector", "vector databases"})
    return {item for item in terms if item}


def expand_supported_terms(raw_terms: Iterable[str]) -> set[str]:
    expanded: set[str] = set()
    for term in raw_terms:
        expanded.update(normalize_terms(str(term)))

    if {"openai api", "gemini api", "claude api"} & expanded:
        expanded.add("llm apis")
    if {"postgresql", "pgvector"} <= expanded:
        expanded.add("postgresql pgvector")
    if {"vector search", "pgvector", "vector databases"} & expanded:
        expanded.update({"vector database", "vector databases", "vector search"})
    if "source citations" in expanded:
        expanded.add("citation generation")
    return expanded


def is_supported_term(term: str, supported_terms: Iterable[str]) -> bool:
    supported = expand_supported_terms(supported_terms)
    required = _required_component_terms(term)
    if required:
        return required <= supported
    return bool(normalize_terms(term) & supported)


def unsupported_term_components(term: str, supported_terms: Iterable[str]) -> list[str]:
    supported = expand_supported_terms(supported_terms)
    required = _required_component_terms(term)
    if required:
        return sorted(required - supported)
    normalized = normalize_term(term)
    return (
        [] if normalized in supported or normalize_terms(term) & supported else [term]
    )


def _split_aws_terms(term: str) -> set[str]:
    lowered = term.casefold()
    if "aws" not in lowered:
        return set()
    services = {
        canonical
        for token, canonical in AWS_SERVICE_ALIASES.items()
        if re.search(rf"\b{re.escape(token)}\b", lowered)
    }
    if lowered.strip() in services:
        return {lowered.strip()}
    return services


def _required_component_terms(term: str) -> set[str]:
    lowered = term.casefold()
    if "aws" in lowered:
        return _split_aws_terms(term)
    if lowered.startswith("llm apis") and any(
        provider in lowered for provider in ["openai", "gemini", "claude", "deepseek"]
    ):
        required = {
            f"{provider} api"
            for provider in ["openai", "gemini", "claude", "deepseek"]
            if provider in lowered
        }
        return required or {"llm apis"}
    return set()
