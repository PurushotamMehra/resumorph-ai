import re
from collections import Counter

from app.schemas.job_target import JDAnalysis, RoleCategory, SenioritySignal

KNOWN_SKILLS = [
    "Python",
    "TypeScript",
    "JavaScript",
    "Java",
    "Kotlin",
    "Swift",
    "Go",
    "Rust",
    "C++",
    "SQL",
    "FastAPI",
    "Django",
    "Flask",
    "React",
    "Next.js",
    "Node.js",
    "PostgreSQL",
    "MySQL",
    "SQLite",
    "MongoDB",
    "Redis",
    "Docker",
    "Kubernetes",
    "AWS",
    "GCP",
    "Azure",
    "Firebase",
    "Flutter",
    "React Native",
    "LangChain",
    "LlamaIndex",
    "RAG",
    "LLM",
    "OpenAI",
    "Gemini",
    "DeepSeek",
    "Celery",
    "Kafka",
    "RabbitMQ",
    "GraphQL",
    "REST",
    "CI/CD",
    "Pytest",
    "Playwright",
]
PREFERRED_MARKERS = ("preferred", "nice to have", "nice-to-have", "plus", "bonus")
REQUIRED_MARKERS = ("required", "must have", "must-have", "requirements")
STOP_WORDS = {
    "and",
    "are",
    "for",
    "from",
    "have",
    "our",
    "that",
    "the",
    "this",
    "with",
    "will",
    "you",
    "your",
}


class JDAnalysisService:
    def analyze(self, title: str, company: str, job_description: str) -> JDAnalysis:
        del company
        text = f"{title}\n{job_description}".strip()
        required, preferred = _extract_skills_by_context(job_description)
        tools = _extract_known_terms(text, KNOWN_SKILLS)
        all_skills = _dedupe([*required, *preferred, *tools])
        if not required:
            required = tools[:8]
        responsibilities = _extract_responsibilities(job_description)
        domain_keywords = _domain_keywords(text, all_skills)
        keywords = _dedupe([*all_skills, *domain_keywords])
        return JDAnalysis(
            required_skills=required,
            preferred_skills=[skill for skill in preferred if skill not in required],
            responsibilities=responsibilities,
            tools_platforms_frameworks=tools,
            domain_keywords=domain_keywords,
            keywords=keywords[:30],
            role_category=infer_role_category(text),
            seniority_signal=infer_seniority_signal(text),
        )


def infer_role_category(text: str) -> RoleCategory:
    lower = text.casefold()
    if any(term in lower for term in ["agentic ai", "ai agent", "agents", "agentic"]):
        return "agentic_ai_engineer"
    if "product manager" in lower or "product management" in lower:
        return "product_manager"
    if "full stack" in lower or "full-stack" in lower:
        return "full_stack_engineer"
    if any(term in lower for term in ["mobile", "android", "ios", "flutter"]):
        return "mobile_developer"
    if any(term in lower for term in ["devops", "site reliability", "sre", "ci/cd"]):
        return "devops_engineer"
    if any(term in lower for term in ["data engineer", "etl", "data pipeline"]):
        return "data_engineer"
    if any(term in lower for term in ["qa automation", "test automation", "sdet"]):
        return "qa_automation_engineer"
    if any(term in lower for term in ["cloud engineer", "cloud infrastructure"]):
        return "cloud_engineer"
    if "product engineer" in lower:
        return "product_engineer"
    if any(term in lower for term in ["frontend", "front-end", "react", "ui engineer"]):
        return "frontend_engineer"
    if any(term in lower for term in ["backend", "back-end", "api", "server-side"]):
        return "backend_engineer"
    if any(term in lower for term in ["machine learning", "llm", "rag"]) or re.search(
        r"\bai\b", lower
    ):
        return "ai_engineer"
    if "software engineer" in lower or "sde" in lower:
        return "software_engineer"
    return "unknown"


def infer_seniority_signal(text: str) -> SenioritySignal:
    lower = text.casefold()
    if any(term in lower for term in ["principal", "staff", "lead", "tech lead"]):
        return "lead"
    if any(term in lower for term in ["senior", "sr.", "sr "]):
        return "senior"
    if any(term in lower for term in ["junior", "entry level", "entry-level"]):
        return "junior"
    if any(term in lower for term in ["intern", "internship"]):
        return "intern"
    if re.search(r"\b[3-6]\+?\s+years?\b", lower):
        return "mid"
    return "unknown"


def _extract_skills_by_context(text: str) -> tuple[list[str], list[str]]:
    required: list[str] = []
    preferred: list[str] = []
    current_bucket = required
    for line in text.splitlines():
        lower = line.casefold()
        if any(marker in lower for marker in PREFERRED_MARKERS):
            current_bucket = preferred
        elif any(marker in lower for marker in REQUIRED_MARKERS):
            current_bucket = required
        terms = _extract_known_terms(line, KNOWN_SKILLS)
        current_bucket.extend(terms)
    return _dedupe(required), _dedupe(preferred)


def _extract_known_terms(text: str, known_terms: list[str]) -> list[str]:
    found: list[str] = []
    lower = text.casefold()
    for term in known_terms:
        pattern = rf"(?<![a-z0-9+#]){re.escape(term.casefold())}(?![a-z0-9+#])"
        if re.search(pattern, lower):
            found.append(term)
    return found


def _extract_responsibilities(text: str) -> list[str]:
    responsibilities: list[str] = []
    for line in text.splitlines():
        cleaned = line.strip(" -*\t")
        if len(cleaned) < 18:
            continue
        lower = cleaned.casefold()
        if any(
            lower.startswith(verb)
            for verb in [
                "build",
                "design",
                "develop",
                "own",
                "maintain",
                "lead",
                "collaborate",
                "improve",
                "create",
                "deliver",
            ]
        ):
            responsibilities.append(cleaned.rstrip("."))
    return _dedupe(responsibilities)[:8]


def _domain_keywords(text: str, excluded_terms: list[str]) -> list[str]:
    excluded = {term.casefold() for term in excluded_terms}
    words = re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{2,}", text)
    counts = Counter(
        word.lower()
        for word in words
        if word.lower() not in STOP_WORDS and word.casefold() not in excluded
    )
    return [
        _title_keyword(word) for word, _ in counts.most_common(20) if not word.isdigit()
    ][:10]


def _title_keyword(value: str) -> str:
    if value in {"api", "apis", "llm", "rag"}:
        return value.upper()
    return value.replace("-", " ").title()


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = value.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result
