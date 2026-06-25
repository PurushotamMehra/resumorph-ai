from dataclasses import dataclass, field

from app.schemas.job_target import JDAnalysis


@dataclass(frozen=True)
class UniversalResumeRules:
    summary_banned_phrases: tuple[str, ...] = (
        "proven ability",
        "proven experience",
        "proven track record",
        "extensive experience",
        "adept at",
    )
    repeated_phrases: tuple[str, ...] = (
        "source-backed answer traceability",
        "answer traceability and reduce unsupported responses",
        "to improve user experience",
        "to drive business value",
        "to improve efficiency",
        "to ensure reliability",
    )
    link_metadata_terms: tuple[str, ...] = (
        "github",
        "website",
        "portfolio",
        "demo",
        "live",
        "live url",
    )


@dataclass(frozen=True)
class ResumeRolePlaybook:
    id: str
    role_family: str
    skill_density_terms: tuple[str, ...] = ()
    project_header_priority_terms: tuple[str, ...] = ()
    project_priority: tuple[str, ...] = ()
    hide_project_links_in_heading: bool = False
    compact_project_tech_stack: bool = False
    risky_replacements: dict[str, str] = field(default_factory=dict)
    guardrail_visibility_terms: tuple[str, ...] = ()
    preferred_certification_terms: tuple[str, ...] = ()

    @property
    def is_engineering_ai(self) -> bool:
        return self.role_family == "engineering_ai"


UNIVERSAL_RESUME_RULES = UniversalResumeRules()

DEFAULT_PLAYBOOK = ResumeRolePlaybook(
    id="universal",
    role_family="general",
)

ENGINEERING_AI_PLAYBOOK = ResumeRolePlaybook(
    id="engineering_ai_v1",
    role_family="engineering_ai",
    skill_density_terms=(
        "RAG",
        "Embeddings",
        "Vector Search",
        "LLM APIs",
        "Structured Outputs",
        "Source Citations",
        "Retrieval Evaluation",
        "React",
        "TypeScript",
        "Tailwind CSS",
        "Streaming AI UI",
        "Feedback Flows",
        "Python",
        "FastAPI",
        "REST APIs",
        "Redis",
        "Celery",
        "Docker",
        "PostgreSQL",
        "pgvector",
        "Metadata Filtering",
    ),
    project_header_priority_terms=(
        "React",
        "TypeScript",
        "FastAPI",
        "PostgreSQL",
        "pgvector",
        "LangChain",
        "LangGraph",
        "OpenAI API",
        "Redis",
        "Docker",
        "Tailwind CSS",
        "Next.js",
    ),
    project_priority=(
        "InsightChat AI",
        "WorkflowPilot AI",
        "SupportCopilot AI",
        "ResumeLens AI",
        "OpsAgent Platform",
        "Knowledge Agent RAG",
    ),
    hide_project_links_in_heading=True,
    compact_project_tech_stack=True,
    risky_replacements={
        "autonomously": "without developer intervention",
        "autonomous": "with approval checkpoints",
        "production-ready": "application-ready",
        "proven ability": "hands-on experience",
        "proven experience": "hands-on experience",
        "adept at": "experienced in",
        "robust": "reliable",
    },
    guardrail_visibility_terms=(
        "fallback handling",
        "source-grounded answers",
        "source citations",
        "retrieval evaluation",
        "low-confidence review",
        "guardrails",
    ),
    preferred_certification_terms=(
        "Building RAG Applications with Vector Databases",
        "Building Agentic Applications with LangGraph",
        "LangGraph",
        "RAG",
        "Vector Databases",
        "Full Stack Open",
    ),
)


def get_resume_playbook(
    *,
    role_category: str,
    target_role: str = "",
    job_description: str = "",
    analysis: JDAnalysis | None = None,
) -> ResumeRolePlaybook:
    text = " ".join(
        [
            role_category,
            target_role,
            job_description,
            " ".join(analysis.keywords if analysis else []),
            " ".join(analysis.required_skills if analysis else []),
            " ".join(analysis.preferred_skills if analysis else []),
        ]
    ).casefold()
    ai_signals = (
        "ai engineer",
        "agentic",
        "ai agent",
        "llm",
        "rag",
        "retrieval",
        "embedding",
        "vector",
        "langchain",
        "langgraph",
        "tool calling",
        "function calling",
        "source citations",
        "prompt",
    )
    if role_category in {"ai_engineer", "agentic_ai_engineer"}:
        return ENGINEERING_AI_PLAYBOOK
    if any(marker in text for marker in ai_signals):
        return ENGINEERING_AI_PLAYBOOK
    return DEFAULT_PLAYBOOK
