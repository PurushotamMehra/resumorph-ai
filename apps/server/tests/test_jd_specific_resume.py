import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.ai.base import BaseAIProvider
import app.api.endpoints.generated_resume as generated_resume_endpoint
from app.api.endpoints.generated_resume import (
    _guardrail_report_with_score,
    get_job_target_store as get_generated_job_target_store,
    get_master_profile_store,
    get_resume_version_store,
)
from app.api.endpoints.job_targets import get_job_target_store
from app.main import app
from app.schemas.generated_resume import ResumeCertificationItem
from app.schemas.job_target import JDResumeGenerationSettings, ProviderRewriteReport
from app.schemas.master_profile import MasterProfile
from app.services.ai_jd_analyzer import AIJDAnalyzer, build_scoring_rubric
from app.services.ai_resume_planner import (
    apply_plan_to_selected_content,
    build_jd_resume_plan,
    compact_plan_diagnostics,
)
from app.services.jd_analysis_service import (
    JDAnalysisService,
    infer_role_category,
    infer_seniority_signal,
)
from app.services.jd_resume_generator import (
    collect_jd_bullet_rewrite_jobs,
    diagnose_jd_resume,
    generate_jd_specific_resume,
)
from app.services.resume_evidence_cards import extract_evidence_cards
from app.services.semantic_evidence_retriever import (
    retrieve_relevant_evidence,
)
from app.services.jd_provider_rewriter import (
    apply_provider_rewrite,
    precompute_bullet_rewrite_outputs,
    provider_rewrite_report_from_statuses,
)
from app.services.job_target_store import JobTargetStore
from app.services.master_profile_store import MasterProfileStore
from app.services.profile_relevance import select_relevant_profile_content
from app.services.resume_export import export_resume_markdown
from app.services.resume_export_text_validator import ExportTextValidationReport
from app.services.resume_guardrail_service import apply_resume_output_guardrails
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_review_service import (
    ResumeReviewInput,
    combine_review_scores,
    review_resume,
    rewrite_weak_resume_sections,
    run_resume_review_loop,
)
from app.services.resume_version_store import ResumeVersionStore


JD_TEXT = """
Senior Backend Engineer
Required:
- Build Python and FastAPI services backed by PostgreSQL.
- Own production reliability with Docker and Kubernetes.
Preferred:
- Experience with Redis and cloud platforms.
"""


def _ai_jd_payload(prompt: str, role_category: str) -> dict[str, Any]:
    jd_section = prompt.split("Job description:", 1)[-1]
    lower = jd_section.casefold()
    if "flutter" in lower or "mobile" in lower:
        role_category = "mobile_developer"
    elif "full-stack" in lower or "full stack" in lower:
        role_category = "full_stack_engineer"
    elif "rag" in lower or "tool calling" in lower or "agentic" in lower:
        role_category = "agentic_ai_engineer"
    elif "backend" in lower or "fastapi" in lower:
        role_category = "backend_engineer"
    ai_skills = ["RAG", "tool calling", "LangGraph"] if "rag" in lower else []
    mobile_skills = ["Flutter", "Dart"] if role_category == "mobile_developer" else []
    backend_skills = (
        ["Python", "FastAPI", "PostgreSQL"]
        if role_category in {"backend_engineer", "full_stack_engineer"}
        else []
    )
    frontend_skills = (
        ["React", "TypeScript"] if role_category == "full_stack_engineer" else []
    )
    return {
        "role_title": role_category.replace("_", " ").title(),
        "role_category": role_category,
        "seniority": "senior" if "senior" in lower else "mid",
        "employment_type": None,
        "location_mode": "remote" if "remote" in lower else None,
        "must_have_skills": [*backend_skills, *mobile_skills, *ai_skills],
        "preferred_skills": ["Redis"] if "redis" in lower else [],
        "tools_and_frameworks": [*backend_skills, *mobile_skills, *ai_skills],
        "programming_languages": [
            item
            for item in ["Python", "TypeScript", "Dart"]
            if item.casefold() in lower
        ],
        "databases": ["PostgreSQL"] if "postgresql" in lower else [],
        "cloud_devops": ["Docker"] if "docker" in lower else [],
        "frontend_skills": frontend_skills,
        "backend_skills": backend_skills,
        "ai_or_data_skills": ai_skills,
        "testing_quality_skills": [],
        "responsibilities": ["Build production services from JD requirements"],
        "domain_signals": ["resume targeting"],
        "hidden_requirements": ["Communicate tradeoffs clearly"],
        "deal_breakers": [],
        "keyword_clusters": {
            "core": [*backend_skills, *mobile_skills, *ai_skills],
        },
        "ats_keywords": [*backend_skills, *mobile_skills, *ai_skills],
        "resume_strategy": ["Prioritize source-backed JD matches."],
        "confidence": 0.86,
        "extraction_notes": ["Test provider extracted explicit JD terms."],
    }


class FakeRewriteProvider(BaseAIProvider):
    def __init__(
        self,
        name: str,
        model_name: str = "",
        api_key: str = "test-key",
        *,
        invalid_json: bool = False,
        unsafe_bullet: bool = False,
    ) -> None:
        super().__init__(api_key=api_key, model_name=model_name)
        self._name = name
        self.invalid_json = invalid_json
        self.unsafe_bullet = unsafe_bullet
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        if self.invalid_json:
            return {"choices": [{"message": {"content": "not json"}}]}
        payload = json.loads(prompt)
        if payload.get("task") == "Rewrite only one resume bullet.":
            cards = payload.get("evidence_cards", [])
            card_id = cards[0]["id"] if cards else ""
            text = (
                "Invented Kubernetes platform for 5M users."
                if self.unsafe_bullet
                else payload.get("original_bullet", "")
            )
            content = json.dumps(
                {
                    "bullet_text": text,
                    "used_source_card_ids": [card_id] if card_id else [],
                    "used_skills": [],
                    "used_tools": [],
                    "used_metrics": [],
                    "added_claims": ["Kubernetes"] if self.unsafe_bullet else [],
                    "risk_flags": [],
                }
            )
            return {"choices": [{"message": {"content": content}}]}
        bullets = {}
        for item in payload["targets"]:
            cards = item["bullet_prompt_contract"]["evidence_cards"]
            card_id = cards[0]["id"] if cards else ""
            text = (
                "Invented Kubernetes platform for 5M users."
                if self.unsafe_bullet
                else item["current_text"]
            )
            bullets[item["key"]] = {
                "bullet_text": text,
                "used_source_card_ids": [card_id] if card_id else [],
                "used_skills": [],
                "used_tools": [],
                "used_metrics": [],
                "added_claims": ["Kubernetes"] if self.unsafe_bullet else [],
                "risk_flags": [],
            }
        content = json.dumps(
            {
                "summary": "Backend engineer with confirmed Python, FastAPI, PostgreSQL, Redis, and Docker experience.",
                "bullets": bullets,
            }
        )
        return {"choices": [{"message": {"content": content}}]}

    async def analyze_resume(self, resume_text: str, job_description: str):
        raise NotImplementedError

    async def generate_resume(
        self, resume_text, job_description, analysis=None, options=None
    ):
        raise NotImplementedError


class FlashCrossRoleProvider(FakeRewriteProvider):
    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        payload = json.loads(prompt)
        if payload.get("current_source_id") == "novalens" or "NovaLens AI" in str(
            payload.get("section_context") or ""
        ):
            content = json.dumps(
                {
                    "bullet_text": "Reduced dashboard load time by 34% by memoizing React views and query payloads.",
                    "used_source_card_ids": ["exp_taskgrid_saas_2024_2025.candidate.1"],
                    "used_skills": ["React"],
                    "used_tools": ["React"],
                    "used_metrics": ["34%"],
                    "added_claims": [],
                    "risk_flags": [],
                }
            )
            return {"choices": [{"message": {"content": content}}]}
        return await super().generate(prompt, **kwargs)


class FakeJDAnalyzerProvider(FakeRewriteProvider):
    def __init__(
        self,
        name: str = "gemini",
        model_name: str = "gemini-test",
        api_key: str = "test-key",
        *,
        invalid_jd_json: bool = False,
        role_category: str = "backend_engineer",
    ) -> None:
        super().__init__(name, model_name, api_key)
        self.invalid_jd_json = invalid_jd_json
        self.role_category = role_category

    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        if "You analyze job descriptions" in prompt:
            self.calls.append({"prompt": prompt, "kwargs": kwargs})
            if self.invalid_jd_json:
                content = "not json"
            else:
                content = json.dumps(_ai_jd_payload(prompt, self.role_category))
            if self.name == "gemini":
                return {"candidates": [{"content": {"parts": [{"text": content}]}}]}
            return {"choices": [{"message": {"content": content}}]}
        return await super().generate(prompt, **kwargs)


class NoKeyAIService:
    default_provider = "mock"
    providers = {
        "mock": FakeRewriteProvider("mock"),
        "gemini": FakeRewriteProvider("gemini", "gemini-2.5-flash", api_key=""),
        "deepseek_v4_flash": FakeRewriteProvider(
            "deepseek", "deepseek-v4-flash", api_key=""
        ),
        "deepseek_v4_pro": FakeRewriteProvider(
            "deepseek", "deepseek-v4-pro", api_key=""
        ),
    }


def sample_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "personal": {
                "name": "Jane Candidate",
                "email": "jane@candidate.dev",
                "location": "Remote",
            },
            "summary": "Backend engineer shipping Python services and data APIs.",
            "skills": {
                "languages": ["Python", "SQL", "TypeScript"],
                "backend": ["FastAPI", "REST"],
                "databases": ["PostgreSQL", "Redis"],
                "devops": ["Docker"],
            },
            "experience": [
                {
                    "id": "exp_backend",
                    "company": "Acme Health",
                    "role": "Backend Engineer",
                    "start_date": "2022",
                    "end_date": "Present",
                    "summary": "Built production APIs.",
                    "achievements": [
                        "Reduced API latency by 38% by profiling FastAPI endpoints and optimizing PostgreSQL queries."
                    ],
                    "responsibilities": [
                        "Built Python services with FastAPI, Docker, and PostgreSQL."
                    ],
                    "tools": ["Python", "FastAPI", "PostgreSQL", "Docker"],
                }
            ],
            "projects": [
                {
                    "id": "project_api",
                    "name": "Claims API",
                    "description": "Backend API for claims workflows.",
                    "tech_stack": ["Python", "FastAPI", "PostgreSQL", "Redis"],
                    "features": ["Created REST endpoints for claims intake."],
                    "impact": ["Improved reviewer workflow using source-backed APIs."],
                }
            ],
            "education": [
                {
                    "institution": "State University",
                    "degree": "BS",
                    "branch": "Computer Science",
                }
            ],
        }
    )


def phase4_retrieval_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "personal": {"name": "Evidence Candidate"},
            "skills": {
                "backend": ["Python", "FastAPI", "PostgreSQL", "Redis"],
                "mobile": ["Flutter", "Dart", "Firebase"],
                "ai": ["RAG", "LLM", "Tool Calling", "LangGraph"],
            },
            "experience": [
                {
                    "id": "backend_exp",
                    "company": "API Works",
                    "role": "Backend Engineer",
                    "start_date": "2024",
                    "end_date": "Present",
                    "responsibilities": [
                        "Owned REST API development, database schema changes, and service reliability."
                    ],
                    "achievements": [
                        "Reduced API latency by 32% by optimizing PostgreSQL queries and Redis caching."
                    ],
                    "tools": ["Python", "FastAPI", "PostgreSQL", "Redis"],
                },
                {
                    "id": "mobile_exp",
                    "company": "App Works",
                    "role": "Mobile Developer",
                    "start_date": "2023",
                    "end_date": "2024",
                    "responsibilities": [
                        "Built Flutter screens, Dart state management, Firebase sync, and Android release workflows."
                    ],
                    "achievements": [
                        "Improved crash-free mobile sessions by 18% through widget testing and release checks."
                    ],
                    "tools": ["Flutter", "Dart", "Firebase"],
                },
                {
                    "id": "ai_exp",
                    "company": "AI Works",
                    "role": "AI Engineer",
                    "start_date": "2025",
                    "end_date": "Present",
                    "responsibilities": [
                        "Built RAG workflows, LLM tool calling, LangGraph orchestration, and retrieval evaluation."
                    ],
                    "achievements": [
                        "Reduced unsupported LLM answers by 27% using citations and guardrail checks."
                    ],
                    "tools": ["RAG", "LLM", "Tool Calling", "LangGraph"],
                },
            ],
            "projects": [
                {
                    "id": "backend_project",
                    "name": "Service API",
                    "tech_stack": ["FastAPI", "PostgreSQL", "Redis"],
                    "features": ["Built REST endpoints and database migrations."],
                    "metrics": ["Reduced p95 API latency by 29%."],
                },
                {
                    "id": "mobile_project",
                    "name": "Flutter Client",
                    "tech_stack": ["Flutter", "Dart", "Firebase"],
                    "features": ["Built mobile widgets and Android release pipelines."],
                    "metrics": ["Improved crash-free sessions by 18%."],
                },
                {
                    "id": "ai_project",
                    "name": "RAG Assistant",
                    "tech_stack": ["RAG", "LLM", "LangGraph"],
                    "features": [
                        "Built retrieval, tool calling, and citation workflows."
                    ],
                    "metrics": ["Raised retrieval precision by 21%."],
                },
            ],
            "certifications": [
                {
                    "id": "backend_cert",
                    "name": "Backend API Certification",
                    "skills": ["FastAPI", "PostgreSQL"],
                },
                {
                    "id": "mobile_cert",
                    "name": "Flutter Certification",
                    "skills": ["Flutter", "Dart"],
                },
            ],
        }
    )


def observed_source_boundary_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "personal": {
                "name": "Source Boundary",
                "email": "boundary@example.com",
            },
            "summary": "AI and full-stack engineer building local-first resume systems.",
            "skills": {
                "frontend": ["React", "TypeScript"],
                "backend": ["Python", "FastAPI"],
                "ai": ["RAG", "Structured Outputs", "AI Guardrails"],
                "databases": ["PostgreSQL", "Redis"],
            },
            "experience": [
                {
                    "id": "novalens",
                    "company": "NovaLens AI",
                    "role": "AI Engineer",
                    "start_date": "2025",
                    "end_date": "Present",
                    "achievements": [
                        "Improved structured output validity from 76% to 93% by refining JSON schemas and validation rules.",
                        "Reduced unsupported AI answers by 28% with source checks and fallback handling.",
                    ],
                    "responsibilities": [
                        "Built AI resume workflows with FastAPI, React, source citations, and guardrails."
                    ],
                    "tools": ["React", "TypeScript", "Python", "FastAPI"],
                },
                {
                    "id": "taskgrid",
                    "company": "TaskGrid Systems",
                    "role": "Full-Stack Engineer",
                    "start_date": "2024",
                    "end_date": "2025",
                    "achievements": [
                        "Reduced dashboard load time by 34% by memoizing React views and query payloads.",
                        "Improved background report generation throughput by 2.1x through queue batching.",
                    ],
                    "tools": ["React", "TypeScript", "FastAPI", "Redis"],
                },
                {
                    "id": "claritytools",
                    "company": "ClarityTools Labs",
                    "role": "Software Engineer",
                    "start_date": "2023",
                    "end_date": "2024",
                    "achievements": [
                        "Created 6 backend endpoints for structured output review workflows.",
                        "Built 18 reusable React components for recruiter-facing resume screens.",
                    ],
                    "tools": ["React", "TypeScript", "FastAPI"],
                },
            ],
        }
    )


def test_jd_analysis_extracts_deterministic_terms() -> None:
    analysis = JDAnalysisService().analyze(
        title="Senior Backend Engineer",
        company="Example",
        job_description=JD_TEXT,
    )

    assert "Python" in analysis.required_skills
    assert "FastAPI" in analysis.required_skills
    assert "Kubernetes" in analysis.required_skills
    assert "Redis" in analysis.preferred_skills
    assert analysis.role_category == "backend_engineer"
    assert analysis.seniority_signal == "senior"


def test_ai_jd_analyzer_accepts_valid_provider_json() -> None:
    provider = FakeJDAnalyzerProvider("gemini", "gemini-test")

    result = asyncio.run(
        AIJDAnalyzer().analyze(
            title="Senior Backend Engineer",
            company="Example",
            job_description=JD_TEXT,
            provider=provider,
        )
    )

    assert result.ai_jd_analysis is not None
    assert result.analysis.role_category == "backend_engineer"
    assert "FastAPI" in result.analysis.required_skills
    assert result.jd_scoring_rubric.role_family == "backend_engineer"
    assert result.diagnostics["ai_jd_analysis_attempted"] is True
    assert result.diagnostics["ai_jd_analysis_used"] is True


def test_ai_jd_analyzer_invalid_provider_json_falls_back() -> None:
    provider = FakeJDAnalyzerProvider("deepseek", "deepseek-test", invalid_jd_json=True)

    result = asyncio.run(
        AIJDAnalyzer().analyze(
            title="Senior Backend Engineer",
            company="Example",
            job_description=JD_TEXT,
            provider=provider,
        )
    )

    assert result.ai_jd_analysis is None
    assert result.analysis.role_category == "backend_engineer"
    assert "FastAPI" in result.analysis.required_skills
    assert result.diagnostics["ai_jd_analysis_attempted"] is True
    assert result.diagnostics["ai_jd_analysis_used"] is False
    assert "non-JSON" in result.diagnostics["ai_jd_analysis_fallback_reason"]


def test_ai_jd_analyzer_keeps_generic_roles_from_being_forced_to_ai() -> None:
    cases = [
        (
            "Senior Backend Engineer",
            "Build Python FastAPI services with PostgreSQL and Docker.",
            "backend_engineer",
        ),
        (
            "Flutter Mobile Developer",
            "Build Flutter and Dart mobile apps for Android release workflows.",
            "mobile_developer",
        ),
        (
            "Full-Stack Engineer",
            "Build full-stack React, TypeScript, FastAPI, and PostgreSQL features.",
            "full_stack_engineer",
        ),
    ]
    for title, jd_text, expected in cases:
        result = asyncio.run(
            AIJDAnalyzer().analyze(
                title=title,
                company="Example",
                job_description=jd_text,
                provider=FakeJDAnalyzerProvider("gemini", "gemini-test"),
            )
        )

        assert result.analysis.role_category == expected
        assert result.analysis.role_category not in {
            "ai_engineer",
            "agentic_ai_engineer",
        }


def test_ai_jd_analyzer_extracts_ai_priorities_when_present() -> None:
    jd_text = """
    Agentic AI Engineer
    Required: Build RAG workflows with tool calling, LangGraph, Python, and FastAPI.
    Own evaluation and production guardrails for LLM applications.
    """

    result = asyncio.run(
        AIJDAnalyzer().analyze(
            title="Agentic AI Engineer",
            company="Example",
            job_description=jd_text,
            provider=FakeJDAnalyzerProvider("gemini", "gemini-test"),
        )
    )

    assert result.analysis.role_category == "agentic_ai_engineer"
    assert "RAG" in result.analysis.required_skills
    assert "tool calling" in result.analysis.required_skills
    assert "LangGraph" in result.jd_scoring_rubric.high_value_keywords


def test_role_category_and_seniority_inference() -> None:
    assert (
        infer_role_category("Agentic AI Engineer building LLM agents")
        == "agentic_ai_engineer"
    )
    assert (
        infer_role_category("Full-stack React and Node.js engineer")
        == "full_stack_engineer"
    )
    assert infer_seniority_signal("Lead backend engineer") == "lead"
    assert infer_seniority_signal("3+ years building APIs") == "mid"


def test_profile_relevance_flags_missing_skills_instead_of_selecting_them() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("", "", JD_TEXT)

    selected = select_relevant_profile_content(profile, analysis)

    assert "FastAPI" in selected.selected_skills
    assert "Kubernetes" not in selected.selected_skills
    assert any("Kubernetes" in item for item in selected.missing_or_weak_areas)


def test_role_specific_project_selection_prioritizes_benchmark_roles() -> None:
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Jane Candidate"},
            "skills": {
                "backend": ["FastAPI", "Redis", "PostgreSQL", "Docker"],
                "mobile": ["Flutter", "Firebase"],
                "frontend": ["React"],
                "ai": ["RAG", "LangGraph", "LLM"],
            },
            "projects": [
                {
                    "id": "readwise",
                    "name": "Readwise Mobile",
                    "tech_stack": ["Flutter", "Firebase"],
                    "features": ["Built Flutter reading flows and release screens."],
                    "mobile_concepts": ["Flutter", "Android"],
                },
                {
                    "id": "taskmate",
                    "name": "TaskMate Flutter",
                    "tech_stack": ["Flutter"],
                    "features": ["Built reusable widgets and offline task flows."],
                    "mobile_concepts": ["Flutter"],
                },
                {
                    "id": "eventhub",
                    "name": "EventHub Service",
                    "tech_stack": ["FastAPI", "PostgreSQL", "Redis", "Docker"],
                    "features": ["Built APIs, queues, tests, and Redis caching."],
                    "backend_concepts": ["REST APIs", "queues", "performance"],
                },
                {
                    "id": "orderflow",
                    "name": "OrderFlow Backend",
                    "tech_stack": ["FastAPI", "PostgreSQL"],
                    "features": ["Built backend order APIs and database workflows."],
                    "backend_concepts": ["REST APIs", "PostgreSQL"],
                },
                {
                    "id": "insightchat",
                    "name": "InsightChat AI",
                    "tech_stack": ["React", "FastAPI", "RAG"],
                    "features": [
                        "Built frontend review screens, backend APIs, and RAG feedback loops."
                    ],
                    "ai_concepts": ["RAG", "LLM evaluation"],
                },
                {
                    "id": "supportcopilot",
                    "name": "SupportCopilot AI",
                    "tech_stack": ["React", "FastAPI", "LLM"],
                    "features": [
                        "Built AI suggestion review screens and feedback loops."
                    ],
                    "ai_concepts": ["LLM", "feedback loops"],
                },
                {
                    "id": "opsagent",
                    "name": "OpsAgent Platform",
                    "tech_stack": ["LangGraph", "Python"],
                    "features": ["Built tool calling workflows with human approval."],
                    "ai_concepts": ["tool calling", "agentic workflows"],
                },
                {
                    "id": "knowledge",
                    "name": "Knowledge Agent RAG",
                    "tech_stack": ["RAG", "pgvector"],
                    "features": [
                        "Built retrieval, citations, fallback handling, and retrieval evaluation."
                    ],
                    "ai_concepts": ["RAG", "citations"],
                },
                {
                    "id": "product",
                    "name": "WorkflowPilot AI",
                    "tech_stack": ["React", "FastAPI", "LLM"],
                    "features": [
                        "Defined product requirements, user stories, acceptance criteria, review screens, feedback loops, and AI quality metrics."
                    ],
                },
            ],
        }
    )

    role_expectations = [
        (
            "Flutter developer building mobile apps with Flutter and Firebase",
            ["Readwise Mobile", "TaskMate Flutter"],
        ),
        (
            "Backend engineer building APIs, PostgreSQL, Redis, queues, Docker",
            ["EventHub Service", "OrderFlow Backend"],
        ),
        (
            "Full-stack AI engineer building React frontend, backend APIs, RAG review screens",
            ["InsightChat AI", "SupportCopilot AI"],
        ),
        (
            "Technical product manager for AI workflows, acceptance criteria, review screens, feedback loops, quality metrics",
            ["WorkflowPilot AI"],
        ),
        (
            "Agentic AI developer building tool calling agents, LangGraph, RAG citations",
            ["OpsAgent Platform", "Knowledge Agent RAG"],
        ),
    ]

    for jd_text, expected in role_expectations:
        analysis = JDAnalysisService().analyze("", "", jd_text)
        selected = select_relevant_profile_content(profile, analysis)
        names = [item["name"] for item in selected.selected_projects]
        for name in expected:
            assert name in names


def test_agentic_workflow_jd_selects_langgraph_cert_before_full_stack_open() -> None:
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Jane Candidate"},
            "skills": {
                "frontend": ["React"],
                "backend": ["Node.js"],
                "ai": ["LangGraph", "Tool Calling", "Human-in-the-loop Review"],
            },
            "certifications": [
                {
                    "id": "cert_full_stack_open",
                    "name": "Full Stack Open",
                    "issuer": "University of Helsinki",
                    "skills": ["React", "Node.js"],
                },
                {
                    "id": "cert_langgraph",
                    "name": "Building Agentic Applications with LangGraph",
                    "issuer": "LangChain Academy",
                    "skills": ["LangGraph", "Tool Calling"],
                },
            ],
        }
    )
    analysis = JDAnalysisService().analyze(
        "Agentic Workflow Engineer",
        "",
        (
            "Build LangGraph planner-executor workflows with tool-calling, "
            "workflow automation, AI workflow tools, human approval, React, "
            "and Node.js."
        ),
    )

    selected = select_relevant_profile_content(profile, analysis)

    assert selected.selected_certifications[0]["name"] == (
        "Building Agentic Applications with LangGraph"
    )
    assert selected.selected_certifications[1]["name"] == "Full Stack Open"


def test_resume_planner_builds_rubric_driven_plan_from_profile_evidence() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    rubric = build_scoring_rubric(None, analysis)

    plan = build_jd_resume_plan(
        profile=profile,
        analysis=analysis,
        rubric=rubric,
        selected=selected,
        evidence_cards=extract_evidence_cards(profile),
        settings=JDResumeGenerationSettings(),
    )
    diagnostics = compact_plan_diagnostics(plan)

    assert plan.fallback_used is False
    assert plan.role_family == "backend_engineer"
    assert plan.experience_plan[0].include is True
    assert plan.experience_plan[0].target_bullet_count >= 1
    assert "FastAPI" in plan.must_include_keywords
    assert diagnostics["project_priority"][0]["source_label"] == "Claims API"


def test_resume_planner_role_agnostic_project_priorities() -> None:
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Planner Candidate"},
            "skills": {
                "backend": ["FastAPI", "PostgreSQL", "Redis", "Docker"],
                "mobile": ["Flutter", "Firebase", "Dart"],
                "frontend": ["React", "TypeScript"],
                "ai": ["RAG", "LLM", "Tool Calling"],
                "devops": ["AWS", "CI/CD", "Kubernetes"],
            },
            "projects": [
                {
                    "id": "ai_project",
                    "name": "AI Workflow Console",
                    "tech_stack": ["RAG", "LLM", "FastAPI"],
                    "features": ["Built RAG workflows and tool calling review flows."],
                    "metrics": ["Reduced unsupported answers by 22%."],
                },
                {
                    "id": "backend_project",
                    "name": "Backend API Platform",
                    "tech_stack": ["FastAPI", "PostgreSQL", "Redis"],
                    "features": ["Built REST APIs, queues, and database workflows."],
                    "metrics": ["Reduced API latency by 31%."],
                },
                {
                    "id": "mobile_project",
                    "name": "Flutter Release App",
                    "tech_stack": ["Flutter", "Dart", "Firebase"],
                    "features": ["Built Flutter widgets and Android release flows."],
                    "metrics": ["Improved crash-free sessions by 18%."],
                },
                {
                    "id": "devops_project",
                    "name": "Cloud Delivery Pipeline",
                    "tech_stack": ["AWS", "Docker", "Kubernetes", "CI/CD"],
                    "features": [
                        "Built CI/CD pipelines and cloud deployment automation."
                    ],
                    "metrics": ["Reduced deployment rollback time by 26%."],
                },
            ],
            "certifications": [
                {"id": "aws_cert", "name": "AWS Cloud Practitioner", "skills": ["AWS"]},
                {
                    "id": "flutter_cert",
                    "name": "Flutter Development",
                    "skills": ["Flutter", "Dart"],
                },
            ],
        }
    )
    cases = [
        (
            "AI workflow engineer building RAG LLM tool calling systems",
            "AI Workflow Console",
        ),
        (
            "Backend engineer building FastAPI PostgreSQL Redis APIs",
            "Backend API Platform",
        ),
        (
            "Mobile Flutter developer building Dart Firebase Android release flows",
            "Flutter Release App",
        ),
        (
            "DevOps engineer building AWS CI/CD Docker Kubernetes infrastructure",
            "Cloud Delivery Pipeline",
        ),
    ]

    for jd_text, expected_project in cases:
        analysis = JDAnalysisService().analyze("", "", jd_text)
        selected = select_relevant_profile_content(profile, analysis)
        rubric = build_scoring_rubric(None, analysis)
        plan = build_jd_resume_plan(
            profile=profile,
            analysis=analysis,
            rubric=rubric,
            selected=selected,
            evidence_cards=extract_evidence_cards(profile),
            settings=JDResumeGenerationSettings(),
        )

        assert plan.project_plan[0].source_label == expected_project


def test_semantic_evidence_retrieval_ranks_backend_evidence_over_ai_only() -> None:
    profile = phase4_retrieval_profile()
    analysis = JDAnalysisService().analyze(
        "Backend Engineer",
        "",
        "Build REST APIs, database services, PostgreSQL queries, Redis caching, and FastAPI reliability.",
    )
    rubric = build_scoring_rubric(None, analysis)

    result = retrieve_relevant_evidence(
        evidence_cards=extract_evidence_cards(profile),
        analysis=analysis,
        rubric=rubric,
    )
    top_experience = [
        item for item in result.ranked_cards if item.source_type == "experience"
    ][0]

    assert result.used is True
    assert top_experience.source_id == "backend_exp"
    assert top_experience.source_id != "ai_exp"
    assert {"experience"} == set(top_experience.safe_for_sections)
    assert "FastAPI" in top_experience.matched_terms


def test_semantic_evidence_retrieval_ranks_mobile_evidence_when_jd_differs() -> None:
    profile = phase4_retrieval_profile()
    analysis = JDAnalysisService().analyze(
        "Mobile Developer",
        "",
        "Ship cross-platform app features with mobile UI, Firebase sync, Android release quality, Flutter, and Dart.",
    )
    rubric = build_scoring_rubric(None, analysis)

    result = retrieve_relevant_evidence(
        evidence_cards=extract_evidence_cards(profile),
        analysis=analysis,
        rubric=rubric,
    )
    top_project = [
        item for item in result.ranked_cards if item.source_type == "project"
    ][0]

    assert top_project.source_id == "mobile_project"
    assert "Flutter" in top_project.matched_terms
    assert "projects" in top_project.safe_for_sections


def test_semantic_evidence_retrieval_ranks_ai_evidence_only_for_ai_jd() -> None:
    profile = phase4_retrieval_profile()
    analysis = JDAnalysisService().analyze(
        "AI Engineer",
        "",
        "Build RAG systems with LLM tool calling, LangGraph workflows, citations, and retrieval evaluation.",
    )
    rubric = build_scoring_rubric(None, analysis)

    result = retrieve_relevant_evidence(
        evidence_cards=extract_evidence_cards(profile),
        analysis=analysis,
        rubric=rubric,
    )
    top_project = [
        item for item in result.ranked_cards if item.source_type == "project"
    ][0]

    assert top_project.source_id == "ai_project"
    assert {"RAG", "LangGraph"} & set(top_project.matched_terms)


def test_evidence_retrieval_fallback_when_disabled() -> None:
    profile = phase4_retrieval_profile()
    analysis = JDAnalysisService().analyze(
        "Backend Engineer",
        "",
        "Build FastAPI PostgreSQL APIs.",
    )

    result = retrieve_relevant_evidence(
        evidence_cards=extract_evidence_cards(profile),
        analysis=analysis,
        disabled=True,
    )
    selected = select_relevant_profile_content(
        profile,
        analysis,
        retrieval_disabled=True,
    )

    assert result.fallback_used is True
    assert result.fallback_reason == "Evidence retrieval disabled."
    assert selected.selected_projects


def test_evidence_retrieval_boosts_planner_and_persists_diagnostics() -> None:
    profile = phase4_retrieval_profile()
    analysis = JDAnalysisService().analyze(
        "Flutter Developer",
        "",
        "Build Flutter and Dart mobile UI with Firebase sync and Android releases.",
    )
    rubric = build_scoring_rubric(None, analysis)
    cards = extract_evidence_cards(profile)
    retrieval = retrieve_relevant_evidence(
        evidence_cards=cards,
        analysis=analysis,
        rubric=rubric,
    )
    selected = select_relevant_profile_content(
        profile,
        analysis,
        rubric=rubric,
        evidence_retrieval=retrieval,
    )
    plan = build_jd_resume_plan(
        profile=profile,
        analysis=analysis,
        rubric=rubric,
        selected=selected,
        evidence_cards=cards,
        settings=JDResumeGenerationSettings(),
        evidence_retrieval=retrieval,
    )
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        apply_plan_to_selected_content(profile, selected, plan),
        JDResumeGenerationSettings(),
        jd_scoring_rubric=rubric,
        resume_plan=plan,
    )
    diagnostics = version.layout_diagnostics["evidence_retrieval"]

    assert plan.project_plan[0].source_id == "mobile_project"
    assert diagnostics["evidence_retrieval_attempted"] is True
    assert diagnostics["evidence_retrieval_used"] is True
    assert diagnostics["retrieval_mode"] == "lexical"
    assert diagnostics["top_project_evidence"][0]["source_id"] == "mobile_project"


def test_resume_planner_guides_generation_and_persists_diagnostics() -> None:
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Planner Candidate"},
            "skills": {
                "backend": ["FastAPI", "PostgreSQL"],
                "mobile": ["Flutter", "Dart", "Firebase"],
            },
            "projects": [
                {
                    "id": "backend_project",
                    "name": "Backend API Platform",
                    "tech_stack": ["FastAPI", "PostgreSQL"],
                    "features": ["Built backend APIs and database workflows."],
                },
                {
                    "id": "mobile_project",
                    "name": "Flutter Release App",
                    "tech_stack": ["Flutter", "Dart", "Firebase"],
                    "features": ["Built Flutter widgets and Firebase release flows."],
                },
            ],
        }
    )
    analysis = JDAnalysisService().analyze(
        "Flutter Developer",
        "",
        "Mobile Flutter developer building Dart Firebase Android release flows.",
    )
    selected = select_relevant_profile_content(profile, analysis)
    rubric = build_scoring_rubric(None, analysis)
    plan = build_jd_resume_plan(
        profile=profile,
        analysis=analysis,
        rubric=rubric,
        selected=selected,
        evidence_cards=extract_evidence_cards(profile),
        settings=JDResumeGenerationSettings(),
    )
    planned_selected = apply_plan_to_selected_content(profile, selected, plan)
    target = _target_from_analysis(analysis)

    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        planned_selected,
        JDResumeGenerationSettings(),
        resume_plan=plan,
    )

    assert version.structured_resume.projects[0].name == "Flutter Release App"
    assert version.layout_diagnostics["jd_resume_plan"]["fallback_used"] is False
    assert (
        version.layout_diagnostics["jd_resume_plan"]["project_priority"][0][
            "source_label"
        ]
        == "Flutter Release App"
    )


def test_resume_planner_fallback_keeps_generation_available() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)

    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    assert "FastAPI" in version.generated_resume_markdown
    assert version.layout_diagnostics["jd_resume_plan"]["fallback_used"] is True


def test_frontend_jd_with_api_terms_infers_frontend_role() -> None:
    analysis = JDAnalysisService().analyze(
        "Frontend React Engineer",
        "",
        (
            "Build React TypeScript UI, Redux state management, API integrations, "
            "accessibility, component tests, and dashboard experiences."
        ),
    )

    assert analysis.role_category == "frontend_engineer"


def test_non_ai_full_stack_jd_does_not_inject_ai_skill_defaults() -> None:
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Full Stack Candidate"},
            "summary": "Engineer building web applications.",
            "skills": {
                "frontend": ["React", "TypeScript"],
                "backend": ["FastAPI", "PostgreSQL", "Redis"],
                "ai": ["RAG", "LLM", "Source Citations"],
            },
            "experience": [
                {
                    "id": "exp_fullstack",
                    "company": "Portal Labs",
                    "role": "Full-Stack Developer",
                    "achievements": [
                        "Reduced workflow completion time by 19% using React screens and FastAPI endpoints."
                    ],
                    "tools": ["React", "TypeScript", "FastAPI", "PostgreSQL"],
                }
            ],
            "certifications": [
                {"name": "RAG Systems Fundamentals", "skills": ["RAG", "LLM"]},
                {"name": "React Accessibility", "skills": ["React", "TypeScript"]},
            ],
        }
    )
    jd = (
        "Build React TypeScript frontends and FastAPI PostgreSQL backends with "
        "REST APIs, authentication, and product workflows."
    )
    analysis = JDAnalysisService().analyze("Full-Stack Developer", "", jd)
    selected = select_relevant_profile_content(profile, analysis)
    rubric = build_scoring_rubric(None, analysis)
    plan = build_jd_resume_plan(
        profile=profile,
        analysis=analysis,
        rubric=rubric,
        selected=selected,
        evidence_cards=extract_evidence_cards(profile),
        settings=JDResumeGenerationSettings(),
    )
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        apply_plan_to_selected_content(profile, selected, plan),
        JDResumeGenerationSettings(),
        jd_scoring_rubric=rubric,
        resume_plan=plan,
    )

    skills = [
        skill.casefold()
        for group in version.structured_resume.skills
        for skill in group.skills
    ]
    certs = [cert.name.casefold() for cert in version.structured_resume.certifications]
    assert "rag" not in skills
    assert "llm apis" not in skills
    assert "rag systems fundamentals" not in certs


def test_sparse_non_ai_backend_resume_does_not_backfill_ai_certification() -> None:
    profile = MasterProfile.model_validate(
        {
            "personal": {"name": "Backend Candidate"},
            "skills": {
                "backend": ["Python", "FastAPI", "PostgreSQL", "Pytest"],
                "ai": ["RAG", "LLM"],
            },
            "experience": [
                {
                    "id": "exp_backend",
                    "company": "ApiCore Labs",
                    "role": "Backend Engineer",
                    "achievements": [
                        "Reduced API latency by 31% by optimizing FastAPI endpoints and PostgreSQL queries."
                    ],
                    "tools": ["Python", "FastAPI", "PostgreSQL", "Pytest"],
                }
            ],
            "certifications": [
                {"name": "FastAPI Backend Testing", "skills": ["FastAPI", "Pytest"]},
                {"name": "RAG Systems Fundamentals", "skills": ["RAG", "LLM"]},
            ],
        }
    )
    analysis = JDAnalysisService().analyze(
        "Python FastAPI Backend Engineer",
        "",
        "Build Python FastAPI REST APIs with PostgreSQL, Pytest, and backend testing.",
    )
    selected = select_relevant_profile_content(profile, analysis)
    rubric = build_scoring_rubric(None, analysis)
    plan = build_jd_resume_plan(
        profile=profile,
        analysis=analysis,
        rubric=rubric,
        selected=selected,
        evidence_cards=extract_evidence_cards(profile),
        settings=JDResumeGenerationSettings(),
    )

    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        apply_plan_to_selected_content(profile, selected, plan),
        JDResumeGenerationSettings(),
        jd_scoring_rubric=rubric,
        resume_plan=plan,
    )

    certs = [cert.name.casefold() for cert in version.structured_resume.certifications]
    assert "fastapi backend testing" in certs
    assert "rag systems fundamentals" not in certs


def test_jd_specific_generation_does_not_include_absent_skill() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)

    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    assert "FastAPI" in version.generated_resume_markdown
    assert "Kubernetes" not in version.generated_resume_markdown
    assert "38%" in version.generated_resume_markdown


def test_basic_review_diagnosis_shape() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    diagnosis = diagnose_jd_resume(
        version.structured_resume,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    assert 0 <= diagnosis.overall_score <= 100
    assert 0 <= diagnosis.truthfulness_score <= 100
    assert diagnosis.comments
    assert diagnosis.suggested_next_actions


def test_review_scoring_shape() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    reports = review_resume(
        version.structured_resume,
        profile,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    scores = combine_review_scores(
        reports,
        version.structured_resume,
        JDResumeGenerationSettings(),
    )

    assert {report.reviewer for report in reports} == {
        "ats",
        "recruiter",
        "technical_hiring_manager",
        "bullet_quality",
        "truthfulness",
    }
    assert 0 <= scores.overall_score <= 100
    assert 0 <= scores.recruiter_score <= 100
    assert 0 <= scores.technical_depth_score <= 100


def test_ats_reviewer_detects_obvious_ats_issues() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.summary = "Uses table layout with columns and icons."

    reports = review_resume(
        version.structured_resume,
        profile,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    ats_report = next(report for report in reports if report.reviewer == "ats")

    assert ats_report.score < 90
    assert "ATS formatting" in ats_report.weak_sections


def test_bullet_reviewer_flags_vague_bullets() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.experience[0].bullets[
        0
    ].text = "Worked on APIs and helped with backend tasks."

    reports = review_resume(
        version.structured_resume,
        profile,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    bullet_report = next(
        report for report in reports if report.reviewer == "bullet_quality"
    )

    assert bullet_report.score < 90
    assert "Bullet wording" in bullet_report.weak_sections


def test_truthfulness_reviewer_flags_unsupported_jd_skills() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.skills[0].skills.append("Kubernetes")

    reports = review_resume(
        version.structured_resume,
        profile,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    truth_report = next(
        report for report in reports if report.reviewer == "truthfulness"
    )

    assert truth_report.score < 95
    assert any("Kubernetes" in finding for finding in truth_report.specific_findings)


def test_rewrite_removes_unsupported_skills_instead_of_adding_them() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.skills[0].skills.append("Kubernetes")

    rewrite = rewrite_weak_resume_sections(
        version.structured_resume,
        profile,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    assert "Kubernetes" not in rewrite.resume.skills[0].skills
    assert any(
        "Removed unsupported JD skill" in item for item in rewrite.applied_changes
    )


def test_rewrite_improves_vague_bullets_when_source_facts_support_it() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    bullet = version.structured_resume.experience[0].bullets[0]
    bullet.text = "Worked on APIs."
    bullet.source_evidence = [
        "Built Python services with FastAPI, Docker, and PostgreSQL."
    ]

    rewrite = rewrite_weak_resume_sections(
        version.structured_resume,
        profile,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    rewritten_text = rewrite.resume.experience[0].bullets[0].text
    assert rewritten_text.startswith("Built Python services")
    assert "Worked on" not in rewritten_text


def test_review_loop_stops_when_score_threshold_is_reached() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    loop = run_resume_review_loop(
        ResumeReviewInput(
            generated_resume_draft=version.structured_resume,
            master_profile=profile,
            jd_analysis=analysis,
            selected_profile_content=selected,
            settings=JDResumeGenerationSettings(),
            stop_if_overall_score_at_least=0,
        )
    )

    assert loop.iteration_history[0].stop_reason == "score_threshold_reached"


def test_review_loop_stops_at_max_iterations() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.skills[0].skills.append("Kubernetes")

    loop = run_resume_review_loop(
        ResumeReviewInput(
            generated_resume_draft=version.structured_resume,
            master_profile=profile,
            jd_analysis=analysis,
            selected_profile_content=selected,
            settings=JDResumeGenerationSettings(),
            max_iterations=1,
            stop_if_overall_score_at_least=100,
            stop_if_no_safe_changes_available=False,
        )
    )

    assert len(loop.iteration_history) == 1
    assert loop.iteration_history[0].stop_reason == "max_iterations_reached"


def test_guardrail_detects_placeholder_terms() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.certifications.append(
        ResumeCertificationItem(
            name="RAG Foundations",
            issuer="Example Learning Platform",
        )
    )
    version.structured_resume.experience[0].bullets[
        0
    ].text = "Improved dummy task completion accuracy from 68% to 86%."

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert "dummy" in result.guardrail_report.placeholder_terms_found
    assert (
        "example learning platform" in result.guardrail_report.placeholder_terms_found
    )
    assert result.guardrail_report.severity == "warning"


def test_guardrail_detects_unsupported_metrics_when_not_source_backed() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.experience[0].bullets[
        0
    ].text = "Reduced manual document review time by 45% through AI extraction."

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert "45%" in result.guardrail_report.unsupported_metrics
    assert "45%" not in result.final_resume.experience[0].bullets[0].text


def test_guardrail_allows_source_backed_metrics() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert "38%" not in result.guardrail_report.unsupported_metrics
    assert "38%" in result.final_resume.experience[0].bullets[0].text


def test_guardrail_does_not_treat_dates_or_contact_as_unsupported_metrics() -> None:
    profile = sample_profile()
    profile.personal.phone = "+1 555 123 4567"
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert "2022" not in result.guardrail_report.unsupported_metrics
    assert "+1 555 123 4567" not in result.guardrail_report.unsupported_metrics


def test_guardrail_removes_unsupported_jd_only_skill() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.skills[0].skills.append("Kubernetes")

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert "Kubernetes" in result.guardrail_report.unsupported_skills
    assert "Kubernetes" not in result.final_resume.skills[0].skills


def test_guardrail_sanitizer_rewrites_dummy_metric_bullets() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.projects[0].bullets[
        0
    ].text = "Built document ingestion pipeline for 5,000 dummy chunks."

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)
    rewritten = result.final_resume.projects[0].bullets[0].text

    assert "dummy" not in rewritten.casefold()
    assert "5,000" not in rewritten
    assert result.guardrail_report.removed_or_rewritten_claims


def test_guardrail_removes_exact_duplicate_bullets() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    duplicate = version.structured_resume.experience[0].bullets[0].model_copy()
    version.structured_resume.experience[0].bullets.append(duplicate)

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    texts = [bullet.text for bullet in result.final_resume.experience[0].bullets]
    assert len(texts) == len(set(texts))
    assert result.guardrail_report.removed_duplicates


def test_guardrail_removes_near_duplicate_and_keeps_stronger_bullet() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    first = (
        version.structured_resume.projects[0]
        .bullets[0]
        .model_copy(
            update={
                "text": "Designed multi-step AI workflows using LLM APIs, tool calling, retrieval, memory, and structured outputs."
            }
        )
    )
    second = (
        version.structured_resume.projects[0]
        .bullets[0]
        .model_copy(
            update={
                "text": "Designed multi-step AI workflows with LLM APIs, tool calling, retrieval, memory, structured outputs, and source citations."
            }
        )
    )
    version.structured_resume.projects[0].bullets = [first, second]

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)
    texts = [bullet.text for bullet in result.final_resume.projects[0].bullets]

    assert len(texts) == 1
    assert "source citations" in texts[0]
    assert result.guardrail_report.removed_duplicates


def test_guardrail_sanitizes_overconfident_seniority_language() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.summary = (
        "Agentic AI Developer with expertise in building world-class systems."
    )

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert "expertise" not in result.final_resume.summary.casefold()
    assert "world-class" not in result.final_resume.summary.casefold()
    assert result.guardrail_report.style_adjustments


def test_guardrail_normalizes_supported_provider_and_architecture_terms() -> None:
    profile = sample_profile()
    profile.skills["ai"] = [
        "LLM APIs",
        "OpenAI API",
        "Gemini API",
        "Claude API",
        "AI Guardrails",
        "Human-in-the-loop Review",
    ]
    profile.skills["backend"].extend(["REST APIs", "Microservice Basics"])
    profile.skills["databases"].extend(["pgvector", "Vector Search"])
    analysis = JDAnalysisService().analyze(
        "Agentic AI Developer",
        "",
        (
            "Build LLM APIs (OpenAI, Gemini, Claude), Microservices, REST, "
            "Postgres pgvector, guardrails, human review, function calling, "
            "tool use, RAG pipelines, and vector DB workflows."
        ),
    )
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.skills[0].skills.extend(
        [
            "LLM APIs (OpenAI, Gemini, Claude)",
            "Microservices",
            "REST",
            "Postgres",
            "Guardrails",
            "Human review",
            "Vector DB",
        ]
    )

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert (
        "LLM APIs (OpenAI, Gemini, Claude)"
        not in result.guardrail_report.unsupported_skills
    )
    assert "Microservices" not in result.guardrail_report.unsupported_skills
    assert "REST" not in result.guardrail_report.unsupported_skills
    assert "Postgres" not in result.guardrail_report.unsupported_skills


def test_guardrail_polishes_source_backed_project_bullet() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    bullet = version.structured_resume.projects[0].bullets[0]
    bullet.text = "Implemented retrieval-grounded chat workflows with source citations and response validation."
    bullet.source_evidence = [
        "Added source citation display so users can inspect which notes were used in an AI answer."
    ]

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert "source citations" in result.final_resume.projects[0].bullets[0].text


def test_guardrail_removes_repeated_outcome_phrases() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    phrase = "to make AI suggestions easier to review before use"
    version.structured_resume.experience[0].bullets[
        0
    ].text = f"Improved workflow task completion rate from 71% to 87% by adding validation {phrase}."
    version.structured_resume.experience[0].bullets.append(
        version.structured_resume.experience[0]
        .bullets[0]
        .model_copy(
            update={
                "text": f"Improved structured output validity from 76% to 93% by refining schemas {phrase}."
            }
        )
    )

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)
    text = render_guardrail_resume(result).casefold()

    assert text.count(phrase) <= 1
    assert result.guardrail_report.repeated_phrases_removed


def test_guardrail_preserves_metric_label_meaning() -> None:
    profile = sample_profile()
    profile.projects[0].impact.append("Improved answer grounding score by 29%.")
    analysis = JDAnalysisService().analyze("Agentic AI Developer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    selected.selected_profile_facts.append("Improved answer grounding score by 29%.")
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.projects[0].bullets[
        0
    ].text = "Improved retrieval precision by 29% through retrieval evaluation."

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)
    text = result.final_resume.projects[0].bullets[0].text.casefold()

    assert "retrieval precision by 29%" not in text
    assert "grounding" in text
    assert result.guardrail_report.metric_label_fixes


def test_guardrail_rewrites_production_grade_when_source_says_production_style() -> (
    None
):
    profile = sample_profile()
    profile.projects[0].impact.append("Built production-style agentic AI workflows.")
    analysis = JDAnalysisService().analyze("Agentic AI Developer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.projects[0].bullets[
        0
    ].text = "Built production-grade agentic AI workflows with FastAPI."

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)

    assert "production-grade" not in render_guardrail_resume(result).casefold()
    assert "production-style" in render_guardrail_resume(result).casefold()


def test_guardrail_score_cap_when_placeholder_remains() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.contact.email = "jane@example.com"

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)
    report = _guardrail_report_with_score(result.guardrail_report, 96)

    assert report.final_score == 70
    assert report.score_cap_reason


def test_guardrail_score_improves_when_sanitizer_fixes_issues() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    version = generate_jd_specific_resume(
        profile,
        _target_from_analysis(analysis),
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.projects[0].bullets[
        0
    ].text = "Built document ingestion pipeline for 5,000 dummy chunks."

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)
    report = _guardrail_report_with_score(result.guardrail_report, 96)

    assert report.final_score > 70
    assert "dummy" not in render_guardrail_resume(result).casefold()


def test_jd_specific_api_success_path(tmp_path: Path) -> None:
    profile_store = MasterProfileStore(tmp_path / "profile")
    profile_store.save_profile(sample_profile())
    target_store = JobTargetStore(tmp_path / "targets")
    version_store = ResumeVersionStore(tmp_path / "versions")

    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    app.dependency_overrides[get_job_target_store] = lambda: target_store
    app.dependency_overrides[get_generated_job_target_store] = lambda: target_store
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    try:
        client = TestClient(app)
        analyzed = client.post(
            "/api/job-targets/analyze",
            json={
                "title": "Senior Backend Engineer",
                "company": "Example",
                "job_description": JD_TEXT,
            },
        )
        assert analyzed.status_code == 200
        target_id = analyzed.json()["target"]["id"]

        generated = client.post(
            "/api/resumes/generate-from-jd",
            json={
                "master_profile_id": "default",
                "job_target_id": target_id,
                "settings": {
                    "target_page_count": 1,
                    "page_limit_mode": "strict",
                    "content_density": "balanced",
                },
            },
        )

        assert generated.status_code == 200
        body = generated.json()
        assert body["resume_version"]["id"]
        assert "FastAPI" in body["resume_version"]["generated_resume_markdown"]
        assert "Kubernetes" not in body["resume_version"]["generated_resume_markdown"]
        assert body["review_diagnosis"]["overall_score"] >= 0
        assert body["review_loop"]["final_scores"]["overall_score"] >= 0
        assert body["review_loop"]["reviewer_reports"]
        assert "Kubernetes" not in body["review_loop"]["final_resume"]["summary"]
        assert body["guardrail_report"]["severity"] in {"pass", "warning", "block"}
        assert body["provider_rewrite_report"]["provider_rewrite_attempted"] is False
        assert body["provider_rewrite_report"]["provider_rewrite_used"] is False
        assert body["provider_rewrite_report"]["ai_primary_attempted"] is False
        assert body["provider_rewrite_report"]["total_bullet_jobs"] > 0
        assert (
            body["provider_rewrite_report"]["deterministic_fallback_count"]
            == body["provider_rewrite_report"]["total_bullet_jobs"]
        )
        assert (
            "deterministic fallback"
            in body["provider_rewrite_report"]["provider_rewrite_failed_reason"]
        )
        diagnostics = body["resume_version"]["layout_diagnostics"][
            "ai_primary_generation_report"
        ]
        retrieval_diagnostics = body["resume_version"]["layout_diagnostics"][
            "evidence_retrieval"
        ]
        assert diagnostics["total_bullet_jobs"] > 0
        assert diagnostics["fallback_bullet_keys"]
        assert retrieval_diagnostics["evidence_retrieval_attempted"] is True
        assert retrieval_diagnostics["evidence_retrieval_used"] is True
        assert retrieval_diagnostics["retrieval_mode"] == "lexical"
        assert retrieval_diagnostics["top_experience_evidence"]
        assert (
            body["resume_version"]["ats_score"]
            == body["review_diagnosis"]["overall_score"]
            == body["review_loop"]["final_scores"]["overall_score"]
            == body["guardrail_report"]["final_score"]
        )
        assert (
            "dummy"
            not in body["resume_version"]["generated_resume_markdown"].casefold()
        )
        saved = version_store.get_resume_version(body["resume_version"]["id"])
        assert saved.layout_diagnostics["ai_primary_generation_report"] == diagnostics
        assert saved.layout_diagnostics["evidence_retrieval"] == retrieval_diagnostics
        critic = body["resume_version"]["layout_diagnostics"]["resume_critic_report"]
        assert critic["scores"]["overall_score"] >= 0
        assert isinstance(critic["issues"], list)
        assert (
            body["resume_version"]["layout_diagnostics"]["resume_critic_before_after"][
                "auto_edit_pass_ran"
            ]
            is False
        )
        assert (
            body["resume_version"]["layout_diagnostics"]["resume_critic_before_after"][
                "behavior"
            ]
            == "suggestions_only"
        )
        assert "resume_edit_suggestions" in body["resume_version"]["layout_diagnostics"]
        assert saved.layout_diagnostics["resume_critic_report"] == critic
        assert saved.layout_diagnostics["resume_critic_summary"]["overall_score"] >= 0
        exported = export_resume_markdown(saved).decode("utf-8")
        assert exported == body["resume_version"]["generated_resume_markdown"]
        assert "dummy" not in exported.casefold()
    finally:
        app.dependency_overrides.clear()


def test_jd_specific_api_reports_ai_jd_analysis_and_rubric(
    tmp_path: Path, monkeypatch
) -> None:
    profile_store = MasterProfileStore(tmp_path / "profile")
    profile_store.save_profile(sample_profile())
    target_store = JobTargetStore(tmp_path / "targets")
    version_store = ResumeVersionStore(tmp_path / "versions")

    class FakeAIService:
        default_provider = "mock"
        providers = {
            "mock": FakeJDAnalyzerProvider("mock"),
            "gemini": FakeJDAnalyzerProvider("gemini", "gemini-test"),
        }

    monkeypatch.setattr(generated_resume_endpoint, "AIService", FakeAIService)

    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    app.dependency_overrides[get_job_target_store] = lambda: target_store
    app.dependency_overrides[get_generated_job_target_store] = lambda: target_store
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    try:
        client = TestClient(app)
        target_id = client.post(
            "/api/job-targets/analyze",
            json={
                "title": "Senior Backend Engineer",
                "company": "Example",
                "job_description": JD_TEXT,
            },
        ).json()["target"]["id"]

        generated = client.post(
            "/api/resumes/generate-from-jd",
            json={
                "master_profile_id": "default",
                "job_target_id": target_id,
                "settings": {
                    "provider": "gemini",
                    "target_page_count": 1,
                    "page_limit_mode": "strict",
                    "content_density": "balanced",
                },
            },
        )

        assert generated.status_code == 200
        body = generated.json()
        diagnostics = body["jd_analysis_diagnostics"]
        assert diagnostics["ai_jd_analysis_attempted"] is True
        assert diagnostics["ai_jd_analysis_used"] is True
        assert diagnostics["jd_role_family"] == "backend_engineer"
        assert body["ai_jd_analysis"]["role_category"] == "backend_engineer"
        assert body["jd_scoring_rubric"]["role_family"] == "backend_engineer"
        layout = body["resume_version"]["layout_diagnostics"]
        assert layout["ai_jd_analysis"] == diagnostics
        assert (
            layout["jd_scoring_rubric"]["scoring_weights"]["required_skill_match"]
            > layout["jd_scoring_rubric"]["scoring_weights"]["page_fit_value"]
        )
        saved = version_store.get_resume_version(body["resume_version"]["id"])
        assert saved.layout_diagnostics["ai_jd_analysis"] == diagnostics
        assert saved.layout_diagnostics["jd_scoring_rubric"]["role_family"] == (
            "backend_engineer"
        )
    finally:
        app.dependency_overrides.clear()


def test_jd_specific_api_accepts_deepseek_modes_and_fingerprints(
    tmp_path: Path, monkeypatch
) -> None:
    profile_store = MasterProfileStore(tmp_path / "profile")
    profile_store.save_profile(sample_profile())
    target_store = JobTargetStore(tmp_path / "targets")
    version_store = ResumeVersionStore(tmp_path / "versions")
    monkeypatch.setattr(generated_resume_endpoint, "AIService", NoKeyAIService)

    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    app.dependency_overrides[get_job_target_store] = lambda: target_store
    app.dependency_overrides[get_generated_job_target_store] = lambda: target_store
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    try:
        client = TestClient(app)
        analyzed = client.post(
            "/api/job-targets/analyze",
            json={
                "title": "Agentic AI Developer",
                "company": "OrbitWorks",
                "job_description": JD_TEXT,
            },
        )
        assert analyzed.status_code == 200
        target_id = analyzed.json()["target"]["id"]

        versions = []
        for provider_mode in ["deepseek_v4_flash", "deepseek_v4_pro"]:
            generated = client.post(
                "/api/resumes/generate-from-jd",
                json={
                    "master_profile_id": "default",
                    "job_target_id": target_id,
                    "settings": {
                        "provider": provider_mode,
                        "target_page_count": 1,
                        "page_limit_mode": "strict",
                        "content_density": "balanced",
                    },
                },
            )
            assert generated.status_code == 200
            versions.append(generated.json()["resume_version"])
    finally:
        app.dependency_overrides.clear()

    flash, pro = versions
    assert flash["provider"] == "deepseek"
    assert flash["model"] == "deepseek-v4-flash"
    assert pro["provider"] == "deepseek"
    assert pro["model"] == "deepseek-v4-pro"
    assert flash["generation_fingerprint"] != pro["generation_fingerprint"]


def test_jd_specific_batch_api_creates_model_labeled_versions(
    tmp_path: Path, monkeypatch
) -> None:
    profile_store = MasterProfileStore(tmp_path / "profile")
    profile_store.save_profile(sample_profile())
    target_store = JobTargetStore(tmp_path / "targets")
    version_store = ResumeVersionStore(tmp_path / "versions")

    class FakeAIService:
        default_provider = "mock"
        providers = {
            "mock": FakeRewriteProvider("mock"),
            "gemini": FakeRewriteProvider("gemini", "gemini-2.5-flash"),
            "deepseek_v4_flash": FakeRewriteProvider("deepseek", "deepseek-v4-flash"),
            "deepseek_v4_pro": FakeRewriteProvider("deepseek", "deepseek-v4-pro"),
        }

    monkeypatch.setattr(generated_resume_endpoint, "AIService", FakeAIService)

    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    app.dependency_overrides[get_job_target_store] = lambda: target_store
    app.dependency_overrides[get_generated_job_target_store] = lambda: target_store
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    try:
        client = TestClient(app)
        analyzed = client.post(
            "/api/job-targets/analyze",
            json={
                "title": "Agentic AI Developer",
                "company": "OrbitWorks",
                "job_description": JD_TEXT,
            },
        )
        target_id = analyzed.json()["target"]["id"]

        response = client.post(
            "/api/resumes/generate-from-jd-batch",
            json={
                "master_profile_id": "default",
                "job_target_id": target_id,
                "provider_modes": [
                    "gemini",
                    "deepseek_v4_flash",
                    "deepseek_v4_pro",
                ],
                "settings": {
                    "target_page_count": 1,
                    "page_limit_mode": "strict",
                    "content_density": "balanced",
                },
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["batch_id"]
    assert [item["provider_mode"] for item in body["results"]] == [
        "gemini",
        "deepseek_v4_flash",
        "deepseek_v4_pro",
    ]
    assert [item["provider_label"] for item in body["results"]] == [
        "Gemini",
        "DeepSeek V4 Flash",
        "DeepSeek V4 Pro",
    ]
    assert {item["status"] for item in body["results"]} == {"success"}
    versions = [item["resume_version"] for item in body["results"]]
    assert len({version["id"] for version in versions}) == 3
    assert len({version["generation_fingerprint"] for version in versions}) == 3
    assert versions[0]["provider"] == "gemini"
    assert versions[1]["provider"] == "deepseek"
    assert versions[1]["model"] == "deepseek-v4-flash"
    assert versions[2]["provider"] == "deepseek"
    assert versions[2]["model"] == "deepseek-v4-pro"
    assert all(item["guardrail_report"] for item in body["results"])
    assert all(item["export_text_report"] for item in body["results"])
    assert all(
        item["provider_rewrite_report"]["provider_rewrite_used"]
        for item in body["results"]
    )
    assert len(version_store.list_resume_versions()) == 3


def test_jd_specific_batch_api_keeps_provider_failure_isolated(
    tmp_path: Path, monkeypatch
) -> None:
    profile_store = MasterProfileStore(tmp_path / "profile")
    profile_store.save_profile(sample_profile())
    target_store = JobTargetStore(tmp_path / "targets")
    version_store = ResumeVersionStore(tmp_path / "versions")
    original = generated_resume_endpoint._generate_reviewed_jd_resume

    class FakeAIService:
        default_provider = "mock"
        providers = {
            "mock": FakeRewriteProvider("mock"),
            "gemini": FakeRewriteProvider("gemini", "gemini-2.5-flash"),
            "deepseek_v4_flash": FakeRewriteProvider("deepseek", "deepseek-v4-flash"),
            "deepseek_v4_pro": FakeRewriteProvider("deepseek", "deepseek-v4-pro"),
        }

    monkeypatch.setattr(generated_resume_endpoint, "AIService", FakeAIService)

    async def fail_flash(**kwargs):
        if kwargs["settings"].provider == "deepseek_v4_flash":
            raise RuntimeError("flash unavailable")
        return await original(**kwargs)

    monkeypatch.setattr(
        generated_resume_endpoint, "_generate_reviewed_jd_resume", fail_flash
    )
    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    app.dependency_overrides[get_job_target_store] = lambda: target_store
    app.dependency_overrides[get_generated_job_target_store] = lambda: target_store
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    try:
        client = TestClient(app)
        target_id = client.post(
            "/api/job-targets/analyze",
            json={
                "title": "Agentic AI Developer",
                "company": "OrbitWorks",
                "job_description": JD_TEXT,
            },
        ).json()["target"]["id"]
        response = client.post(
            "/api/resumes/generate-from-jd-batch",
            json={
                "master_profile_id": "default",
                "job_target_id": target_id,
                "provider_modes": ["gemini", "deepseek_v4_flash", "deepseek_v4_pro"],
                "settings": {
                    "target_page_count": 1,
                    "page_limit_mode": "strict",
                    "content_density": "balanced",
                },
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    results = {item["provider_mode"]: item for item in response.json()["results"]}
    assert results["gemini"]["status"] == "success"
    assert results["deepseek_v4_flash"]["status"] == "failed"
    assert "flash unavailable" in results["deepseek_v4_flash"]["error"]
    assert results["deepseek_v4_pro"]["status"] == "success"
    assert len(version_store.list_resume_versions()) == 2


def test_jd_specific_batch_applies_export_text_validation(
    tmp_path: Path, monkeypatch
) -> None:
    profile_store = MasterProfileStore(tmp_path / "profile")
    profile_store.save_profile(sample_profile())
    target_store = JobTargetStore(tmp_path / "targets")
    version_store = ResumeVersionStore(tmp_path / "versions")
    monkeypatch.setattr(generated_resume_endpoint, "AIService", NoKeyAIService)

    def blocked_export_report(_resume):
        return ExportTextValidationReport(
            export_text_safe=False,
            severity="block",
            malformed_fragments=["Malformed final text."],
            suggested_user_actions=["Review malformed final text before export."],
        )

    monkeypatch.setattr(
        generated_resume_endpoint,
        "validate_resume_export_object",
        blocked_export_report,
    )
    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    app.dependency_overrides[get_job_target_store] = lambda: target_store
    app.dependency_overrides[get_generated_job_target_store] = lambda: target_store
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    try:
        client = TestClient(app)
        target_id = client.post(
            "/api/job-targets/analyze",
            json={
                "title": "Agentic AI Developer",
                "company": "OrbitWorks",
                "job_description": JD_TEXT,
            },
        ).json()["target"]["id"]
        response = client.post(
            "/api/resumes/generate-from-jd-batch",
            json={
                "master_profile_id": "default",
                "job_target_id": target_id,
                "provider_modes": ["gemini", "deepseek_v4_pro"],
                "settings": {
                    "target_page_count": 1,
                    "page_limit_mode": "strict",
                    "content_density": "balanced",
                },
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    for item in response.json()["results"]:
        assert item["status"] == "needs_configuration"
        assert item["export_text_report"]["export_text_safe"] is False
        assert item["guardrail_report"]["severity"] == "block"
        assert item["guardrail_report"]["application_ready"] is False


def test_provider_backed_jd_rewrite_uses_configured_gemini() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    settings = JDResumeGenerationSettings(provider="gemini")
    version = generate_jd_specific_resume(profile, target, analysis, selected, settings)
    provider = FakeRewriteProvider("gemini", "gemini-2.5-flash")

    result = asyncio.run(
        apply_provider_rewrite(
            version=version,
            profile=profile,
            target=target,
            analysis=analysis,
            selected=selected,
            settings=settings,
            provider=provider,
        )
    )

    assert provider.calls
    assert '"model": "gemini-2.5-flash"' in provider.calls[0]["prompt"]
    assert result.report.provider_rewrite_attempted is True
    assert result.report.provider_rewrite_used is True
    assert result.report.provider_rewrite_failed_reason is None
    assert (
        "Provider rewrite attempted: gemini gemini-2.5-flash" in result.version.warnings
    )


def test_provider_backed_jd_rewrite_invalid_json_falls_back() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    settings = JDResumeGenerationSettings(provider="deepseek_v4_pro")
    version = generate_jd_specific_resume(profile, target, analysis, selected, settings)
    provider = FakeRewriteProvider("deepseek", "deepseek-v4-pro", invalid_json=True)

    result = asyncio.run(
        apply_provider_rewrite(
            version=version,
            profile=profile,
            target=target,
            analysis=analysis,
            selected=selected,
            settings=settings,
            provider=provider,
        )
    )

    assert provider.calls
    assert result.report.provider_rewrite_attempted is True
    assert result.report.provider_rewrite_used is False
    assert "non-JSON" in result.report.provider_rewrite_failed_reason
    assert result.version.generated_resume_markdown == version.generated_resume_markdown


def test_provider_backed_jd_rewrite_unsafe_bullet_falls_back_safely() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    settings = JDResumeGenerationSettings(provider="deepseek_v4_flash")
    version = generate_jd_specific_resume(profile, target, analysis, selected, settings)
    provider = FakeRewriteProvider("deepseek", "deepseek-v4-flash", unsafe_bullet=True)

    result = asyncio.run(
        apply_provider_rewrite(
            version=version,
            profile=profile,
            target=target,
            analysis=analysis,
            selected=selected,
            settings=settings,
            provider=provider,
        )
    )

    text = result.version.generated_resume_markdown
    assert provider.calls
    assert "5M users" not in text
    assert "Kubernetes platform" not in text
    assert result.report.fallback_bullets_used
    assert "added_claims" in result.report.validation_failures


def test_jd_specific_title_uses_target_role_not_random_skill() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze(
        "Agentic AI Developer",
        "Example",
        "Agentic AI Developer building LLM workflows, RAG, and Python APIs.",
    )
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    target.title = "Agentic AI Developer"
    target.company = ""

    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    assert version.title == "master_profile.json optimized for Agentic AI Developer"
    assert "optimized for Python" not in version.title


def test_jd_specific_title_uses_company_when_present() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Agentic AI Developer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    target.title = "Agentic AI Developer"
    target.company = "OrbitWorks AI"

    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )

    assert version.title == "Agentic AI Developer resume for OrbitWorks AI"
    assert "Python" not in version.title


def test_jd_specific_resume_uses_precomputed_llm_bullet_outputs() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    settings = JDResumeGenerationSettings(provider="gemini")
    jobs = collect_jd_bullet_rewrite_jobs(profile, target, analysis, selected, settings)
    job = next(item for item in jobs if item.key == "experience.0.bullets.0")
    source_card_id = job.payload.source_evidence_cards[0].id
    llm_text = "Optimized FastAPI endpoints and PostgreSQL queries, reducing API latency by 38%."
    statuses: dict[str, str] = {}
    diagnostics_by_key: dict[str, str] = {}

    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        settings,
        llm_outputs_by_key={
            job.key: json.dumps(
                {
                    "bullet_text": llm_text,
                    "used_source_card_ids": [source_card_id],
                    "used_skills": ["FastAPI", "PostgreSQL"],
                    "used_tools": ["FastAPI", "PostgreSQL"],
                    "used_metrics": ["38%"],
                    "added_claims": [],
                    "risk_flags": [],
                }
            )
        },
        ai_bullet_status_by_key=statuses,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
    )
    report = provider_rewrite_report_from_statuses(
        initial_report=ProviderRewriteReport(
            provider_rewrite_attempted=True,
            provider_rewrite_used=True,
        ),
        ai_bullet_status_by_key=statuses,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
        provider_name="gemini",
        model_name="gemini-2.5-flash",
        total_bullet_jobs=len(jobs),
        late_provider_rewrite_skipped=True,
    )

    assert llm_text in version.generated_resume_markdown
    assert statuses[job.key] == "accepted"
    assert report.ai_primary_attempted is True
    assert report.ai_primary_used is True
    assert report.ai_primary_success_count >= 1
    assert report.deterministic_fallback_count == len(jobs) - 1
    assert report.fallback_bullet_keys
    assert report.late_provider_rewrite_skipped is True


def test_ai_primary_bullets_do_not_place_taskgrid_or_claritytools_under_novalens() -> (
    None
):
    profile = observed_source_boundary_profile()
    jd = (
        "Agentic AI Engineer building React, FastAPI, structured outputs, "
        "AI guardrails, source checks, Redis queues, and recruiter-facing workflows."
    )
    analysis = JDAnalysisService().analyze("Agentic AI Engineer", "OrbitWorks", jd)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    target.title = "Agentic AI Engineer"
    target.company = "OrbitWorks"
    target.raw_job_description = jd
    settings = JDResumeGenerationSettings(target_page_count=2, provider="gemini")
    jobs = collect_jd_bullet_rewrite_jobs(profile, target, analysis, selected, settings)
    nova_jobs = [job for job in jobs if job.key.startswith("experience.0.bullets.")]
    statuses: dict[str, str] = {}
    diagnostics_by_key: dict[str, str] = {}

    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        settings,
        llm_outputs_by_key={
            nova_jobs[0].key: json.dumps(
                {
                    "bullet_text": "Reduced dashboard load time by 34% by memoizing React views and query payloads.",
                    "used_source_card_ids": ["taskgrid-card"],
                    "used_skills": ["React"],
                    "used_tools": ["React"],
                    "used_metrics": ["34%"],
                    "added_claims": [],
                    "risk_flags": [],
                }
            ),
            nova_jobs[1].key: json.dumps(
                {
                    "bullet_text": "Created 6 backend endpoints and built 18 reusable React components for recruiter-facing resume screens.",
                    "used_source_card_ids": ["claritytools-card"],
                    "used_skills": ["React", "FastAPI"],
                    "used_tools": ["React", "FastAPI"],
                    "used_metrics": ["6", "18"],
                    "added_claims": [],
                    "risk_flags": [],
                }
            ),
        },
        ai_bullet_status_by_key=statuses,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
    )
    report = provider_rewrite_report_from_statuses(
        initial_report=ProviderRewriteReport(
            provider_rewrite_attempted=True,
            provider_rewrite_used=True,
        ),
        ai_bullet_status_by_key=statuses,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
        provider_name="gemini",
        model_name="gemini-2.5-flash",
        total_bullet_jobs=len(jobs),
        late_provider_rewrite_skipped=True,
    )

    novalens = next(
        item
        for item in version.structured_resume.experience
        if item.company == "NovaLens AI"
    )
    novalens_text = " ".join(bullet.text for bullet in novalens.bullets).casefold()
    full_text = render_resume_markdown(version.structured_resume).casefold()

    assert "dashboard load time by 34%" not in novalens_text
    assert "background report generation throughput by 2.1x" not in novalens_text
    assert "created 6 backend endpoints" not in novalens_text
    assert "18 reusable react components" not in novalens_text
    assert "structured output validity from 76% to 93%" in novalens_text
    assert statuses[nova_jobs[0].key] == "fallback_used"
    assert statuses[nova_jobs[1].key] == "fallback_used"
    assert diagnostics_by_key[nova_jobs[0].key] == "section_boundary_rejected"
    assert report.section_boundary_rejected_count >= 1
    assert nova_jobs[0].key in report.rejected_bullet_keys
    assert (
        "taskgrid systems" not in full_text or "dashboard load time by 34%" in full_text
    )
    assert (
        "claritytools labs" not in full_text or "structured output review" in full_text
    )


def test_deepseek_flash_precompute_path_falls_back_from_cross_role_output() -> None:
    profile = observed_source_boundary_profile()
    jd = (
        "SignalForge Full-Stack AI Engineer needs React, FastAPI, LangGraph, "
        "tool calling, structured outputs, and source-backed workflows."
    )
    analysis = JDAnalysisService().analyze("Full-Stack AI Engineer", "SignalForge", jd)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    target.title = "Full-Stack AI Engineer"
    target.company = "SignalForge"
    target.raw_job_description = jd
    settings = JDResumeGenerationSettings(provider="deepseek_v4_flash")
    jobs = collect_jd_bullet_rewrite_jobs(profile, target, analysis, selected, settings)
    provider = FlashCrossRoleProvider("deepseek", "deepseek-v4-flash")

    precomputed = asyncio.run(
        precompute_bullet_rewrite_outputs(jobs=jobs, provider=provider)
    )
    statuses: dict[str, str] = {}
    diagnostics_by_key = dict(precomputed.ai_bullet_diagnostics_by_key)
    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        settings,
        llm_outputs_by_key=precomputed.llm_outputs_by_key,
        ai_bullet_status_by_key=statuses,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
    )
    report = provider_rewrite_report_from_statuses(
        initial_report=precomputed.report,
        ai_bullet_status_by_key=statuses,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
        provider_name="deepseek",
        model_name="deepseek-v4-flash",
        total_bullet_jobs=len(jobs),
        late_provider_rewrite_skipped=bool(precomputed.llm_outputs_by_key),
    )
    novalens = next(
        item
        for item in version.structured_resume.experience
        if item.company == "NovaLens AI"
    )
    novalens_text = " ".join(bullet.text for bullet in novalens.bullets).casefold()

    assert "dashboard load time by 34%" not in novalens_text
    assert "18 reusable react components" not in novalens_text
    assert "created 6 backend endpoints" not in novalens_text
    assert any(
        key.startswith("experience.1.") and status == "fallback_used"
        for key, status in statuses.items()
    )
    assert report.deterministic_fallback_count > 0
    assert report.validation_failed_count + report.section_boundary_rejected_count > 0


def test_ai_primary_invalid_json_count_is_reported() -> None:
    profile = sample_profile()
    analysis = JDAnalysisService().analyze("Senior Backend Engineer", "", JD_TEXT)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    settings = JDResumeGenerationSettings(provider="deepseek_v4_pro")
    jobs = collect_jd_bullet_rewrite_jobs(profile, target, analysis, selected, settings)
    provider = FakeRewriteProvider("deepseek", "deepseek-v4-pro", invalid_json=True)

    precomputed = asyncio.run(
        precompute_bullet_rewrite_outputs(jobs=jobs, provider=provider)
    )
    statuses: dict[str, str] = {}
    diagnostics_by_key = dict(precomputed.ai_bullet_diagnostics_by_key)
    generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        settings,
        llm_outputs_by_key=precomputed.llm_outputs_by_key,
        ai_bullet_status_by_key=statuses,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
    )
    report = provider_rewrite_report_from_statuses(
        initial_report=precomputed.report,
        ai_bullet_status_by_key=statuses,
        ai_bullet_diagnostics_by_key=diagnostics_by_key,
        provider_name="deepseek",
        model_name="deepseek-v4-pro",
        total_bullet_jobs=len(jobs),
        late_provider_rewrite_skipped=bool(precomputed.llm_outputs_by_key),
    )

    assert report.invalid_json_count == len(jobs)
    assert report.deterministic_fallback_count == len(jobs)
    assert report.fallback_bullet_keys


def test_realistic_ananya_orbitworks_quality_regression() -> None:
    profile = realistic_ananya_profile()
    jd = (
        "Agentic AI Developer at OrbitWorks AI building LLM-powered agents, "
        "RAG pipelines, FastAPI services, LangGraph workflows, LangChain tools, "
        "PostgreSQL pgvector retrieval, Redis memory, Docker, structured outputs, "
        "function calling, human approval, AI guardrails, prompt regression testing, "
        "and React TypeScript integration."
    )
    analysis = JDAnalysisService().analyze("Agentic AI Developer", "OrbitWorks AI", jd)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    target.title = "Agentic AI Developer"
    target.company = "OrbitWorks AI"
    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.summary = "Agentic AI Developer with extensive experience building production-grade systems and a proven track record."
    version.structured_resume.skills[0].skills.extend(
        ["LLM APIs (OpenAI, Gemini, Claude)", "Microservices"]
    )
    phrase = "to make AI suggestions easier to review before use"
    version.structured_resume.projects[0].bullets[
        0
    ].text = (
        f"Improved retrieval precision by 29% by tuning retrieval evaluation {phrase}."
    )
    version.structured_resume.projects[0].bullets.append(
        version.structured_resume.projects[0]
        .bullets[0]
        .model_copy(
            update={
                "text": f"Improved structured output validity from 76% to 93% by refining schemas {phrase}."
            }
        )
    )

    result = _apply_guardrail(profile, analysis, selected, version.structured_resume)
    text = render_guardrail_resume(result).casefold()

    assert "dummy" not in text
    assert "example" not in text
    assert "llm apis (openai, gemini, claude)" not in [
        item.casefold() for item in result.guardrail_report.unsupported_skills
    ]
    assert "microservices" not in [
        item.casefold() for item in result.guardrail_report.unsupported_skills
    ]
    assert "extensive experience" not in text
    assert "proven track record" not in text
    assert "production-grade" not in text
    assert text.count(phrase) <= 1
    assert version.title == "Agentic AI Developer resume for OrbitWorks AI"


def test_orbitworks_supported_bundles_do_not_collapse_score() -> None:
    profile = realistic_ananya_profile()
    profile.skills["ai"].append("DeepSeek API")
    profile.skills["backend"].append("Microservice Basics")
    profile.skills["devops"].extend(["AWS EC2", "AWS S3", "AWS RDS", "AWS Lambda"])
    jd = (
        "Agentic AI Developer building Python FastAPI services, LLM APIs "
        "(OpenAI, Gemini, Claude, DeepSeek), Microservices, AWS (EC2, S3, RDS, "
        "Lambda), LangGraph, LangChain, RAG, human approval, AI guardrails, "
        "retrieval evaluation, PostgreSQL pgvector, Redis, and Docker."
    )
    analysis = JDAnalysisService().analyze("Agentic AI Developer", "OrbitWorks AI", jd)
    selected = select_relevant_profile_content(profile, analysis)
    target = _target_from_analysis(analysis)
    target.title = "Agentic AI Developer"
    target.company = "OrbitWorks AI"
    version = generate_jd_specific_resume(
        profile,
        target,
        analysis,
        selected,
        JDResumeGenerationSettings(),
    )
    version.structured_resume.skills[0].skills.extend(
        [
            "LLM APIs (OpenAI, Gemini, Claude, DeepSeek)",
            "Microservices",
            "AWS (EC2, S3, RDS, Lambda)",
        ]
    )

    loop = run_resume_review_loop(
        ResumeReviewInput(
            generated_resume_draft=version.structured_resume,
            master_profile=profile,
            jd_analysis=analysis,
            selected_profile_content=selected,
            settings=JDResumeGenerationSettings(),
        )
    )
    result = apply_resume_output_guardrails(
        final_resume=loop.final_resume,
        initial_resume=loop.initial_resume,
        master_profile=profile,
        selected_profile_content=selected,
        jd_analysis=analysis,
        settings=JDResumeGenerationSettings(),
        review_loop=loop,
    )
    report = _guardrail_report_with_score(
        result.guardrail_report, loop.final_scores.overall_score
    )

    unsupported = {
        item.casefold()
        for item in [*report.unsupported_skills, *report.unsupported_tools]
    }
    assert "llm apis (openai, gemini, claude, deepseek)" not in unsupported
    assert "microservices" not in unsupported
    assert "aws (ec2, s3, rds, lambda)" not in unsupported
    assert report.final_score is not None
    assert report.final_score >= 70
    assert loop.final_scores.overall_score >= 70


def test_jd_generation_fingerprint_changes_when_jd_changes(tmp_path: Path) -> None:
    profile_store = MasterProfileStore(tmp_path / "profile")
    profile_store.save_profile(sample_profile())
    target_store = JobTargetStore(tmp_path / "targets")
    version_store = ResumeVersionStore(tmp_path / "versions")

    app.dependency_overrides[get_master_profile_store] = lambda: profile_store
    app.dependency_overrides[get_job_target_store] = lambda: target_store
    app.dependency_overrides[get_generated_job_target_store] = lambda: target_store
    app.dependency_overrides[get_resume_version_store] = lambda: version_store
    try:
        client = TestClient(app)
        first_target = client.post(
            "/api/job-targets/analyze",
            json={
                "title": "Backend Engineer",
                "company": "Example",
                "job_description": JD_TEXT,
            },
        ).json()["target"]["id"]
        second_target = client.post(
            "/api/job-targets/analyze",
            json={
                "title": "Agentic AI Developer",
                "company": "Example",
                "job_description": (
                    "Agentic AI Developer building RAG, LLM workflows, "
                    "retrieval, and Python APIs."
                ),
            },
        ).json()["target"]["id"]

        first = client.post(
            "/api/resumes/generate-from-jd",
            json={"master_profile_id": "default", "job_target_id": first_target},
        ).json()["resume_version"]
        second = client.post(
            "/api/resumes/generate-from-jd",
            json={"master_profile_id": "default", "job_target_id": second_target},
        ).json()["resume_version"]

        assert first["id"] != second["id"]
        assert first["generation_fingerprint"] != second["generation_fingerprint"]
        assert first["generation_pipeline_version"] == "jd-quality-v3"
    finally:
        app.dependency_overrides.clear()


def _apply_guardrail(profile, analysis, selected, resume):
    loop = run_resume_review_loop(
        ResumeReviewInput(
            generated_resume_draft=resume,
            master_profile=profile,
            jd_analysis=analysis,
            selected_profile_content=selected,
            settings=JDResumeGenerationSettings(),
        )
    )
    return apply_resume_output_guardrails(
        final_resume=resume,
        initial_resume=loop.initial_resume,
        master_profile=profile,
        selected_profile_content=selected,
        jd_analysis=analysis,
        settings=JDResumeGenerationSettings(),
        review_loop=loop,
    )


def realistic_ananya_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "personal": {"name": "Ananya Rao", "email": "ananya@domain.dev"},
            "summary": (
                "AI application developer building agentic workflow tools, RAG systems, "
                "and backend APIs."
            ),
            "skills": {
                "languages": ["Python", "TypeScript"],
                "ai": [
                    "LLM APIs",
                    "OpenAI API",
                    "Gemini API",
                    "Claude API",
                    "LangGraph",
                    "LangChain",
                    "RAG",
                    "Embeddings",
                    "Structured Outputs",
                    "Function Calling",
                    "Tool Calling",
                    "Human-in-the-loop Review",
                    "Prompt Regression Testing",
                    "Retrieval Evaluation",
                    "AI Guardrails",
                ],
                "backend": ["FastAPI", "REST APIs", "Microservice Basics"],
                "frontend": ["React", "TypeScript"],
                "databases": ["PostgreSQL", "pgvector", "Redis", "Vector Search"],
                "devops": ["Docker"],
            },
            "experience": [
                {
                    "id": "clearstack_ai",
                    "company": "ClearStack AI",
                    "role": "AI Application Engineer",
                    "start_date": "2023",
                    "end_date": "Present",
                    "achievements": [
                        "Improved answer grounding score by 29% by adding retrieval evaluation, source citations, and fallback handling.",
                        "Improved workflow task completion rate from 71% to 87% by adding workflow memory, tool-call validation, and structured execution paths.",
                        "Improved structured output validity from 76% to 93% by refining JSON schemas, retry prompts, examples, and validation rules.",
                    ],
                    "tools": [
                        "Python",
                        "FastAPI",
                        "LangGraph",
                        "LangChain",
                        "PostgreSQL",
                        "pgvector",
                        "Redis",
                        "Docker",
                    ],
                }
            ],
            "projects": [
                {
                    "id": "opsagent_platform",
                    "name": "OpsAgent Platform",
                    "description": "Production-style agentic AI workflow platform.",
                    "tech_stack": [
                        "Python",
                        "FastAPI",
                        "LangGraph",
                        "LangChain",
                        "Redis",
                        "Docker",
                    ],
                    "features": [
                        "Built tool-using workflow agents with human approval queues.",
                        "Added function calling, structured outputs, and failure recovery paths.",
                    ],
                    "impact": [
                        "Improved workflow task completion rate from 71% to 87%."
                    ],
                },
                {
                    "id": "knowledge_agent_rag",
                    "name": "Knowledge Agent RAG",
                    "description": "RAG project with citations and retrieval evaluation.",
                    "tech_stack": ["PostgreSQL", "pgvector", "RAG", "Embeddings"],
                    "features": [
                        "Built retrieval pipeline with chunking, embeddings, pgvector search, citations, and fallback handling."
                    ],
                    "impact": [
                        "Improved retrieval precision@5 from 64% to 86%.",
                        "Improved answer grounding score by 29%.",
                    ],
                },
            ],
            "education": [],
            "certifications": [],
        }
    )


def _target_from_analysis(analysis):
    from app.schemas.job_target import JobTarget

    return JobTarget(
        title="Senior Backend Engineer",
        company="Example",
        raw_job_description=JD_TEXT,
        inferred_role_category=analysis.role_category,
        required_skills=analysis.required_skills,
        preferred_skills=analysis.preferred_skills,
        responsibilities=analysis.responsibilities,
        keywords=analysis.keywords,
        seniority_signal=analysis.seniority_signal,
    )


def render_guardrail_resume(result) -> str:
    from app.services.resume_markdown_renderer import render_resume_markdown

    return render_resume_markdown(result.final_resume)
