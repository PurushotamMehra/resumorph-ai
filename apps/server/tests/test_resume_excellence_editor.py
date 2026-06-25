from app.schemas.generated_resume import (
    ResumeBulletItem,
    ResumeCertificationItem,
    ResumeContact,
    ResumeEducationItem,
    ResumeExperienceItem,
    ResumeGenerationOptions,
    ResumeProjectItem,
    ResumeSkillGroup,
    StructuredResume,
)
from app.schemas.job_target import JDAnalysis, JDResumeGenerationSettings
from app.schemas.master_profile import MasterProfile
from app.services.resume_excellence_editor import (
    build_resume_blueprint,
    edit_resume_for_excellence,
    polish_summary,
    select_best_bullets,
    strengthen_project_bullet,
)
from app.services.resume_export_text_validator import validate_resume_export_object
from app.services.resume_markdown_renderer import render_resume_markdown
from app.services.resume_role_playbooks import (
    DEFAULT_PLAYBOOK,
    ENGINEERING_AI_PLAYBOOK,
    UNIVERSAL_RESUME_RULES,
    get_resume_playbook,
)


def full_stack_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "personal": {"name": "Ishaan Kulkarni", "email": "ishaan@example.com"},
            "summary": "Full-stack developer building AI systems.",
            "skills": {
                "languages": ["Python", "TypeScript", "Dart"],
                "frontend": ["React"],
                "backend": ["FastAPI", "REST APIs"],
                "databases": ["PostgreSQL", "pgvector", "Redis"],
                "devops": ["Docker"],
                "ai": [
                    "RAG",
                    "Embeddings",
                    "Vector Search",
                    "LLM APIs",
                    "Structured Outputs",
                    "Source Citations",
                    "Streaming AI Responses",
                    "Streaming AI UI",
                    "Retrieval Evaluation",
                    "Feedback Flows",
                    "LangGraph",
                ],
                "styling": ["Tailwind CSS"],
                "mobile": ["Flutter", "Riverpod", "Firebase"],
            },
            "experience": [
                {
                    "id": "novalens",
                    "company": "NovaLens AI",
                    "role": "Full-Stack AI Engineer",
                    "start_date": "2025-04",
                    "end_date": "Present",
                    "achievements": [
                        "Built citation-backed AI review flows that reduced unsupported answers by 38%.",
                        "Improved retrieval precision@5 from 63% to 85% using pgvector indexing and evaluation checks.",
                        "Implemented source citations and admin review flows to improve answer traceability and reduce unsupported responses.",
                    ],
                    "responsibilities": [
                        "Built React, TypeScript, FastAPI, PostgreSQL, Redis, and Docker services for AI workflows."
                    ],
                    "tools": [
                        "React",
                        "TypeScript",
                        "Python",
                        "FastAPI",
                        "PostgreSQL",
                        "pgvector",
                        "Redis",
                        "Docker",
                        "LangChain",
                        "OpenAI API",
                        "Tailwind CSS",
                        "GitHub",
                        "Website",
                    ],
                },
                {
                    "id": "pixelcraft",
                    "company": "PixelCraft",
                    "role": "Flutter Intern",
                    "start_date": "2024-10",
                    "end_date": "2025-03",
                    "achievements": ["Built Flutter screens for internship tasks."],
                    "tools": ["Flutter", "Dart"],
                },
            ],
            "projects": [
                {
                    "id": "insightchat",
                    "name": "InsightChat AI",
                    "description": "Full-stack RAG knowledge assistant with document upload, AI chat, source citation panels, feedback controls, and admin review workflows.",
                    "tech_stack": [
                        "React",
                        "TypeScript",
                        "Python",
                        "FastAPI",
                        "PostgreSQL",
                        "pgvector",
                        "Redis",
                        "Docker",
                    ],
                    "features": [
                        "Built document upload, chunking, pgvector search, streaming AI chat, source citation panels, feedback controls, and admin review workflows."
                    ],
                    "metrics": [
                        "Indexed 15,000 document chunks.",
                        "Improved retrieval precision@5 from 63% to 85%.",
                        "Reduced unsupported answers by 38% using citation-backed answer generation, evidence checks, and fallback handling.",
                    ],
                    "ai_concepts": [
                        "RAG",
                        "Embeddings",
                        "Vector Search",
                        "Source Citations",
                        "Retrieval Evaluation",
                    ],
                },
                {
                    "id": "workflowpilot",
                    "name": "WorkflowPilot AI",
                    "description": "Full-stack workflow automation app that turns user requests into multi-step AI workflows with tool calling, task tracking, human approval, and action history.",
                    "tech_stack": [
                        "Next.js",
                        "React",
                        "TypeScript",
                        "FastAPI",
                        "LangGraph",
                        "PostgreSQL",
                        "Redis",
                        "Docker",
                        "OpenAI API",
                    ],
                    "features": [
                        "Built dashboard review flows, structured outputs, tool calling, task tracking, human approval checkpoints, action history, and approval workflows."
                    ],
                    "metrics": [
                        "Achieved 81% benchmark task completion.",
                        "Reduced repeated task setup time by 44% using reusable workflow templates and persisted user preferences.",
                        "Validated 9 tool integrations with schema checks and failure handling.",
                    ],
                    "ai_concepts": ["Structured Outputs", "Guardrails", "Tool Calling"],
                },
                {
                    "id": "readwise",
                    "name": "Readwise Mobile",
                    "description": "Flutter reading app.",
                    "tech_stack": ["Flutter", "Dart", "Firebase"],
                    "features": ["Built Flutter reading flows and release screens."],
                    "mobile_concepts": ["Flutter", "Android"],
                },
                {
                    "id": "taskmate",
                    "name": "TaskMate Flutter",
                    "description": "Offline task app.",
                    "tech_stack": ["Flutter", "Dart", "Riverpod"],
                    "features": ["Built offline-first task flows with Riverpod."],
                    "mobile_concepts": ["Flutter", "Offline-first UX"],
                },
                {
                    "id": "eventhub",
                    "name": "EventHub Service",
                    "description": "Backend event API.",
                    "tech_stack": [
                        "Python",
                        "FastAPI",
                        "PostgreSQL",
                        "Redis",
                        "Docker",
                    ],
                    "features": ["Built APIs, queues, tests, and Redis caching."],
                    "backend_concepts": ["REST APIs", "PostgreSQL", "Redis"],
                },
                {
                    "id": "opsagent",
                    "name": "OpsAgent Platform",
                    "description": "Agentic workflow platform.",
                    "tech_stack": ["Python", "LangGraph"],
                    "features": [
                        "Built planner-executor workflows with tool calling, structured outputs, and human approval."
                    ],
                    "ai_concepts": ["LangGraph", "Tool Calling", "Human Approval"],
                },
                {
                    "id": "knowledge",
                    "name": "Knowledge Agent RAG",
                    "description": "RAG assistant with retrieval and citations.",
                    "tech_stack": ["Python", "RAG", "pgvector"],
                    "features": [
                        "Built retrieval, citations, fallback handling, and retrieval evaluation."
                    ],
                    "ai_concepts": ["RAG", "Source Citations", "Retrieval Evaluation"],
                },
            ],
            "education": [
                {
                    "institution": "Pune Institute of Computer Technology",
                    "degree": "BE",
                    "branch": "Computer Engineering",
                    "end_date": "2026",
                    "notes": "Coursework and college details.",
                }
            ],
            "certifications": [
                {
                    "name": "DeepLearning.AI LangChain for LLM Application Development",
                    "issuer": "DeepLearning.AI",
                    "skills": ["LangChain", "LLM APIs"],
                },
                {
                    "name": "Building RAG Applications with Vector Databases",
                    "issuer": "DeepLearning.AI",
                    "skills": ["RAG", "Vector Search", "pgvector"],
                },
                {
                    "name": "Building Agentic Applications with LangGraph",
                    "issuer": "DeepLearning.AI",
                    "skills": ["LangGraph", "Tool Calling"],
                },
                {
                    "name": "Flutter Development",
                    "issuer": "Google",
                    "skills": ["Flutter", "Dart"],
                },
                {
                    "name": "Jira Fundamentals",
                    "issuer": "Atlassian",
                    "skills": ["Jira"],
                },
            ],
        }
    )


def full_stack_resume() -> StructuredResume:
    return StructuredResume(
        contact=ResumeContact(name="Ishaan Kulkarni"),
        summary=(
            "Proven experience building AI systems. experienced in React, "
            "FastAPI, RAG, and Docker for 1-3 years."
        ),
        skills=[
            ResumeSkillGroup(
                label="Targeted Skills",
                skills=[
                    "React",
                    "TypeScript",
                    "Python",
                    "FastAPI",
                    "PostgreSQL",
                    "pgvector",
                    "Redis",
                    "Docker",
                    "LangChain",
                    "OpenAI API",
                    "Tailwind CSS",
                    "GitHub",
                    "Website",
                    "RAG",
                    "Docker",
                    "VS Code",
                ],
            ),
            ResumeSkillGroup(label="Empty", skills=[]),
        ],
        experience=[
            ResumeExperienceItem(
                title="Full-Stack AI Engineer",
                company="NovaLens AI",
                start_date="2025-04",
                end_date="",
                bullets=[
                    ResumeBulletItem(
                        text="Implemented source citations and admin review flows to improve answer traceability and reduce unsupported responses.",
                        source_evidence=[
                            "Built citation-backed AI review flows that reduced unsupported answers by 38%."
                        ],
                    ),
                    ResumeBulletItem(
                        text="Improved retrieval precision@5 from 63% to 85% using pgvector indexing and evaluation checks.",
                        source_evidence=[
                            "Improved retrieval precision@5 from 63% to 85% using pgvector indexing and evaluation checks."
                        ],
                    ),
                    ResumeBulletItem(
                        text="Worked on AI features.",
                        source_evidence=[
                            "Built React and FastAPI services for AI workflows."
                        ],
                    ),
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name="InsightChat AI",
                technologies=[
                    "React",
                    "TypeScript",
                    "Python",
                    "FastAPI",
                    "PostgreSQL",
                    "pgvector",
                    "Redis",
                    "Docker",
                    "LangChain",
                    "OpenAI API",
                    "Tailwind CSS",
                    "GitHub",
                    "Website",
                ],
                links=[
                    {"label": "GitHub", "url": "https://github.com/example/insight"},
                    {"label": "Website", "url": "https://insight.example.com"},
                ],
                bullets=[
                    ResumeBulletItem(
                        text="Built AI chat to improve user experience.",
                        source_evidence=[
                            "Built document upload, chunking, pgvector search, streaming AI chat, source citation panels, feedback controls, and admin review workflows."
                        ],
                    )
                ],
            ),
            ResumeProjectItem(
                name="WorkflowPilot AI",
                technologies=[
                    "Next.js",
                    "React",
                    "TypeScript",
                    "FastAPI",
                    "LangGraph",
                    "PostgreSQL",
                    "Redis",
                    "Docker",
                    "GitHub",
                    "Website",
                ],
                links=[
                    {"label": "GitHub", "url": "https://github.com/example/workflow"},
                    {"label": "Website", "url": "https://workflow.example.com"},
                ],
                bullets=[
                    ResumeBulletItem(
                        text="Built full-stack workflow automation app that turns user requests into multi-step AI workflows with tool calling, task tracking, human approval, and action history with Python, TypeScript, FastAPI, React, PostgreSQL, OpenAI, Docker, Redis, reduced repeated task setup time by 44% through reusable workflow templates and persisted user preferences.",
                        source_evidence=[
                            "Reduced repeated task setup time by 44% using reusable workflow templates and persisted user preferences."
                        ],
                    )
                ],
            ),
            ResumeProjectItem(
                name="Readwise Mobile",
                technologies=["Flutter"],
                bullets=[ResumeBulletItem(text="Built mobile screens.")],
            ),
        ],
        education=[
            ResumeEducationItem(
                institution="Pune Institute of Computer Technology",
                degree="BE Computer Engineering",
                graduation_date="2026",
                details=["Coursework and college details."],
            )
        ],
        certifications=[
            ResumeCertificationItem(
                name="Jira Fundamentals", issuer="Atlassian", skills=["Jira"]
            ),
            ResumeCertificationItem(
                name="DeepLearning.AI LangChain for LLM Application Development",
                issuer="DeepLearning.AI",
                skills=["LangChain", "LLM APIs"],
            ),
            ResumeCertificationItem(
                name="Flutter Development", issuer="Google", skills=["Flutter"]
            ),
        ],
    )


def full_stack_analysis() -> JDAnalysis:
    return JDAnalysis(
        required_skills=[
            "React",
            "TypeScript",
            "Python",
            "FastAPI",
            "PostgreSQL",
            "pgvector",
            "Redis",
            "Docker",
            "RAG",
        ],
        preferred_skills=["Source Citations", "Streaming AI Responses"],
        tools_platforms_frameworks=[
            "Embeddings",
            "Vector Search",
            "LLM APIs",
            "Structured Outputs",
            "Retrieval Evaluation",
            "Tailwind CSS",
        ],
        keywords=["full-stack", "AI", "RAG", "React", "FastAPI"],
        role_category="full_stack_engineer",
    )


def test_date_invariant_repairs_current_role_and_machine_dates() -> None:
    result = edit_resume_for_excellence(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="Full-stack AI Engineer with RAG, React, FastAPI, pgvector.",
    )

    item = result.resume.experience[0]
    assert item.start_date == "Apr 2025"
    assert item.end_date == "Present"
    assert "Apr 2025 - Present" in result.markdown
    assert validate_resume_export_object(result.resume).date_issues == []


def test_role_playbook_boundary_keeps_universal_and_engineering_rules_separate() -> (
    None
):
    assert "proven ability" in UNIVERSAL_RESUME_RULES.summary_banned_phrases
    assert ENGINEERING_AI_PLAYBOOK.compact_project_tech_stack
    assert not DEFAULT_PLAYBOOK.compact_project_tech_stack

    sales_playbook = get_resume_playbook(
        role_category="unknown",
        target_role="Account Executive",
        job_description="Own pipeline, discovery calls, CRM hygiene, and renewal motion.",
        analysis=JDAnalysis(role_category="unknown"),
    )
    engineering_playbook = get_resume_playbook(
        role_category="full_stack_engineer",
        target_role="Full-Stack AI Engineer",
        job_description="React FastAPI RAG pgvector",
    )

    assert sales_playbook.role_family == "general"
    assert engineering_playbook.role_family == "engineering_ai"


def test_engineering_terms_not_forced_into_generic_non_technical_resume() -> None:
    generic = StructuredResume(
        summary="Operations manager with hands-on experience improving team workflows.",
        skills=[
            ResumeSkillGroup(label="Operations", skills=["CRM", "Process Improvement"])
        ],
    )

    result = edit_resume_for_excellence(
        generic,
        analysis=JDAnalysis(
            role_category="unknown",
            required_skills=["CRM"],
            keywords=["operations", "process"],
        ),
        settings=JDResumeGenerationSettings(),
        target_role="Operations Manager",
        job_description="Improve business processes, CRM hygiene, and stakeholder workflows.",
    )
    skills = [skill for group in result.resume.skills for skill in group.skills]

    assert "CRM" in skills
    assert "RAG" not in skills
    assert "pgvector" not in skills


def test_summary_polish_removes_inflation_grammar_bug_and_jd_year_range() -> None:
    blueprint = build_resume_blueprint(
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        selected=None,
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="Requires 1-3 years building RAG apps.",
        evidence_cards=[],
    )

    summary = polish_summary(
        "Proven experience with AI systems. experienced in RAG and extensive experience for 1-3 years.",
        blueprint,
        strict=True,
    )

    assert "Proven experience" not in summary
    assert "extensive experience" not in summary
    assert "systems. experienced in" not in summary
    assert "1-3 years" not in summary
    assert len(summary) <= 360


def test_summary_finalizer_removes_risky_phrasing_and_incomplete_endings() -> None:
    blueprint = build_resume_blueprint(
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        selected=None,
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="RAG source citations fallback handling.",
        evidence_cards=[],
    )

    summary = polish_summary(
        "Proven ability to ship production-ready AI features autonomously. achieved 85% retrieval precision through source-grounded generation and automated.",
        blueprint,
        strict=True,
    )

    assert "Proven ability" not in summary
    assert "production-ready" not in summary
    assert "autonomously" not in summary
    assert not summary.endswith("and automated.")
    assert len([part for part in summary.split(".") if part.strip()]) <= 2


def test_repeated_phrase_cleanup_preserves_specific_outcome() -> None:
    result = edit_resume_for_excellence(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="RAG citations and review workflows.",
    )
    text = result.markdown

    assert "to improve answer traceability and reduce unsupported responses" not in text
    assert "to improve user experience" not in text
    assert "Reduced unsupported answers by 38%" in text


def test_best_bullet_selector_keeps_metric_rich_relevant_bullet() -> None:
    blueprint = build_resume_blueprint(
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        selected=None,
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="RAG retrieval role.",
        evidence_cards=[],
    )
    strong = ResumeBulletItem(
        text="Improved retrieval precision@5 from 63% to 85% using pgvector indexing and evaluation checks.",
        source_evidence=[
            "Improved retrieval precision@5 from 63% to 85% using pgvector indexing and evaluation checks."
        ],
    )
    weak = ResumeBulletItem(
        text="Worked on retrieval features.",
        source_evidence=["Built retrieval features."],
    )

    kept, removed = select_best_bullets([weak, strong], blueprint, limit=1)

    assert "retrieval precision@5 from 63% to 85%" in kept[0].text
    assert weak.text in removed


def test_project_bullet_strengthening_uses_source_metrics_without_inventing() -> None:
    profile = full_stack_profile()
    source_project = profile.projects[0].model_dump(mode="json")
    project = ResumeProjectItem(name="InsightChat AI", technologies=["React", "RAG"])
    blueprint = build_resume_blueprint(
        profile=profile,
        analysis=full_stack_analysis(),
        selected=None,
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="RAG assistant role.",
        evidence_cards=[],
    )

    bullet = strengthen_project_bullet(project, source_project, blueprint)

    assert bullet is not None
    assert "retrieval precision@5 from 63% to 85%" in bullet.text
    assert "15,000" not in bullet.text or "15,000 document chunks" in bullet.text
    assert "99%" not in bullet.text


def test_role_specific_project_selection_prefers_expected_projects() -> None:
    cases = [
        (
            "Full-Stack AI Engineer",
            "React FastAPI RAG pgvector",
            ["InsightChat AI", "WorkflowPilot AI"],
        ),
        (
            "Flutter Mobile Developer",
            "Flutter Dart Firebase offline Android",
            ["Readwise Mobile", "TaskMate Flutter"],
        ),
        (
            "Backend Engineer",
            "Python FastAPI PostgreSQL Redis Docker APIs",
            ["EventHub Service"],
        ),
        (
            "Agentic AI Developer",
            "LangGraph tool calling human approval RAG",
            ["OpsAgent Platform", "Knowledge Agent RAG"],
        ),
        (
            "Technical Product Manager",
            "product requirements user stories acceptance criteria feedback loops",
            ["WorkflowPilot AI"],
        ),
    ]

    for role, jd, expected in cases:
        result = edit_resume_for_excellence(
            _resume_with_all_projects(),
            profile=full_stack_profile(),
            analysis=JDAnalysis(
                required_skills=[],
                preferred_skills=[],
                keywords=jd.split(),
                role_category="unknown",
            ),
            settings=JDResumeGenerationSettings(),
            target_role=role,
            job_description=jd,
        )
        names = [project.name for project in result.resume.projects]
        for name in expected:
            assert name in names


def test_skills_selection_is_supported_targeted_and_deduped() -> None:
    result = edit_resume_for_excellence(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="React TypeScript Python FastAPI PostgreSQL pgvector Redis RAG.",
    )
    skills = [skill for group in result.resume.skills for skill in group.skills]

    for expected in [
        "React",
        "TypeScript",
        "Python",
        "FastAPI",
        "PostgreSQL",
        "pgvector",
        "Redis",
        "RAG",
        "Embeddings",
        "Vector Search",
        "LLM APIs",
        "Source Citations",
        "Retrieval Evaluation",
    ]:
        assert expected in skills
    ai_group = next(group for group in result.resume.skills if group.label == "AI")
    assert ai_group.skills != ["LLM", "RAG", "LangChain"]
    assert 5 <= len(ai_group.skills) <= 8
    assert all(group.skills for group in result.resume.skills)
    assert skills.count("Docker") == 1
    assert "VS Code" not in skills
    assert "GitHub" not in skills
    assert "Website" not in skills


def test_project_header_compaction_removes_links_and_caps_tech_stack() -> None:
    result = edit_resume_for_excellence(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="Full-stack AI Engineer with React FastAPI pgvector RAG source citations.",
    )

    for project in result.resume.projects:
        assert len(project.technologies) <= 7
        assert "GitHub" not in project.technologies
        assert "Website" not in project.technologies
        assert not project.links
    insight = next(
        project
        for project in result.resume.projects
        if project.name == "InsightChat AI"
    )
    assert {"React", "TypeScript", "FastAPI", "PostgreSQL", "pgvector"} <= set(
        insight.technologies
    )
    assert "GitHub" not in render_resume_markdown(result.resume)
    assert "Website" not in render_resume_markdown(result.resume)


def test_sentence_assembly_repairs_run_on_project_bullet() -> None:
    result = edit_resume_for_excellence(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="Workflow automation with tool calling, human approval, LangGraph, Redis, Docker.",
    )
    workflow = next(
        project
        for project in result.resume.projects
        if project.name == "WorkflowPilot AI"
    )

    assert all(len(bullet.text.split()) <= 42 for bullet in workflow.bullets)
    assert all(
        "with Python, TypeScript, FastAPI, React, PostgreSQL, OpenAI, Docker, Redis, reduced"
        not in bullet.text
        for bullet in workflow.bullets
    )
    assert any(
        "44%" in bullet.text
        or "81% benchmark task completion" in bullet.text
        or "81% of benchmark workflow tasks" in bullet.text
        for bullet in workflow.bullets
    )


def test_one_page_budget_limits_certifications_and_keeps_education_compact() -> None:
    result = edit_resume_for_excellence(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(
            target_page_count=1, page_limit_mode="strict"
        ),
        target_role="Full-Stack AI Engineer",
        job_description="React FastAPI RAG role.",
    )

    assert len(result.resume.certifications) <= 2
    assert len(result.resume.education) == 1
    assert result.resume.education[0].details == []


def test_sparse_strict_resume_restores_relevant_certification_without_filler() -> None:
    sparse = full_stack_resume()
    sparse.projects = sparse.projects[:1]
    sparse.projects[0].bullets = sparse.projects[0].bullets[:1]
    sparse.certifications = []

    result = edit_resume_for_excellence(
        sparse,
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(
            target_page_count=1, page_limit_mode="strict"
        ),
        target_role="Full-Stack AI Engineer",
        job_description="RAG vector database source citations role.",
    )

    cert_names = [cert.name for cert in result.resume.certifications]
    assert any("RAG" in name or "LangGraph" in name for name in cert_names)
    assert "Jira Fundamentals" not in cert_names
    assert len(result.resume.certifications) <= 2


def test_full_stack_ai_regression_fixture_remains_source_backed() -> None:
    result = edit_resume_for_excellence(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=ResumeGenerationOptions(
            target_page_count=1,
            page_limit_mode="strict",
            target_role="Full-Stack AI Engineer",
            job_description="Full-stack AI RAG React FastAPI pgvector source citations.",
        ),
        target_role="Full-Stack AI Engineer",
        job_description="Full-stack AI RAG React FastAPI pgvector source citations.",
    )
    text = result.markdown

    assert "Apr 2025 - Present" in text
    assert "Proven experience" not in text
    assert ". experienced" not in text
    assert "answer traceability and reduce unsupported responses" not in text
    insight = next(
        project
        for project in result.resume.projects
        if project.name == "InsightChat AI"
    )
    assert any(
        "retrieval precision@5 from 63% to 85%" in bullet.text
        or "Reduced unsupported answers by 38%" in bullet.text
        or "15,000 document chunks" in bullet.text
        for bullet in insight.bullets
    )
    workflow = next(
        (
            project
            for project in result.resume.projects
            if project.name == "WorkflowPilot AI"
        ),
        None,
    )
    if workflow:
        assert any(
            "81% benchmark task completion" in bullet.text
            or "81% of benchmark workflow tasks" in bullet.text
            or "44%" in bullet.text
            for bullet in workflow.bullets
        )
    assert validate_resume_export_object(result.resume).export_text_safe


def test_repeated_traceability_and_risky_wording_are_rewritten() -> None:
    resume = full_stack_resume()
    resume.summary = "Proven ability to ship production-ready AI features."
    resume.projects[1].bullets = [
        ResumeBulletItem(
            text="Achieved 81% benchmark task completion autonomously for source-backed answer traceability.",
            source_evidence=[
                "Achieved 81% benchmark task completion after adding tool-call validation and workflow memory."
            ],
        ),
        ResumeBulletItem(
            text="Built admin dashboards to enhance trust and usability for source-backed answer traceability.",
            source_evidence=[
                "Built admin review dashboards for low-confidence AI responses."
            ],
        ),
    ]

    result = edit_resume_for_excellence(
        resume,
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description="agent workflow guardrails source citations",
    )
    text = result.markdown

    assert "source-backed answer traceability" not in text
    assert text.casefold().count("answer traceability") == 0
    assert "autonomously" not in text
    assert "without developer intervention" in text
    assert "production-ready" not in result.resume.summary


def test_full_stack_regression_keeps_project_depth_and_readability() -> None:
    result = edit_resume_for_excellence(
        full_stack_resume(),
        profile=full_stack_profile(),
        analysis=full_stack_analysis(),
        settings=JDResumeGenerationSettings(),
        target_role="Full-Stack AI Engineer",
        job_description=(
            "SignalForge AI Full-Stack AI Engineer building React FastAPI RAG "
            "source citations fallback handling retrieval evaluation and streaming AI UI."
        ),
    )
    text = result.markdown
    insight = next(
        project
        for project in result.resume.projects
        if project.name == "InsightChat AI"
    )
    workflow = next(
        project
        for project in result.resume.projects
        if project.name == "WorkflowPilot AI"
    )

    assert "Apr 2025 - Present" in text
    assert len(insight.bullets) >= 2
    assert any(
        "retrieval precision@5 from 63% to 85%" in bullet.text
        for bullet in insight.bullets
    )
    assert any(
        "unsupported answers by 38%" in bullet.text for bullet in insight.bullets
    )
    assert any(
        "source citation" in bullet.text.casefold()
        or "retrieval evaluation" in bullet.text.casefold()
        or "fallback handling" in bullet.text.casefold()
        for bullet in [*insight.bullets, *workflow.bullets]
    )
    assert all(
        len(bullet.text.split()) <= 42
        for project in result.resume.projects
        for bullet in project.bullets
    )
    assert "GitHub" not in " ".join(
        project.name + " " + " ".join(project.technologies)
        for project in result.resume.projects
    )
    assert "Website" not in text
    assert "production-ready" not in text
    assert "Proven ability" not in text


def _resume_with_all_projects() -> StructuredResume:
    profile = full_stack_profile()
    return StructuredResume(
        contact=ResumeContact(name="Ishaan Kulkarni"),
        summary="Developer with hands-on experience.",
        skills=[
            ResumeSkillGroup(
                label="Skills",
                skills=[
                    "React",
                    "FastAPI",
                    "Flutter",
                    "LangGraph",
                    "RAG",
                    "PostgreSQL",
                    "Redis",
                    "Docker",
                ],
            )
        ],
        experience=[
            ResumeExperienceItem(
                title="Full-Stack AI Engineer",
                company="NovaLens AI",
                start_date="Apr 2025",
                end_date="Present",
                bullets=[
                    ResumeBulletItem(
                        text="Built source-backed AI workflows with React and FastAPI.",
                        source_evidence=[
                            "Built React and FastAPI services for AI workflows."
                        ],
                    )
                ],
            )
        ],
        projects=[
            ResumeProjectItem(
                name=project.name,
                technologies=project.tech_stack,
                bullets=[
                    ResumeBulletItem(
                        text=(
                            project.features or project.metrics or [project.description]
                        )[0],
                        source_evidence=[
                            *project.features,
                            *project.metrics,
                            project.description,
                        ],
                    )
                ],
            )
            for project in profile.projects
        ],
    )
