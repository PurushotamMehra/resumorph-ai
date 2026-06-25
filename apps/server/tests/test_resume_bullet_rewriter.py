from app.schemas.job_target import JDAnalysis, JDResumeGenerationSettings, JobTarget
from app.schemas.master_profile import MasterProfile
from app.services.jd_resume_generator import generate_jd_specific_resume
from app.services.profile_relevance import select_relevant_profile_content
from app.services.resume_bullet_rewriter import (
    BulletRewriteInput,
    build_bullet_rewrite_prompt,
    deterministic_fallback_bullet,
    is_malformed_bullet_text,
    parse_bullet_rewrite_output,
    rewrite_bullet_with_evidence,
)
from app.services.resume_evidence_cards import (
    extract_evidence_cards,
    validate_section_evidence_boundary,
)


def bullet_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "personal": {"name": "Ananya Rao"},
            "summary": "Agentic AI developer building RAG systems and tool-using workflows.",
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
                    "Vector Search",
                    "Tool Calling",
                    "Function Calling",
                    "Structured JSON Outputs",
                    "Human-in-the-loop Review",
                    "AI Guardrails",
                    "Retrieval Evaluation",
                    "Prompt Regression Testing",
                ],
                "backend": ["FastAPI", "REST APIs"],
                "databases": ["PostgreSQL", "pgvector", "Redis"],
                "devops": ["Docker", "AWS EC2", "AWS S3", "AWS RDS"],
            },
            "experience": [
                {
                    "id": "exp_ai",
                    "company": "ClearStack AI",
                    "role": "AI Application Engineer",
                    "achievements": [
                        "Improved answer grounding score by 29% by refining chunking strategy, source ranking, and metadata filtering.",
                        "Improved workflow task completion rate from 71% to 87% by adding workflow memory and tool-call validation.",
                    ],
                    "resume_bullets": [
                        "Built production-style tool-using agents with retrieval, structured outputs, and human approval checkpoints."
                    ],
                    "tools": [
                        "Python",
                        "FastAPI",
                        "LangGraph",
                        "PostgreSQL",
                        "pgvector",
                    ],
                }
            ],
            "projects": [
                {
                    "id": "opsagent",
                    "name": "OpsAgent Platform",
                    "description": "Production-style agentic workflow platform.",
                    "tech_stack": ["Python", "FastAPI", "LangGraph", "Redis", "Docker"],
                    "features": [
                        "Built tool-using workflow agents with human approval queues."
                    ],
                    "impact": [
                        "Improved workflow task completion rate from 71% to 87%."
                    ],
                },
                {
                    "id": "knowledge_rag",
                    "name": "Knowledge Agent RAG",
                    "description": "RAG project with citations and retrieval evaluation.",
                    "tech_stack": ["PostgreSQL", "pgvector", "RAG", "Embeddings"],
                    "features": [
                        "Built retrieval pipeline with chunking, embeddings, pgvector search, citations, and fallback handling."
                    ],
                    "impact": [
                        "Improved answer grounding score by 29%.",
                        "Improved retrieval precision@5 from 64% to 86%.",
                    ],
                },
            ],
        }
    )


def malformed_metadata_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "experience": [
                {
                    "id": "exp_clearstack",
                    "company": "ClearStack",
                    "role": "Tools Developer",
                    "resume_bullets": [
                        {
                            "source_label": "tools developer exp clearstack",
                            "text": "24 prompt templates for summarization, extraction, classification, and action-item generation across internal AI automation workflows.",
                        }
                    ],
                    "tools": ["LLM APIs"],
                }
            ]
        }
    )


def raw_details_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "experience": [
                {
                    "id": "exp_nexora",
                    "company": "Nexora",
                    "role": "Tools Developer",
                    "resume_bullets": [
                        "Created 24 prompt templates for summarization, extraction, classification, and action-item generation across internal AI automation workflows."
                    ],
                    "raw_details": {
                        "source_label": "tools developer exp nexora",
                        "notes": "raw_details should not become the preferred final bullet",
                    },
                    "tools": ["LLM APIs"],
                }
            ]
        }
    )


def two_experience_boundary_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "personal": {"name": "Boundary Tester"},
            "skills": {"backend": ["FastAPI"], "frontend": ["React"]},
            "experience": [
                {
                    "id": "exp_a",
                    "company": "Experience A",
                    "role": "Software Engineer",
                    "achievements": [
                        "Reduced API latency by 19% by optimizing FastAPI handlers."
                    ],
                    "tools": ["FastAPI"],
                },
                {
                    "id": "exp_b",
                    "company": "Experience B",
                    "role": "Software Engineer",
                    "achievements": [
                        "Reduced dashboard load time by 34% by memoizing React views."
                    ],
                    "tools": ["React"],
                },
            ],
        }
    )


def test_bullet_rewriter_prompt_and_parser_shape() -> None:
    cards = extract_evidence_cards(bullet_profile())[:3]
    prompt = build_bullet_rewrite_prompt(
        BulletRewriteInput(
            target_role="Agentic AI Developer",
            job_title="Agentic AI Developer",
            section_type="experience",
            source_evidence_cards=cards,
        )
    )

    assert "evidence_cards" in prompt
    assert "production-grade" in prompt
    assert "Return JSON only" in prompt

    parsed = parse_bullet_rewrite_output(
        '{"bullet_text":"Built RAG APIs.","used_source_card_ids":["evidence-1"],'
        '"used_skills":["RAG"],"used_tools":[],"used_metrics":[],'
        '"added_claims":[],"risk_flags":[]}'
    )
    assert parsed is not None
    assert parsed.bullet_text == "Built RAG APIs."
    assert parse_bullet_rewrite_output("not json") is None


def test_deterministic_fallback_uses_source_resume_bullet_and_sanitizes() -> None:
    cards = [
        card
        for card in extract_evidence_cards(bullet_profile())
        if "resume_bullets" in card.source_path
    ]
    result = deterministic_fallback_bullet(
        BulletRewriteInput(
            section_type="experience",
            source_evidence_cards=cards,
            original_bullet="Extensive experience building production-grade autonomous agents.",
        )
    )

    assert result.rewrite_status == "accepted"
    assert "production-style" in result.bullet_text
    assert "extensive experience" not in result.bullet_text.casefold()
    assert result.used_source_card_ids


def test_validation_gate_repairs_or_falls_back_from_unsafe_llm_output() -> None:
    cards = [
        card
        for card in extract_evidence_cards(bullet_profile())
        if card.source_type == "experience"
    ]
    payload = BulletRewriteInput(
        section_type="experience",
        source_evidence_cards=cards,
        original_bullet="Improved answer grounding score by 29% by refining source ranking.",
    )
    unsafe = (
        '{"bullet_text":"Pioneered production-grade Kubernetes agents that improved '
        'retrieval precision by 29%.","used_source_card_ids":["evidence-1"],'
        '"used_skills":["Kubernetes"],"used_tools":["Kubernetes"],'
        '"used_metrics":["retrieval precision 29%"],"added_claims":[],'
        '"risk_flags":[]}'
    )

    result = rewrite_bullet_with_evidence(payload, unsafe)

    assert result.rewrite_status in {"repaired", "fallback_used"}
    assert "kubernetes" not in result.bullet_text.casefold()
    assert "production-grade" not in result.bullet_text.casefold()
    assert "retrieval precision by 29%" not in result.bullet_text.casefold()


def test_section_boundary_blocks_cross_experience_metric_from_provider() -> None:
    cards = extract_evidence_cards(two_experience_boundary_profile())
    exp_a_cards = [card for card in cards if card.source_id == "exp_a"]
    exp_b_card = next(
        card for card in cards if card.source_id == "exp_b" and card.metrics
    )
    payload = BulletRewriteInput(
        section_type="experience",
        current_source_id="exp_a",
        source_evidence_cards=exp_a_cards,
        original_bullet="Reduced API latency by 19% by optimizing FastAPI handlers.",
    )
    misplaced = (
        '{"bullet_text":"Reduced dashboard load time by 34% by memoizing React views.",'
        f'"used_source_card_ids":["{exp_b_card.id}"],'
        '"used_skills":["React"],"used_tools":["React"],"used_metrics":["34%"],'
        '"added_claims":[],"risk_flags":[]}'
    )

    result = rewrite_bullet_with_evidence(payload, misplaced)

    assert result.rewrite_status == "fallback_used"
    assert "34%" not in result.bullet_text
    assert "dashboard load time" not in result.bullet_text.casefold()
    assert "19%" in result.bullet_text


def test_section_boundary_validator_rejects_cross_experience_card() -> None:
    cards = extract_evidence_cards(two_experience_boundary_profile())
    exp_b_cards = [card for card in cards if card.source_id == "exp_b"]

    report = validate_section_evidence_boundary(
        "Reduced dashboard load time by 34% by memoizing React views.",
        "experience",
        "exp_a",
        exp_b_cards,
    )

    assert report.valid is False
    assert "cross_source_evidence" in " ".join(report.issues)


def test_rewrite_accepts_fenced_provider_json_output() -> None:
    cards = [
        card
        for card in extract_evidence_cards(bullet_profile())
        if card.source_type == "experience"
    ]
    payload = BulletRewriteInput(
        section_type="experience",
        source_evidence_cards=cards,
        original_bullet="Improved answer grounding score by 29% by refining source ranking.",
    )
    fenced = """```json
{
  "bullet_text": "Improved answer grounding score by 29% by refining source ranking.",
  "used_source_card_ids": ["evidence-1"],
  "used_skills": [],
  "used_tools": [],
  "used_metrics": ["29%"],
  "added_claims": [],
  "risk_flags": []
}
```"""

    result = rewrite_bullet_with_evidence(payload, fenced)

    assert result.rewrite_status == "accepted"
    assert result.bullet_text.startswith("Improved answer grounding score")


def test_validation_gate_rejects_when_no_safe_evidence_exists() -> None:
    result = rewrite_bullet_with_evidence(
        BulletRewriteInput(section_type="project", source_evidence_cards=[]),
        '{"bullet_text":"Built Kubernetes platform.","used_source_card_ids":[],'
        '"used_skills":["Kubernetes"],"used_tools":["Kubernetes"],'
        '"used_metrics":[],"added_claims":["Kubernetes"],"risk_flags":[]}',
    )

    assert result.rewrite_status == "rejected"
    assert "insufficient_evidence" in result.risk_flags


def test_malformed_metadata_bullet_is_repaired_from_clean_fact_text() -> None:
    cards = extract_evidence_cards(malformed_metadata_profile())
    payload = BulletRewriteInput(
        section_type="experience",
        source_evidence_cards=cards,
        original_bullet=(
            "tools developer exp clearstack 24 prompt templates across "
            "summarization, document extraction, classification, and action-item "
            "generation for LLM prototypes."
        ),
    )

    result = rewrite_bullet_with_evidence(payload)

    assert is_malformed_bullet_text(payload.original_bullet or "")
    assert result.bullet_text == (
        "Created 24 prompt templates for summarization, extraction, "
        "classification, and action-item generation across internal AI automation "
        "workflows."
    )
    assert "tools developer exp" not in result.bullet_text.casefold()


def test_fallback_prefers_resume_bullets_before_raw_details() -> None:
    cards = extract_evidence_cards(raw_details_profile())
    result = deterministic_fallback_bullet(
        BulletRewriteInput(section_type="experience", source_evidence_cards=cards)
    )

    assert result.bullet_text.startswith("Created 24 prompt templates")
    assert "raw_details" not in result.bullet_text
    assert "tools developer exp" not in result.bullet_text.casefold()


def test_jd_generation_uses_evidence_cards_for_bullets_and_skills() -> None:
    profile = bullet_profile()
    analysis = JDAnalysis(
        required_skills=["Python", "FastAPI", "Docker", "AWS EC2/S3/RDS"],
        preferred_skills=["LangGraph", "RAG", "Human approval"],
        tools_platforms_frameworks=["PostgreSQL pgvector", "Tool use"],
        keywords=[
            "agentic",
            "workflow",
            "RAG",
            "citations",
            "retrieval evaluation",
        ],
        role_category="agentic_ai_engineer",
    )
    selected = select_relevant_profile_content(profile, analysis)
    target = JobTarget(
        title="Agentic AI Developer",
        company="OrbitWorks AI",
        raw_job_description=(
            "Agentic AI Developer building Python FastAPI services, LangGraph "
            "tool calling, human approval, RAG, citations, Docker, AWS EC2 S3 RDS."
        ),
    )

    version = generate_jd_specific_resume(
        profile, target, analysis, selected, JDResumeGenerationSettings()
    )
    resume = version.structured_resume
    assert resume is not None
    text = version.generated_resume_markdown
    skills = [skill for group in resume.skills for skill in group.skills]

    assert "Python" in skills
    assert skills.count("Docker") == 1
    assert "AWS EC2/S3/RDS" not in version.missing_keywords
    assert all(
        bullet.source_ids
        for item in [*resume.experience, *resume.projects]
        for bullet in item.bullets
    )
    assert "production-grade" not in text.casefold()
    assert "to make AI suggestions easier to review before use" not in text.casefold()
    assert "answer grounding score by 29%" in text.casefold()
    assert "retrieval precision by 29%" not in text.casefold()
    assert "OpsAgent Platform" in text
    assert "Knowledge Agent RAG" in text


def test_jd_generation_title_uses_role_not_random_skill() -> None:
    profile = bullet_profile()
    analysis = JDAnalysis(
        required_skills=["Python", "FastAPI"],
        keywords=["agentic", "Python"],
        role_category="agentic_ai_engineer",
    )
    selected = select_relevant_profile_content(profile, analysis)
    target = JobTarget(
        title="Python",
        company="",
        raw_job_description="Agentic AI Developer building Python FastAPI services.",
    )

    version = generate_jd_specific_resume(
        profile, target, analysis, selected, JDResumeGenerationSettings()
    )

    assert version.title == "master_profile.json optimized for Agentic AI Developer"
