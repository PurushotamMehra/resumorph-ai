from app.schemas.master_profile import MasterProfile
from app.services.resume_evidence_cards import (
    extract_evidence_cards,
    extract_metrics_from_text,
    validate_metric_usage,
)
from app.services.resume_source_normalization import (
    expand_supported_terms,
    is_supported_term,
    normalize_terms,
    unsupported_term_components,
)
from app.services.resume_text_validator import validate_resume_text
from app.services.resume_writing_policy import (
    cleanup_repeated_outcome_phrase,
    cleanup_repeated_outcome_phrases,
    sanitize_resume_style,
)


def phase1_profile() -> MasterProfile:
    return MasterProfile.model_validate(
        {
            "summary": "AI developer building RAG systems and backend APIs.",
            "skills": {
                "ai": [
                    "LLM APIs",
                    "OpenAI API",
                    "Gemini API",
                    "Claude API",
                    "Tool Calling",
                    "Human-in-the-loop Review",
                ],
                "backend": ["REST APIs", "Microservice Basics"],
                "databases": ["PostgreSQL", "pgvector"],
            },
            "experience": [
                {
                    "id": "exp_ai",
                    "company": "ClearStack AI",
                    "role": "AI Application Engineer",
                    "responsibilities": [
                        "Built production-style agentic workflows with retrieval, tool calling, and human approval checkpoints."
                    ],
                    "achievements": [
                        "Improved workflow task completion rate from 71% to 87% by adding workflow memory.",
                        "Improved answer grounding score by 29% by refining source ranking.",
                    ],
                    "resume_bullets": [
                        "Reduced average AI answer latency by 26% through prompt and retrieval optimization."
                    ],
                    "tools": ["OpenAI API", "FastAPI", "PostgreSQL", "pgvector"],
                }
            ],
            "projects": [
                {
                    "id": "rag_eval",
                    "name": "Knowledge Agent RAG",
                    "description": "RAG project with source-grounded responses.",
                    "tech_stack": ["PostgreSQL", "pgvector", "RAG"],
                    "features": [
                        "Built citation generation and fallback handling for answers."
                    ],
                    "impact": [
                        "Improved retrieval precision@5 from 64% to 86%.",
                        "Improved structured output validity from 76% to 93%.",
                    ],
                }
            ],
            "education": [{"institution": "State University", "degree": "BS"}],
            "certifications": [{"name": "AI Engineering", "issuer": "Example Academy"}],
            "achievements": ["Reduced manual document review effort by 42%."],
            "extra_notes": ["Prefers approval-gated AI workflows."],
            "career_notes": ["Targets Agentic AI and AI Engineer roles."],
            "resume_targets": ["Agentic AI Developer"],
        }
    )


def test_evidence_cards_extract_profile_sections_and_source_paths() -> None:
    cards = extract_evidence_cards(phase1_profile())
    paths = {card.source_path for card in cards}
    facts = "\n".join(card.fact_text for card in cards)

    assert "experience[0].resume_bullets[0]" in paths
    assert "projects[0].impact[0]" in paths
    assert "skills.ai[0]" in paths
    assert "Improved retrieval precision@5 from 64% to 86%." in facts
    assert any(card.metrics for card in cards)
    assert any(
        "answer grounding" in label for card in cards for label in card.metric_labels
    )


def test_metric_extraction_preserves_labels_and_ranges() -> None:
    examples = [
        (
            "Improved workflow task completion rate from 71% to 87%",
            "71% to 87%",
            "workflow task completion rate",
            "improved",
            "71%",
            "87%",
        ),
        (
            "Improved answer grounding score by 29%",
            "29%",
            "answer grounding",
            "improved",
            None,
            None,
        ),
        (
            "Improved retrieval precision@5 from 64% to 86%",
            "64% to 86%",
            "retrieval precision@5",
            "improved",
            "64%",
            "86%",
        ),
        (
            "Reduced average AI answer latency by 26%",
            "26%",
            "average ai answer latency",
            "reduced",
            None,
            None,
        ),
        (
            "Improved structured output validity from 76% to 93%",
            "76% to 93%",
            "structured output validity",
            "improved",
            "76%",
            "93%",
        ),
    ]

    for text, number, label, direction, before, after in examples:
        metric = extract_metrics_from_text(text)[0]
        assert metric.number_text == number
        assert metric.metric_label == label
        assert metric.direction == direction
        assert metric.before_value == before
        assert metric.after_value == after


def test_metric_validation_detects_label_drift_and_source_phrase_drift() -> None:
    cards = extract_evidence_cards(phase1_profile())
    report = validate_metric_usage(
        "Improved retrieval precision by 29% in production-grade workflows.",
        cards,
    )

    assert report.metric_label_drifts
    assert any("answer grounding" in item for item in report.metric_label_drifts)
    assert any("production-style" in item for item in report.metric_label_drifts)


def test_source_normalization_supported_equivalents() -> None:
    supported = expand_supported_terms(
        [
            "OpenAI API",
            "Gemini API",
            "Claude API",
            "LLM APIs",
            "AWS EC2/S3/RDS",
            "Microservice Basics",
            "REST APIs",
            "PostgreSQL",
            "pgvector",
            "Tool Calling",
            "Human-in-the-loop Review",
            "AI Guardrails",
            "RAG",
            "Embeddings",
            "Vector Search",
            "Source Citations",
            "DeepSeek API",
            "AWS Lambda",
        ]
    )

    assert is_supported_term("OpenAI", supported)
    assert is_supported_term("Gemini", supported)
    assert is_supported_term("Claude", supported)
    assert is_supported_term("LLM APIs (OpenAI, Gemini, Claude)", supported)
    assert {"aws ec2", "aws s3", "aws rds"} <= normalize_terms("AWS (EC2, S3, RDS)")
    assert is_supported_term("Microservices", supported)
    assert is_supported_term("REST", supported)
    assert is_supported_term("Postgres", supported)
    assert is_supported_term("PostgreSQL pgvector", supported)
    assert is_supported_term("tool use", supported)
    assert is_supported_term("human approval", supported)
    assert is_supported_term("Citation generation", supported)
    assert is_supported_term("LLM APIs (OpenAI, Gemini, Claude, DeepSeek)", supported)
    assert is_supported_term("AWS (EC2, S3, RDS, Lambda)", supported)
    partial = expand_supported_terms(["AWS EC2", "AWS S3", "AWS RDS"])
    assert unsupported_term_components("AWS (EC2, S3, RDS, Lambda)", partial) == [
        "aws lambda"
    ]


def test_style_sanitizer_softens_risky_phrases_and_fixes_grammar() -> None:
    result = sanitize_resume_style(
        "Summary sentence. proven track record of improving AI systems."
    )
    assert result.text == "Summary sentence. Focused on improving AI systems."

    assert (
        "hands-on experience"
        in sanitize_resume_style("Extensive experience with RAG.").text
    )
    assert "experience" in sanitize_resume_style("Proven track record.").text
    assert "production-style" in sanitize_resume_style("Production-grade agents.").text
    assert "reduced" in sanitize_resume_style("Slashed latency by 26%.").text


def test_repeated_phrase_cleanup_removes_duplicate_and_generic_suffixes() -> None:
    phrase = "to make AI suggestions easier to review before use"
    first, second = cleanup_repeated_outcome_phrases(
        [
            f"Built validation queues {phrase}.",
            f"Added reviewer approval queues {phrase}.",
        ]
    )
    assert phrase not in first.text
    assert phrase not in second.text
    assert first.repeated_phrases_removed

    generic = cleanup_repeated_outcome_phrase(
        "Built RAG APIs with source citations to improve user experience."
    )
    assert "to improve user experience" not in generic.text

    specific = cleanup_repeated_outcome_phrase(
        "Improved answer grounding score by 29% by refining chunking strategy."
    )
    assert specific.text.endswith("chunking strategy.")


def test_validator_report_shape_and_neutral_issue_language() -> None:
    cards = extract_evidence_cards(phase1_profile())
    report = validate_resume_text(
        "Built production-grade systems. Improved retrieval precision by 29%.",
        cards,
    )

    assert isinstance(report.final_resume_issues, list)
    assert isinstance(report.resolved_generation_issues, list)
    assert isinstance(report.source_review_notes, list)
    assert report.metric_label_drifts
    assert report.style_rewrites
    assert all("fake" not in item.casefold() for item in report.final_resume_issues)
