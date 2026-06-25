from pathlib import Path

from fastapi.testclient import TestClient

from app.api.endpoints.master_profile import get_master_profile_store
from app.main import app
from app.services.master_profile_store import (
    MasterProfileStore,
    master_profile_to_source_text,
)


def test_master_profile_store_creates_default_profile(tmp_path: Path) -> None:
    store = MasterProfileStore(tmp_path / "master_profile")

    profile = store.load_profile()

    assert profile.personal.name == ""
    assert profile.skills["languages"] == []
    assert store.profile_path.exists()


def test_master_profile_store_saves_and_reloads_profile(tmp_path: Path) -> None:
    store = MasterProfileStore(tmp_path / "master_profile")

    saved = store.save_profile(
        {
            "personal": {"name": "Jane Candidate", "email": "jane@example.com"},
            "summary": "Backend and AI engineer.",
            "skills": {"languages": ["Python"], "ai": ["RAG"]},
            "experience": [
                {
                    "company": "Acme",
                    "role": "Backend Engineer",
                    "achievements": ["Reduced API latency by 38%."],
                }
            ],
            "projects": [
                {
                    "name": "Second Brain AI",
                    "description": "AI notes assistant.",
                    "tech_stack": ["Python", "RAG"],
                    "role": "Full-stack developer",
                    "features": ["Built retrieval-grounded note chat."],
                    "impact": ["Supported semantic search over saved notes."],
                    "github_url": None,
                    "live_url": None,
                    "demo_url": None,
                    "notes": "Private project.",
                }
            ],
            "certifications": [
                {
                    "name": "RAG Foundations",
                    "issuer": "Example Learning",
                    "issue_date": "2025",
                    "expiry_date": "",
                    "credential_url": None,
                    "skills": ["RAG", "Embeddings"],
                    "notes": "No credential URL yet.",
                }
            ],
            "target_roles": ["AI Engineer"],
        }
    )
    reloaded = store.load_profile()

    assert saved.personal.name == "Jane Candidate"
    assert reloaded.skills["ai"] == ["RAG"]
    source_text = master_profile_to_source_text(reloaded)
    assert "[experience.0.achievements.0] Reduced API latency by 38%." in source_text
    assert "[projects.0.description] AI notes assistant." in source_text
    assert "[projects.0.tech_stack.0] Python" in source_text
    assert "[projects.0.features.0] Built retrieval-grounded note chat." in source_text
    assert (
        "[projects.0.impact.0] Supported semantic search over saved notes."
        in source_text
    )
    assert "[certifications.0] RAG Foundations | Example Learning | 2025" in source_text
    assert "[certifications.0.skills] RAG, Embeddings" in source_text


def test_get_master_profile_api_creates_default_profile(tmp_path: Path) -> None:
    store = MasterProfileStore(tmp_path / "master_profile")
    app.dependency_overrides[get_master_profile_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.get("/api/master-profile")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["profile"]["personal"]["name"] == ""
    assert body["profile"]["skills"]["languages"] == []
    assert body["path"].endswith("master_profile.json")
    assert store.profile_path.exists()


def test_put_master_profile_api_saves_profile(tmp_path: Path) -> None:
    store = MasterProfileStore(tmp_path / "master_profile")
    app.dependency_overrides[get_master_profile_store] = lambda: store
    client = TestClient(app)
    payload = {
        "personal": {"name": "Jane Candidate"},
        "skills": {"languages": ["Python"], "backend": ["FastAPI"]},
        "experience": [{"company": "Acme", "role": "Backend Engineer"}],
        "projects": [
            {
                "name": "API Toolkit",
                "description": "Internal API utilities.",
                "tech_stack": ["FastAPI"],
                "role": "Backend developer",
                "features": ["Built reusable API helpers."],
                "impact": [],
                "github_url": None,
                "live_url": None,
                "demo_url": None,
                "notes": "",
            }
        ],
        "education": [],
        "certifications": [
            {
                "name": "Backend APIs",
                "issuer": "",
                "issue_date": "",
                "expiry_date": "",
                "credential_url": None,
                "skills": ["FastAPI"],
                "notes": "",
            }
        ],
        "achievements": [],
        "extra_notes": ["Open to AI Engineer roles."],
        "target_roles": ["AI Engineer"],
    }

    try:
        response = client.put("/api/master-profile", json=payload)
        get_response = client.get("/api/master-profile")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["profile"]["personal"]["name"] == "Jane Candidate"
    assert get_response.json()["profile"]["skills"]["backend"] == ["FastAPI"]
    assert get_response.json()["profile"]["projects"][0]["github_url"] is None
    assert get_response.json()["profile"]["certifications"][0]["credential_url"] is None


def test_put_master_profile_api_accepts_rich_generated_profile_shape(
    tmp_path: Path,
) -> None:
    store = MasterProfileStore(tmp_path / "master_profile")
    app.dependency_overrides[get_master_profile_store] = lambda: store
    client = TestClient(app)
    payload = {
        "personal": {
            "name": "Purushotam Mehra",
            "email": "purushotam@example.com",
            "links": [
                "linkedin.com/in/purushotam-mehra",
                "github.com/PurushotamMehra",
            ],
        },
        "summary": "Software Engineer with BFSI and AI workflow experience.",
        "skills": {
            "languages": ["Java", "Python", "Dart"],
            "ai": ["RAG", "Embeddings", "Vector Search"],
        },
        "experience": [
            {
                "id": "exp_invest_bank_temenos_2025_present",
                "role": "Software Engineer",
                "company": "LTM Limited, formerly LTIMindtree",
                "technologies": ["Temenos Transact", "T24", "APIs"],
                "raw_details": ["Delivered 5 Temenos-based banking deliverables."],
                "resume_bullets": ["Delivered 5 Temenos-based banking deliverables."],
            }
        ],
        "projects": [
            {
                "id": "project_second_brain_ai",
                "name": "Second Brain AI",
                "description": "AI notes assistant.",
                "tech_stack": ["Flutter", "FastAPI", "RAG"],
                "role": "Full-stack developer",
                "features": ["Built retrieval-grounded note chat."],
                "impact": ["Supported chat over personal notes."],
                "github_url": "",
                "live_url": None,
                "demo_url": None,
                "notes": "Private project.",
            }
        ],
        "education": [
            {
                "institution": "Ramrao Adik Institute of Technology",
                "degree": "Bachelor of Technology - BTech",
                "field": "Computer Engineering",
                "raw_details": ["Profile PDF lists BTech Computer Engineering."],
            }
        ],
        "certifications": [
            {
                "id": "cert_ai",
                "name": "AI Foundations",
                "issuer": "Example Learning",
                "issue_date": "2025",
                "expiry_date": "",
                "credential_url": None,
                "skills": ["RAG"],
                "notes": "Credential URL not available.",
            }
        ],
        "achievements": [
            {
                "id": "achievement_temenos_5_deliverables",
                "title": "Delivered 5 Temenos banking deliverables",
                "metrics": ["5 deliverables"],
            }
        ],
        "extra_notes": [
            {
                "id": "note_education_confirmation_needed",
                "type": "data_quality",
                "text": "Confirm final education wording.",
            }
        ],
        "career_notes": [
            {
                "id": "career_positioning_ai_mobile_backend",
                "text": "Best positioning: AI-focused Software Engineer.",
            }
        ],
        "target_roles": ["Agentic AI Engineer", "Software Engineer"],
        "resume_targets": [
            {
                "id": "target_agentic_ai_engineer",
                "name": "Agentic AI Engineer Resume",
                "priority_sections": ["summary", "skills.ai"],
            }
        ],
    }

    try:
        response = client.put("/api/master-profile", json=payload)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()["profile"]
    assert body["personal"]["links"][0] == "linkedin.com/in/purushotam-mehra"
    assert body["projects"][0]["tech_stack"] == ["Flutter", "FastAPI", "RAG"]
    assert body["projects"][0]["github_url"] == ""
    assert body["certifications"][0]["name"] == "AI Foundations"
    assert body["certifications"][0]["credential_url"] is None
    assert body["extra_notes"][0]["type"] == "data_quality"
    assert body["career_notes"][0]["id"] == "career_positioning_ai_mobile_backend"


def test_put_master_profile_api_rejects_invalid_structure(tmp_path: Path) -> None:
    store = MasterProfileStore(tmp_path / "master_profile")
    app.dependency_overrides[get_master_profile_store] = lambda: store
    client = TestClient(app)

    try:
        response = client.put(
            "/api/master-profile",
            json={"skills": {"languages": "Python"}},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
