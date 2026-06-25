from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.services.file_extraction import FileExtractionError, extract_resume_text


def test_txt_extraction_works() -> None:
    result = extract_resume_text(
        filename="resume.txt",
        content=b"Backend Engineer\nBuilt Python APIs and improved reliability.",
    )

    assert result.filename == "resume.txt"
    assert result.file_type == "txt"
    assert "Backend Engineer" in result.text
    assert result.character_count == len(result.text)


def test_unsupported_file_rejected() -> None:
    with pytest.raises(FileExtractionError, match="Only PDF, DOCX, and TXT"):
        extract_resume_text(filename="resume.exe", content=b"not a resume")


def test_empty_file_rejected() -> None:
    with pytest.raises(FileExtractionError, match="must not be empty"):
        extract_resume_text(filename="resume.txt", content=b"")


def test_extract_resume_endpoint_works_with_small_txt_file() -> None:
    client = TestClient(app)

    response = client.post(
        "/api/extract-resume",
        files={
            "file": (
                "resume.txt",
                b"Python backend engineer with FastAPI experience.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "resume.txt"
    assert body["file_type"] == "txt"
    assert "FastAPI" in body["text"]
    assert body["character_count"] == len(body["text"])


def test_extract_resume_endpoint_rejects_unsupported_file() -> None:
    client = TestClient(app)

    response = client.post(
        "/api/extract-resume",
        files={"file": ("resume.exe", b"not a resume", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF, DOCX, and TXT resumes are supported."
