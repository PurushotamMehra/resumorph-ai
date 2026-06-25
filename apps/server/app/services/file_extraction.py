import logging
from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from app.schemas.extraction import ResumeExtractionResponse

MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024
SHORT_TEXT_WARNING_THRESHOLD = 50
SHORT_TEXT_WARNING = (
    "Extracted text is very short. This may be a scanned PDF or image-based resume."
)
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
logger = logging.getLogger(__name__)


class FileExtractionError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def extract_resume_text(filename: str, content: bytes) -> ResumeExtractionResponse:
    safe_filename = Path(filename or "").name
    extension = Path(safe_filename).suffix.lower()
    logger.info(
        "file_extraction_started filename=%s extension=%s bytes=%s",
        safe_filename,
        extension,
        len(content),
    )

    if extension not in ALLOWED_EXTENSIONS:
        logger.warning(
            "file_extraction_rejected reason=extension extension=%s", extension
        )
        raise FileExtractionError("Only PDF, DOCX, and TXT resumes are supported.")
    if not content:
        logger.warning("file_extraction_rejected reason=empty_file")
        raise FileExtractionError("Uploaded resume file must not be empty.")
    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        logger.warning(
            "file_extraction_rejected reason=size bytes=%s max_bytes=%s",
            len(content),
            MAX_UPLOAD_SIZE_BYTES,
        )
        raise FileExtractionError(
            "Uploaded resume file is too large. Maximum size is 5 MB.",
            status_code=413,
        )

    text = _extract_by_extension(extension, content)
    normalized_text = _normalize_text(text)
    warnings: list[str] = []
    if len(normalized_text) < SHORT_TEXT_WARNING_THRESHOLD:
        warnings.append(SHORT_TEXT_WARNING)

    logger.info(
        "file_extraction_finished extension=%s chars=%s warnings=%s",
        extension,
        len(normalized_text),
        len(warnings),
    )
    return ResumeExtractionResponse(
        filename=safe_filename,
        file_type=extension.lstrip("."),
        text=normalized_text,
        character_count=len(normalized_text),
        warnings=warnings,
    )


def _extract_by_extension(extension: str, content: bytes) -> str:
    try:
        if extension == ".txt":
            return _extract_txt(content)
        if extension == ".pdf":
            return _extract_pdf(content)
        if extension == ".docx":
            return _extract_docx(content)
    except FileExtractionError:
        raise
    except Exception as exc:
        raise FileExtractionError(
            "Unable to extract text from uploaded resume file."
        ) from exc

    raise FileExtractionError("Only PDF, DOCX, and TXT resumes are supported.")


def _extract_txt(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1", errors="replace")


def _extract_pdf(content: bytes) -> str:
    reader = PdfReader(BytesIO(content))
    page_text = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(text for text in page_text if text.strip())


def _extract_docx(content: bytes) -> str:
    document = Document(BytesIO(content))
    blocks: list[str] = []

    blocks.extend(paragraph.text for paragraph in document.paragraphs)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    return "\n".join(blocks)


def _normalize_text(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(lines).strip()
