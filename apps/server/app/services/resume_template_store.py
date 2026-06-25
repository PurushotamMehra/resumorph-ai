import json
from io import BytesIO
from pathlib import Path

from docx import Document

from app.core.config import get_settings
from app.schemas.generated_resume import (
    DocxTemplateStyleProfile,
    ResumeTemplateMetadata,
)

MAX_TEMPLATE_SIZE_BYTES = 2 * 1024 * 1024


class ResumeTemplateError(ValueError):
    pass


class ResumeTemplateStore:
    def __init__(self, storage_dir: Path | None = None) -> None:
        settings = get_settings()
        self.storage_dir = storage_dir or settings.resume_templates_dir

    def save_template(self, filename: str, content: bytes) -> ResumeTemplateMetadata:
        safe_filename = Path(filename or "").name
        if Path(safe_filename).suffix.lower() != ".docx":
            raise ResumeTemplateError("Only DOCX resume templates are supported.")
        if not content:
            raise ResumeTemplateError("Template file must not be empty.")
        if len(content) > MAX_TEMPLATE_SIZE_BYTES:
            raise ResumeTemplateError(
                "Template file is too large. Maximum size is 2 MB."
            )

        profile = extract_docx_style_profile(content)
        metadata = ResumeTemplateMetadata(
            template_name=safe_filename,
            extracted_style_profile=profile,
        )
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._path_for(metadata.template_id).write_text(
            metadata.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return metadata

    def get_template(self, template_id: str) -> ResumeTemplateMetadata:
        path = self._path_for(template_id)
        if not path.exists():
            raise FileNotFoundError("Resume template was not found.")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return ResumeTemplateMetadata.model_validate(payload)

    def _path_for(self, template_id: str) -> Path:
        safe_id = "".join(char for char in template_id if char.isalnum() or char == "-")
        if not safe_id:
            raise FileNotFoundError("Resume template was not found.")
        return self.storage_dir / f"{safe_id}.json"


def extract_docx_style_profile(content: bytes) -> DocxTemplateStyleProfile:
    try:
        document = Document(BytesIO(content))
    except Exception as exc:
        raise ResumeTemplateError("Unable to read DOCX template.") from exc

    section = document.sections[0]
    profile = DocxTemplateStyleProfile(
        page_margins_inches={
            "top": _emu_to_inches(section.top_margin),
            "bottom": _emu_to_inches(section.bottom_margin),
            "left": _emu_to_inches(section.left_margin),
            "right": _emu_to_inches(section.right_margin),
        },
        section_heading_examples=_section_heading_examples(document),
        uses_bullets=_uses_bullets(document),
    )

    normal = document.styles["Normal"].font
    profile.default_font_name = normal.name
    profile.default_font_size_pt = _font_size_pt(normal.size)

    for style_name in ("Heading 1", "Heading 2", "Heading 3"):
        style = document.styles[style_name]
        profile.heading_styles[style_name] = {
            "font_name": style.font.name,
            "font_size_pt": _font_size_pt(style.font.size),
            "bold": "true" if style.font.bold else None,
        }

    if not profile.default_font_name:
        profile.warnings.append("Default font was not explicit in the template.")
    if not profile.section_heading_examples:
        profile.warnings.append("No section heading examples were detected.")
    profile.warnings.append(
        "Template style extraction is partial; ATS-safe layout rules are preserved."
    )
    return profile


def _emu_to_inches(value) -> float | None:
    if value is None:
        return None
    return round(value.inches, 2)


def _font_size_pt(value) -> float | None:
    if value is None:
        return None
    return round(value.pt, 1)


def _section_heading_examples(document: Document) -> list[str]:
    examples: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        style_name = paragraph.style.name if paragraph.style else ""
        if text and style_name.startswith("Heading"):
            examples.append(text)
        if len(examples) >= 6:
            break
    return examples


def _uses_bullets(document: Document) -> bool:
    for paragraph in document.paragraphs:
        style_name = paragraph.style.name if paragraph.style else ""
        if "Bullet" in style_name:
            return True
    return False
