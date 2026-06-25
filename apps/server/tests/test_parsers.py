import pytest

from app.parsers.docx_parser import DOCXParser
from app.parsers.pdf_parser import PDFParser


@pytest.mark.parametrize(
    ("parser", "payload", "expected_error"),
    [
        (PDFParser(), b"", ValueError),
        (DOCXParser(), b"", ValueError),
        (PDFParser(), None, TypeError),
        (DOCXParser(), None, TypeError),
    ],
)
def test_parsers_fail_safely_on_invalid_input(parser, payload, expected_error) -> None:
    with pytest.raises(expected_error):
        parser.parse(payload)  # type: ignore[arg-type]


def test_pdf_parser_keeps_current_stub_behavior_for_non_empty_bytes() -> None:
    assert PDFParser().parse(b"%PDF-1.7 fake") == "PDF parsing is not implemented yet."


def test_docx_parser_keeps_current_stub_behavior_for_non_empty_bytes() -> None:
    assert (
        DOCXParser().parse(b"PK\x03\x04fake") == "DOCX parsing is not implemented yet."
    )
