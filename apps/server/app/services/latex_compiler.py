from pathlib import Path
import shutil
import subprocess
import tempfile

from pypdf import PdfReader


class LatexCompilerError(RuntimeError):
    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


def latex_tools_detected() -> dict[str, str | None]:
    return {
        "latexmk": shutil.which("latexmk"),
        "pdflatex": shutil.which("pdflatex"),
    }


def compile_latex_to_pdf(tex_source: str) -> bytes:
    tools = latex_tools_detected()
    if tools["latexmk"] is None and tools["pdflatex"] is None:
        raise LatexCompilerError(
            "LaTeX PDF export requires a local TeX installation such as TeX Live.",
            status_code=501,
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        tex_path = temp_path / "resume.tex"
        pdf_path = temp_path / "resume.pdf"
        tex_path.write_text(tex_source, encoding="utf-8")
        command = _compile_command(tools, tex_path)
        try:
            subprocess.run(
                command,
                cwd=temp_path,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )
        except subprocess.TimeoutExpired as exc:
            raise LatexCompilerError("LaTeX PDF export timed out.") from exc
        except subprocess.CalledProcessError as exc:
            output = (exc.stderr or exc.stdout or b"").decode("utf-8", errors="replace")
            raise LatexCompilerError(_clean_latex_error(output)) from exc
        if not pdf_path.exists():
            raise LatexCompilerError("LaTeX PDF export did not produce a file.")
        return pdf_path.read_bytes()


def count_pdf_pages(pdf_content: bytes) -> int:
    with tempfile.NamedTemporaryFile(suffix=".pdf") as temp_pdf:
        temp_pdf.write(pdf_content)
        temp_pdf.flush()
        reader = PdfReader(temp_pdf.name)
        return len(reader.pages)


def _compile_command(tools: dict[str, str | None], tex_path: Path) -> list[str]:
    if tools["latexmk"]:
        return [
            tools["latexmk"],
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-pdflatex=pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape %O %S",
            tex_path.name,
        ]
    return [
        tools["pdflatex"] or "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-no-shell-escape",
        tex_path.name,
    ]


def _clean_latex_error(output: str) -> str:
    if not output.strip():
        return "LaTeX PDF export failed."
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    useful = [line for line in lines if line.startswith("!") or "Error" in line]
    if useful:
        return f"LaTeX PDF export failed: {useful[0][:220]}"
    return (
        "LaTeX PDF export failed. Check generated TeX source for unsupported content."
    )
