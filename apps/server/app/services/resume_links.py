from __future__ import annotations

from urllib.parse import urlparse

from app.schemas.generated_resume import ResumeLink


def normalized_link_texts(
    links: list[ResumeLink], *, markdown: bool = False
) -> list[str]:
    used_labels: set[str] = set()
    used_urls: set[str] = set()
    rendered: list[str] = []
    for link in links:
        url = (link.url or "").strip()
        if url and url in used_urls:
            continue
        label = _unique_label(_infer_label(link.label, url), url, used_labels)
        if label in used_labels and not url:
            continue
        used_labels.add(label)
        if url:
            used_urls.add(url)
        rendered.append(f"[{label}]({url})" if markdown and url else label)
    return rendered


def _infer_label(label: str, url: str) -> str:
    raw = f"{label} {url}".lower()
    if "github.com" in raw:
        return "GitHub"
    if "linkedin.com" in raw:
        return "LinkedIn"
    if "portfolio" in raw:
        return "Portfolio"
    if url:
        domain = urlparse(_url_with_scheme(url)).netloc.lower()
        if domain:
            return "Website"
    return label.strip() or "Website"


def _unique_label(label: str, url: str, used_labels: set[str]) -> str:
    if label not in used_labels:
        return label
    if label == "Portfolio" and url and "Website" not in used_labels:
        return "Website"
    if label == "Website" and url and "Portfolio" not in used_labels:
        return "Portfolio"
    return label


def _url_with_scheme(url: str) -> str:
    if "://" in url:
        return url
    return f"https://{url}"
