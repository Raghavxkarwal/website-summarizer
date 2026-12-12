"""Webpage fetching, HTML boilerplate removal, and token profiling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup
import requests

from .tokenizer import DEFAULT_ENCODING, count_tokens, truncate_to_tokens

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
STRIP_TAGS = ("script", "style", "noscript", "svg", "iframe", "canvas", "form")
BOILERPLATE_TAGS = ("nav", "footer", "header", "aside")


@dataclass
class PageContent:
    """Extracted webpage content with raw vs cleaned token statistics."""

    source: str
    title: str
    description: str
    text: str
    raw_html_chars: int
    raw_html_tokens: int
    clean_chars: int
    clean_tokens: int
    clean_words: int
    encoding: str
    tiktoken_exact: bool

    @property
    def noise_reduction_pct(self) -> float:
        if self.raw_html_tokens <= 0:
            return 0.0
        reduced = (self.raw_html_tokens - self.clean_tokens) / self.raw_html_tokens * 100
        return round(max(0.0, reduced), 1)

    def slice_for_budget(
        self, max_input_tokens: Optional[int], encoding_name: str = DEFAULT_ENCODING
    ) -> tuple[str, int, bool]:
        """Return cleaned text clipped to max_input_tokens."""
        return truncate_to_tokens(self.text, max_input_tokens, encoding_name=encoding_name)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["noise_reduction_pct"] = self.noise_reduction_pct
        return data


def _clean_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def extract_from_html(
    html: str,
    source: str = "inline-html",
    encoding_name: str = DEFAULT_ENCODING,
) -> PageContent:
    """Extract clean article text and token stats from raw HTML."""
    raw_stats = count_tokens(html, encoding_name=encoding_name)
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    description = ""
    meta_desc = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if not meta_desc:
        meta_desc = soup.find("meta", attrs={"property": "og:description"})
    if meta_desc and meta_desc.get("content"):
        description = str(meta_desc["content"]).strip()

    for tag in soup.find_all(STRIP_TAGS):
        tag.decompose()

    # Prefer <main> or <article> when substantial, otherwise strip boilerplate from <body>
    main_container = soup.find("main") or soup.find("article")
    if main_container and len(main_container.get_text(strip=True)) >= 200:
        target = main_container
        for tag in target.find_all(BOILERPLATE_TAGS):
            tag.decompose()
    else:
        target = soup.body or soup
        for tag in target.find_all(BOILERPLATE_TAGS):
            tag.decompose()

    raw_text = target.get_text(separator="\n")
    cleaned_text = _clean_whitespace(raw_text)

    if not title:
        first_h1 = soup.find("h1")
        if first_h1:
            title = first_h1.get_text(strip=True)

    clean_stats = count_tokens(cleaned_text, encoding_name=encoding_name)

    return PageContent(
        source=source,
        title=title or "(Untitled page)",
        description=description,
        text=cleaned_text,
        raw_html_chars=len(html),
        raw_html_tokens=raw_stats.tokens,
        clean_chars=clean_stats.characters,
        clean_tokens=clean_stats.tokens,
        clean_words=clean_stats.words,
        encoding=clean_stats.encoding,
        tiktoken_exact=clean_stats.is_exact,
    )


def fetch_page(
    source: str,
    timeout: int = 20,
    encoding_name: str = DEFAULT_ENCODING,
) -> PageContent:
    """Fetch a webpage by URL or load a local HTML/text file."""
    parsed = urlparse(source)
    if parsed.scheme in ("http", "https"):
        resp = requests.get(
            source,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
            timeout=timeout,
        )
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "html" in content_type or "<html" in resp.text[:500].lower():
            return extract_from_html(resp.text, source=source, encoding_name=encoding_name)
        cleaned = _clean_whitespace(resp.text)
        stats = count_tokens(cleaned, encoding_name=encoding_name)
        return PageContent(
            source=source,
            title=source,
            description="",
            text=cleaned,
            raw_html_chars=len(resp.text),
            raw_html_tokens=stats.tokens,
            clean_chars=stats.characters,
            clean_tokens=stats.tokens,
            clean_words=stats.words,
            encoding=stats.encoding,
            tiktoken_exact=stats.is_exact,
        )

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Source not found as URL or local file: {source}")
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".html", ".htm"):
        return extract_from_html(raw, source=str(path), encoding_name=encoding_name)
    cleaned = _clean_whitespace(raw)
    stats = count_tokens(cleaned, encoding_name=encoding_name)
    return PageContent(
        source=str(path),
        title=path.stem,
        description="",
        text=cleaned,
        raw_html_chars=len(raw),
        raw_html_tokens=stats.tokens,
        clean_chars=stats.characters,
        clean_tokens=stats.tokens,
        clean_words=stats.words,
        encoding=stats.encoding,
        tiktoken_exact=stats.is_exact,
    )
