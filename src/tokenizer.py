"""Token counting and token-budget truncation utilities backed by tiktoken."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
from typing import Optional

os.environ.setdefault(
    "TIKTOKEN_CACHE_DIR",
    str(Path(__file__).resolve().parent.parent / ".tiktoken_cache"),
)

try:
    import tiktoken  # type: ignore

    HAS_TIKTOKEN = True
except ImportError:  # pragma: no cover - fallback only if tiktoken is absent
    tiktoken = None
    HAS_TIKTOKEN = False


DEFAULT_ENCODING = "cl100k_base"


@dataclass(frozen=True)
class TokenCountResult:
    """Detailed token breakdown for a piece of text."""

    tokens: int
    characters: int
    words: int
    encoding: str
    is_exact: bool

    @property
    def chars_per_token(self) -> float:
        return round(self.characters / self.tokens, 2) if self.tokens else 0.0


@lru_cache(maxsize=8)
def _get_encoding(encoding_name: str):
    if not HAS_TIKTOKEN:
        return None
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        if encoding_name != DEFAULT_ENCODING:
            try:
                return tiktoken.get_encoding(DEFAULT_ENCODING)
            except Exception:
                return None
        return None


def count_tokens(text: str, encoding_name: str = DEFAULT_ENCODING) -> TokenCountResult:
    """Count tokens using tiktoken (or a deterministic fallback if unavailable)."""
    if not text:
        return TokenCountResult(
            tokens=0,
            characters=0,
            words=0,
            encoding=encoding_name if HAS_TIKTOKEN else "approx-whitespace",
            is_exact=HAS_TIKTOKEN,
        )

    words = len(text.split())
    enc = _get_encoding(encoding_name)
    if enc is not None:
        token_ids = enc.encode(text, disallowed_special=())
        return TokenCountResult(
            tokens=len(token_ids),
            characters=len(text),
            words=words,
            encoding=enc.name,
            is_exact=True,
        )

    # Approximate fallback: ~1.33 tokens per word
    approx_tokens = max(1, int(round(len(re.findall(r"\S+", text)) * 1.33)))
    return TokenCountResult(
        tokens=approx_tokens,
        characters=len(text),
        words=words,
        encoding="approx-whitespace",
        is_exact=False,
    )


def truncate_to_tokens(
    text: str,
    max_tokens: Optional[int],
    encoding_name: str = DEFAULT_ENCODING,
) -> tuple[str, int, bool]:
    """Truncate text cleanly at an exact token boundary.

    Returns (truncated_text, token_count, was_truncated).
    """
    if max_tokens is None or max_tokens <= 0 or not text:
        res = count_tokens(text, encoding_name)
        return text, res.tokens, False

    enc = _get_encoding(encoding_name)
    if enc is not None:
        token_ids = enc.encode(text, disallowed_special=())
        if len(token_ids) <= max_tokens:
            return text, len(token_ids), False
        clipped = enc.decode(token_ids[:max_tokens])
        return clipped, max_tokens, True

    words = text.split()
    approx_word_limit = max(1, int(max_tokens / 1.33))
    if len(words) <= approx_word_limit:
        res = count_tokens(text, encoding_name)
        return text, res.tokens, False
    clipped = " ".join(words[:approx_word_limit])
    res = count_tokens(clipped, encoding_name)
    return clipped, res.tokens, True
