"""Quantitative summary evaluation metrics for prompt, temperature, and token studies."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import re
from typing import Iterable, List, Optional

from .prompts import get_prompt_template
from .tokenizer import DEFAULT_ENCODING, count_tokens

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself",
}


@dataclass
class SummaryMetrics:
    """Computed metrics for a single generated summary."""

    word_count: int
    sentence_count: int
    avg_words_per_sentence: float
    bullet_count: int
    tiktoken_tokens: int
    compression_ratio: Optional[float]
    lexical_diversity: float
    keyword_retention: float
    bigram_source_overlap: float
    format_compliant: bool
    format_note: str

    def to_dict(self) -> dict:
        return asdict(self)


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?", text.lower())


def _content_words(text: str) -> List[str]:
    return [w for w in _tokenize_words(text) if w not in STOPWORDS and len(w) > 2]


def _split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    return parts


def _count_bullets(text: str) -> int:
    return sum(
        1 for line in text.splitlines() if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+\S+", line)
    )


def check_format_compliance(summary_text: str, prompt_key: Optional[str]) -> tuple[bool, str]:
    """Check whether summary adheres to the prompt's structural constraints."""
    text = summary_text.strip()
    if not text:
        return False, "empty output"
    if not prompt_key:
        return True, "no template constraint"

    try:
        tpl = get_prompt_template(prompt_key)
    except ValueError:
        return True, "custom prompt"

    fmt = tpl.expected_format
    sentences = _split_sentences(text)
    words = _tokenize_words(text)
    bullets = _count_bullets(text)

    if fmt == "single_sentence":
        ok = len(sentences) <= 1 and len(words) <= 40
        return ok, f"{len(sentences)} sentence(s), {len(words)} words"
    if fmt == "bullets_5":
        ok = bullets == 5
        return ok, f"{bullets}/5 bullets"
    if fmt == "json":
        candidate = text
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I | re.S).strip()
        try:
            parsed = json.loads(candidate)
            required = {"topic", "summary", "key_facts", "target_audience"}
            missing = required - set(parsed.keys()) if isinstance(parsed, dict) else required
            if not missing:
                return True, "valid JSON with all required keys"
            return False, f"JSON missing keys: {sorted(missing)}"
        except Exception as exc:
            return False, f"invalid JSON ({exc})"
    if fmt == "structured_sections":
        ok = bullets >= 2 and len(sentences) >= 2
        return ok, f"{bullets} bullets, {len(sentences)} sentences"
    return True, f"{len(sentences)} sentences, {len(words)} words"


def evaluate_summary(
    summary_text: str,
    source_text: str,
    prompt_key: Optional[str] = None,
    source_token_count: Optional[int] = None,
    encoding_name: str = DEFAULT_ENCODING,
) -> SummaryMetrics:
    """Evaluate a summary against its source text and prompt constraints."""
    words = _tokenize_words(summary_text)
    sentences = _split_sentences(summary_text)
    bullets = _count_bullets(summary_text)
    tk = count_tokens(summary_text, encoding_name=encoding_name).tokens

    src_tokens = (
        source_token_count
        if source_token_count is not None
        else count_tokens(source_text, encoding_name=encoding_name).tokens
    )
    compression = round(tk / src_tokens, 4) if src_tokens > 0 else None
    ttr = round(len(set(words)) / len(words), 3) if words else 0.0

    # Top 20 source content words retention
    src_content = _content_words(source_text)
    top_keywords = [w for w, _ in Counter(src_content).most_common(20)]
    sum_word_set = set(_content_words(summary_text))
    if top_keywords:
        retention = round(sum(1 for kw in top_keywords if kw in sum_word_set) / len(top_keywords), 3)
    else:
        retention = 0.0

    # Bigram overlap (groundedness vs paraphrasing/hallucination)
    src_words = _tokenize_words(source_text)
    src_bigrams = set(zip(src_words, src_words[1:])) if len(src_words) >= 2 else set()
    sum_bigrams = list(zip(words, words[1:])) if len(words) >= 2 else []
    if sum_bigrams and src_bigrams:
        overlap = round(sum(1 for bg in sum_bigrams if bg in src_bigrams) / len(sum_bigrams), 3)
    else:
        overlap = 0.0

    compliant, note = check_format_compliance(summary_text, prompt_key)

    return SummaryMetrics(
        word_count=len(words),
        sentence_count=len(sentences),
        avg_words_per_sentence=round(len(words) / len(sentences), 1) if sentences else 0.0,
        bullet_count=bullets,
        tiktoken_tokens=tk,
        compression_ratio=compression,
        lexical_diversity=ttr,
        keyword_retention=retention,
        bigram_source_overlap=overlap,
        format_compliant=compliant,
        format_note=note,
    )


def pairwise_jaccard_similarity(texts: Iterable[str]) -> Optional[float]:
    """Compute average pairwise Jaccard word similarity across repeated runs."""
    sets = [set(_tokenize_words(t)) for t in texts if t.strip()]
    if len(sets) < 2:
        return None
    scores = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            inter = sets[i] & sets[j]
            scores.append(len(inter) / len(union) if union else 1.0)
    return round(sum(scores) / len(scores), 3) if scores else None
