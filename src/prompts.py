"""Prompt templates designed to test how instructions change summary outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class PromptTemplate:
    """A structured prompt strategy for controlled experiments."""

    key: str
    label: str
    system_instruction: str
    user_instruction: str
    expected_format: str


PROMPT_TEMPLATES: Dict[str, PromptTemplate] = {
    "tldr": PromptTemplate(
        key="tldr",
        label="One-Sentence TL;DR",
        system_instruction=(
            "You are a concise web summarizer. Rely strictly on the provided webpage text."
        ),
        user_instruction=(
            "Summarize the webpage below in exactly ONE clear sentence (maximum 35 words). "
            "Do not include bullet points, headings, or preamble."
        ),
        expected_format="single_sentence",
    ),
    "bullets": PromptTemplate(
        key="bullets",
        label="5 Key Bullet Points",
        system_instruction=(
            "You are an analytical summarizer. Only state facts present in the source text."
        ),
        user_instruction=(
            "Summarize the webpage below as exactly 5 concise bullet points starting with '- '. "
            "Each bullet must capture one distinct fact or takeaway."
        ),
        expected_format="bullets_5",
    ),
    "executive": PromptTemplate(
        key="executive",
        label="Executive Brief",
        system_instruction=(
            "You write crisp executive briefings for busy decision-makers."
        ),
        user_instruction=(
            "Produce a structured summary of the webpage with three short sections:\n"
            "1. Core Thesis (2 sentences)\n"
            "2. Supporting Points (3 bullets starting with '- ')\n"
            "3. Who Should Care & Why (1 sentence)"
        ),
        expected_format="structured_sections",
    ),
    "eli5": PromptTemplate(
        key="eli5",
        label="Plain-Language (ELI5)",
        system_instruction=(
            "You explain complex technical or news pages in simple, everyday language."
        ),
        user_instruction=(
            "Explain what this webpage is about in 3-4 short, simple sentences that a "
            "high-school student can immediately understand. Avoid jargon."
        ),
        expected_format="plain_paragraph",
    ),
    "json_structured": PromptTemplate(
        key="json_structured",
        label="Strict JSON Schema",
        system_instruction=(
            "You are a data extraction engine. Output valid JSON only, with no markdown fences."
        ),
        user_instruction=(
            "Extract a summary of the webpage as valid JSON with keys: "
            '"topic" (string), "summary" (2-sentence string), "key_facts" (array of 3 strings), '
            '"target_audience" (string).'
        ),
        expected_format="json",
    ),
    "strict_grounded": PromptTemplate(
        key="strict_grounded",
        label="Strict Fact-Grounded",
        system_instruction=(
            "You are a strict fact-checker and summarizer. Never extrapolate beyond the text. "
            "If numbers, names, or dates appear, preserve them accurately."
        ),
        user_instruction=(
            "Write a 100-word factual summary using ONLY information explicitly stated in the "
            "webpage below. Include specific entities, numbers, or claims if present."
        ),
        expected_format="grounded_prose",
    ),
}


def get_prompt_template(key: str) -> PromptTemplate:
    if key not in PROMPT_TEMPLATES:
        valid = ", ".join(PROMPT_TEMPLATES.keys())
        raise ValueError(f"Unknown prompt template '{key}'. Choose from: {valid}")
    return PROMPT_TEMPLATES[key]


def build_prompt(template_key: str, title: str, url: str, content: str) -> tuple[str, str]:
    """Return (system_instruction, full_user_prompt) for a webpage."""
    tpl = get_prompt_template(template_key)
    user_prompt = (
        f"{tpl.user_instruction}\n\n"
        f"--- WEBPAGE METADATA ---\n"
        f"Title: {title}\n"
        f"Source: {url}\n\n"
        f"--- WEBPAGE CONTENT ---\n"
        f"{content}"
    )
    return tpl.system_instruction, user_prompt
