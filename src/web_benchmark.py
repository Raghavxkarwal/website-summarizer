"""Standardized benchmark pack and evaluator for free web chat models.

Supports comparing ChatGPT, Gemini, Claude, Meta AI, and Perplexity web outputs
against local Ollama and Cloud API runs using the exact same prompt and token budget.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .fetcher import PageContent, fetch_page
from .metrics import evaluate_summary
from .prompts import build_prompt
from .tokenizer import DEFAULT_ENCODING

FREE_WEB_MODELS = [
    {"id": "chatgpt_web", "name": "ChatGPT (Free Web)", "url": "https://chatgpt.com"},
    {"id": "gemini_web", "name": "Gemini (Free Web)", "url": "https://gemini.google.com"},
    {"id": "claude_web", "name": "Claude (Free Web)", "url": "https://claude.ai"},
    {"id": "meta_ai_web", "name": "Meta AI (Free Web)", "url": "https://www.meta.ai"},
    {"id": "perplexity_web", "name": "Perplexity (Free Web)", "url": "https://www.perplexity.ai"},
]


def create_web_benchmark_pack(
    source: str,
    prompt_key: str = "bullets",
    max_input_tokens: Optional[int] = 2000,
    output_dir: str | Path = "results",
    encoding_name: str = DEFAULT_ENCODING,
) -> dict:
    """Create a copy-paste prompt pack and JSON template for the 5 free web UIs."""
    page = fetch_page(source, encoding_name=encoding_name)
    clipped_text, actual_in_tokens, was_truncated = page.slice_for_budget(
        max_input_tokens, encoding_name=encoding_name
    )
    sys_prompt, usr_prompt = build_prompt(
        prompt_key, title=page.title, url=page.source, content=clipped_text
    )
    combined_prompt = f"{sys_prompt}\n\n{usr_prompt}"

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompt_md_path = out / "web_models_prompt_pack.md"
    eval_json_path = out / "web_models_responses.json"

    md_lines = [
        "# Free Web Models Comparison Pack",
        "",
        "Paste the **exact prompt block** below into each of the 5 free web interfaces so all models receive identical input text and token length:",
        "",
        "- ChatGPT Free: https://chatgpt.com",
        "- Gemini Free: https://gemini.google.com",
        "- Claude Free: https://claude.ai",
        "- Meta AI Free: https://www.meta.ai",
        "- Perplexity Free: https://www.perplexity.ai",
        "",
        f"**Source**: {page.source}",
        f"**Title**: {page.title}",
        f"**Prompt Template**: `{prompt_key}`",
        f"**Input Content Tokens (`tiktoken` {page.encoding})**: {actual_in_tokens} (truncated={was_truncated})",
        "",
        "---",
        "",
        "## Copy-Paste Prompt",
        "",
        "```text",
        combined_prompt,
        "```",
        "",
        "---",
        "",
        f"After collecting responses, paste them into `{eval_json_path}` (or use the Web UI tab) and run `python cli.py web-score {eval_json_path}`.",
    ]
    prompt_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    template_payload = {
        "source": page.source,
        "title": page.title,
        "prompt_key": prompt_key,
        "max_input_tokens": max_input_tokens,
        "actual_input_tokens": actual_in_tokens,
        "source_text_for_scoring": clipped_text,
        "responses": [
            {
                "id": m["id"],
                "name": m["name"],
                "url": m["url"],
                "notes": "",
                "response_text": "",
            }
            for m in FREE_WEB_MODELS
        ],
    }
    eval_json_path.write_text(json.dumps(template_payload, indent=2), encoding="utf-8")

    return {
        "prompt_pack_path": str(prompt_md_path),
        "responses_json_path": str(eval_json_path),
        "actual_input_tokens": actual_in_tokens,
        "combined_prompt": combined_prompt,
    }


def score_web_responses(
    responses_payload: dict,
    encoding_name: str = DEFAULT_ENCODING,
) -> List[dict]:
    """Evaluate collected responses from ChatGPT, Gemini, Claude, Meta AI, and Perplexity."""
    source_text = responses_payload.get("source_text_for_scoring", "")
    prompt_key = responses_payload.get("prompt_key", "bullets")
    source_tokens = responses_payload.get("actual_input_tokens")

    scored = []
    for item in responses_payload.get("responses") or []:
        text = (item.get("response_text") or "").strip()
        if not text:
            scored.append(
                {
                    "id": item.get("id"),
                    "name": item.get("name"),
                    "status": "pending",
                    "notes": item.get("notes", ""),
                }
            )
            continue
        metrics = evaluate_summary(
            summary_text=text,
            source_text=source_text,
            prompt_key=prompt_key,
            source_token_count=source_tokens,
            encoding_name=encoding_name,
        )
        entry = {
            "id": item.get("id"),
            "name": item.get("name"),
            "status": "scored",
            "notes": item.get("notes", ""),
            "response_text": text,
        }
        entry.update(metrics.to_dict())
        scored.append(entry)
    return scored
