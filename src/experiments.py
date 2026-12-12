"""Controlled experiment runner for prompts, temperature, and token budgets."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .fetcher import PageContent, fetch_page
from .metrics import SummaryMetrics, evaluate_summary, pairwise_jaccard_similarity
from .prompts import PROMPT_TEMPLATES, build_prompt
from .providers import BaseProvider, GenerationResult
from .tokenizer import DEFAULT_ENCODING


@dataclass
class ExperimentRecord:
    """Single run row combining experiment parameters, provider result, and metrics."""

    experiment_type: str  # "prompt_sweep", "temperature_sweep", "token_sweep", "model_compare"
    run_index: int
    provider: str
    model: str
    kind: str
    prompt_key: str
    temperature: float
    max_input_tokens: Optional[int]
    actual_input_tokens: int
    input_truncated: bool
    max_output_tokens: int
    result: GenerationResult
    metrics: SummaryMetrics

    def flat_dict(self) -> dict:
        row = {
            "experiment_type": self.experiment_type,
            "run_index": self.run_index,
            "provider": self.provider,
            "model": self.model,
            "kind": self.kind,
            "prompt_key": self.prompt_key,
            "temperature": self.temperature,
            "max_input_tokens": self.max_input_tokens or "full",
            "actual_input_tokens": self.actual_input_tokens,
            "input_truncated": self.input_truncated,
            "max_output_tokens": self.max_output_tokens,
            "latency_sec": self.result.latency_sec,
            "tokens_per_sec": self.result.tokens_per_sec,
            "tiktoken_prompt_tokens": self.result.tiktoken_prompt_tokens,
            "tiktoken_output_tokens": self.result.tiktoken_output_tokens,
            "provider_prompt_tokens": self.result.provider_prompt_tokens,
            "provider_output_tokens": self.result.provider_output_tokens,
            "error": self.result.error,
        }
        row.update(asdict(self.metrics))
        row["output_text"] = self.result.text
        return row


def run_single(
    page: PageContent,
    provider: BaseProvider,
    prompt_key: str = "bullets",
    temperature: float = 0.3,
    max_input_tokens: Optional[int] = 2500,
    max_output_tokens: int = 300,
    experiment_type: str = "single",
    run_index: int = 1,
    encoding_name: str = DEFAULT_ENCODING,
) -> ExperimentRecord:
    """Execute one summarization call and evaluate it."""
    clipped_text, actual_in_tokens, was_truncated = page.slice_for_budget(
        max_input_tokens, encoding_name=encoding_name
    )
    sys_prompt, usr_prompt = build_prompt(
        prompt_key, title=page.title, url=page.source, content=clipped_text
    )
    gen = provider.generate(
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    metrics = evaluate_summary(
        summary_text=gen.text,
        source_text=clipped_text,
        prompt_key=prompt_key,
        source_token_count=actual_in_tokens,
        encoding_name=encoding_name,
    )
    return ExperimentRecord(
        experiment_type=experiment_type,
        run_index=run_index,
        provider=gen.provider,
        model=gen.model,
        kind=gen.kind,
        prompt_key=prompt_key,
        temperature=temperature,
        max_input_tokens=max_input_tokens,
        actual_input_tokens=actual_in_tokens,
        input_truncated=was_truncated,
        max_output_tokens=max_output_tokens,
        result=gen,
        metrics=metrics,
    )


def run_experiment_suite(
    source: str,
    providers: Sequence[BaseProvider],
    prompt_keys: Sequence[str] = ("tldr", "bullets", "executive", "eli5", "json_structured", "strict_grounded"),
    temperatures: Sequence[float] = (0.0, 0.3, 0.7, 1.2),
    input_budgets: Sequence[Optional[int]] = (400, 1200, 3000),
    output_budgets: Sequence[int] = (80, 200, 450),
    temp_repeats: int = 2,
    base_prompt: str = "bullets",
    base_temperature: float = 0.3,
    base_input_tokens: Optional[int] = 2000,
    base_output_tokens: int = 300,
    output_dir: str | Path = "results",
    encoding_name: str = DEFAULT_ENCODING,
) -> dict:
    """Run controlled sweeps across prompts, temperature, and token budgets."""
    page = fetch_page(source, encoding_name=encoding_name)
    records: List[ExperimentRecord] = []

    for prov in providers:
        # 1. Prompt sweep (fixed temperature and token budget)
        for pkey in prompt_keys:
            records.append(
                run_single(
                    page=page,
                    provider=prov,
                    prompt_key=pkey,
                    temperature=base_temperature,
                    max_input_tokens=base_input_tokens,
                    max_output_tokens=base_output_tokens,
                    experiment_type="prompt_sweep",
                    run_index=1,
                    encoding_name=encoding_name,
                )
            )

        # 2. Temperature sweep (fixed prompt and token budget, with repeats for consistency)
        for temp in temperatures:
            for r in range(1, max(1, temp_repeats) + 1):
                records.append(
                    run_single(
                        page=page,
                        provider=prov,
                        prompt_key=base_prompt,
                        temperature=temp,
                        max_input_tokens=base_input_tokens,
                        max_output_tokens=base_output_tokens,
                        experiment_type="temperature_sweep",
                        run_index=r,
                        encoding_name=encoding_name,
                    )
                )

        # 3. Token sweep: input truncation budgets & output max_tokens budgets
        for in_cap in input_budgets:
            records.append(
                run_single(
                    page=page,
                    provider=prov,
                    prompt_key=base_prompt,
                    temperature=base_temperature,
                    max_input_tokens=in_cap,
                    max_output_tokens=base_output_tokens,
                    experiment_type="token_input_sweep",
                    run_index=1,
                    encoding_name=encoding_name,
                )
            )

        for out_cap in output_budgets:
            records.append(
                run_single(
                    page=page,
                    provider=prov,
                    prompt_key=base_prompt,
                    temperature=base_temperature,
                    max_input_tokens=base_input_tokens,
                    max_output_tokens=out_cap,
                    experiment_type="token_output_sweep",
                    run_index=1,
                    encoding_name=encoding_name,
                )
            )

    summary_report = build_experiment_summary(page, records)
    saved_paths = save_experiment_artifacts(page, records, summary_report, output_dir=output_dir)
    return {
        "page": page.to_dict(),
        "records": [r.flat_dict() for r in records],
        "summary": summary_report,
        "artifacts": saved_paths,
    }


def build_experiment_summary(page: PageContent, records: Sequence[ExperimentRecord]) -> dict:
    """Aggregate insights across prompt, temperature, and token sweeps."""
    # Temperature repeatability per (provider, model, temperature)
    temp_groups: Dict[tuple, List[str]] = {}
    for rec in records:
        if rec.experiment_type == "temperature_sweep" and not rec.result.error:
            key = (rec.provider, rec.model, rec.temperature)
            temp_groups.setdefault(key, []).append(rec.result.text)

    repeatability = []
    for (prov, model, temp), texts in sorted(temp_groups.items()):
        sim = pairwise_jaccard_similarity(texts)
        repeatability.append(
            {
                "provider": prov,
                "model": model,
                "temperature": temp,
                "runs": len(texts),
                "pairwise_jaccard_similarity": sim,
            }
        )

    # Provider averages
    by_provider: Dict[str, List[ExperimentRecord]] = {}
    for rec in records:
        by_provider.setdefault(f"{rec.provider}:{rec.model}", []).append(rec)

    provider_stats = []
    for label, group in by_provider.items():
        ok = [g for g in group if not g.result.error]
        provider_stats.append(
            {
                "model_id": label,
                "total_runs": len(group),
                "successful_runs": len(ok),
                "avg_latency_sec": round(sum(g.result.latency_sec for g in ok) / len(ok), 3) if ok else None,
                "avg_tokens_per_sec": round(
                    sum(g.result.tokens_per_sec or 0 for g in ok) / len(ok), 2
                )
                if ok
                else None,
                "avg_output_tokens": round(
                    sum(g.metrics.tiktoken_tokens for g in ok) / len(ok), 1
                )
                if ok
                else None,
                "format_compliance_rate": round(
                    sum(1 for g in ok if g.metrics.format_compliant) / len(ok), 3
                )
                if ok
                else None,
                "avg_keyword_retention": round(
                    sum(g.metrics.keyword_retention for g in ok) / len(ok), 3
                )
                if ok
                else None,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": page.source,
        "title": page.title,
        "raw_html_tokens": page.raw_html_tokens,
        "clean_text_tokens": page.clean_tokens,
        "noise_reduction_pct": page.noise_reduction_pct,
        "provider_stats": provider_stats,
        "temperature_repeatability": repeatability,
    }


def save_experiment_artifacts(
    page: PageContent,
    records: Sequence[ExperimentRecord],
    summary_report: dict,
    output_dir: str | Path = "results",
) -> dict:
    """Write JSON, CSV, and Markdown report to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = out / f"experiment_{stamp}.json"
    csv_path = out / f"experiment_{stamp}.csv"
    md_path = out / f"report_{stamp}.md"

    flat_rows = [r.flat_dict() for r in records]
    payload = {"page": page.to_dict(), "summary": summary_report, "records": flat_rows}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if flat_rows:
        fieldnames = list(flat_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)

    md_path.write_text(render_markdown_report(page, records, summary_report), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}


def render_markdown_report(
    page: PageContent,
    records: Sequence[ExperimentRecord],
    summary_report: dict,
) -> str:
    """Create a human-readable Markdown analysis report."""
    lines = [
        f"# Website Summarizer Experiment Report",
        "",
        f"- **Source**: {page.source}",
        f"- **Title**: {page.title}",
        f"- **HTML -> Clean Text Token Reduction (`tiktoken` {page.encoding})**: "
        f"{page.raw_html_tokens} -> {page.clean_tokens} tokens ({page.noise_reduction_pct}% boilerplate removed)",
        "",
        "## 1. Cloud vs Local Model Overview",
        "",
        "| Provider / Model | Runs (OK/Total) | Avg Latency (s) | Avg Tokens/s | Avg Out Tokens | Format Compliance | Keyword Retention |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for st in summary_report["provider_stats"]:
        lines.append(
            f"| {st['model_id']} | {st['successful_runs']}/{st['total_runs']} | "
            f"{st['avg_latency_sec']} | {st['avg_tokens_per_sec']} | "
            f"{st['avg_output_tokens']} | {st['format_compliance_rate']} | {st['avg_keyword_retention']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Temperature Repeatability (Pairwise Jaccard Similarity)",
            "",
            "| Provider | Model | Temperature | Runs | Jaccard Similarity (1.0 = identical) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for item in summary_report["temperature_repeatability"]:
        lines.append(
            f"| {item['provider']} | {item['model']} | {item['temperature']} | "
            f"{item['runs']} | {item['pairwise_jaccard_similarity']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Detailed Experiment Runs",
            "",
            "| Sweep | Provider | Model | Prompt | Temp | In Tokens | Max Out | Out Tokens | Words | TTR | Retention | Bigram Overlap | Compliant |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for rec in records:
        m = rec.metrics
        status = "ERR" if rec.result.error else ("YES" if m.format_compliant else f"NO ({m.format_note})")
        lines.append(
            f"| {rec.experiment_type} | {rec.provider} | {rec.model} | {rec.prompt_key} | "
            f"{rec.temperature} | {rec.actual_input_tokens} | {rec.max_output_tokens} | "
            f"{m.tiktoken_tokens} | {m.word_count} | {m.lexical_diversity} | "
            f"{m.keyword_retention} | {m.bigram_source_overlap} | {status} |"
        )

    lines.extend(["", "## 4. Sample Outputs", ""])
    for rec in records:
        lines.append(
            f"### [{rec.experiment_type}] {rec.provider}:{rec.model} | prompt=`{rec.prompt_key}` | "
            f"temp={rec.temperature} | in={rec.actual_input_tokens} | max_out={rec.max_output_tokens}"
        )
        if rec.result.error:
            lines.append(f"> **Error**: {rec.result.error}")
        else:
            lines.append("")
            lines.append(rec.result.text)
        lines.append("")

    return "\n".join(lines)
