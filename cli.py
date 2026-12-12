"""CLI for the Website Summarizer & Cloud/Local LLM Experiment Workbench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from src.experiments import run_experiment_suite, run_single
from src.fetcher import fetch_page
from src.prompts import PROMPT_TEMPLATES
from src.providers import build_provider, detect_environment
from src.tokenizer import DEFAULT_ENCODING, HAS_TIKTOKEN
from src.web_benchmark import create_web_benchmark_pack, score_web_responses


def _parse_csv_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def cmd_check(_args: argparse.Namespace) -> int:
    env = detect_environment()
    print("=== Environment Status ===")
    print(f"tiktoken installed : {HAS_TIKTOKEN} (default encoding: {DEFAULT_ENCODING})")
    print(f"Gemini API key set : {env['gemini_configured']} (default model: {env['gemini_model']})")
    print(f"Groq API key set   : {env['groq_configured']} (default model: {env['groq_model']})")
    ol = env["ollama"]
    print(f"Ollama reachable   : {ol['reachable']} ({ol['base_url']})")
    if ol["reachable"]:
        print(f"Ollama models      : {', '.join(ol['models']) or '(none pulled yet — run: ollama pull llama3.2:3b)'}")
    else:
        print(f"Ollama note        : {ol['error']}")
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    page = fetch_page(args.source, encoding_name=args.encoding)
    print(
        f"Fetched: {page.title}\n"
        f"Tokens ({page.encoding}, exact={page.tiktoken_exact}): "
        f"raw HTML={page.raw_html_tokens} -> clean={page.clean_tokens} "
        f"({page.noise_reduction_pct}% boilerplate removed)\n"
    )

    provider_specs = _parse_csv_list(args.providers)
    for spec in provider_specs:
        if ":" in spec:
            pname, model = spec.split(":", 1)
        else:
            pname, model = spec, None
        api_key = args.gemini_key if pname == "gemini" else (args.groq_key if pname == "groq" else None)
        prov = build_provider(pname, model=model, api_key=api_key, encoding_name=args.encoding)
        rec = run_single(
            page=page,
            provider=prov,
            prompt_key=args.prompt,
            temperature=args.temperature,
            max_input_tokens=args.max_input_tokens,
            max_output_tokens=args.max_output_tokens,
            encoding_name=args.encoding,
        )
        print(f"--- [{rec.provider}:{rec.model}] ({rec.kind}) ---")
        if rec.result.error:
            print(f"ERROR: {rec.result.error}\n")
            continue
        m = rec.metrics
        print(
            f"Latency: {rec.result.latency_sec}s | TPS: {rec.result.tokens_per_sec} | "
            f"In tokens: {rec.actual_input_tokens} | Out tokens (tiktoken): {m.tiktoken_tokens} | "
            f"Words: {m.word_count} | TTR: {m.lexical_diversity} | "
            f"Retention: {m.keyword_retention} | Compliant: {m.format_compliant} ({m.format_note})"
        )
        print(rec.result.text)
        print()
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    providers = []
    for spec in _parse_csv_list(args.providers):
        if ":" in spec:
            pname, model = spec.split(":", 1)
        else:
            pname, model = spec, None
        api_key = args.gemini_key if pname == "gemini" else (args.groq_key if pname == "groq" else None)
        providers.append(build_provider(pname, model=model, api_key=api_key, encoding_name=args.encoding))

    prompts = _parse_csv_list(args.prompts)
    temps = [float(x) for x in _parse_csv_list(args.temperatures)]
    in_caps = [None if x.lower() == "full" else int(x) for x in _parse_csv_list(args.input_budgets)]
    out_caps = [int(x) for x in _parse_csv_list(args.output_budgets)]

    print(f"Running experiment suite on {args.source} across {len(providers)} provider(s)...")
    result = run_experiment_suite(
        source=args.source,
        providers=providers,
        prompt_keys=prompts,
        temperatures=temps,
        input_budgets=in_caps,
        output_budgets=out_caps,
        temp_repeats=args.repeats,
        output_dir=args.output_dir,
        encoding_name=args.encoding,
    )
    print("Experiment complete. Saved artifacts:")
    for kind, path in result["artifacts"].items():
        print(f"  {kind}: {path}")
    return 0


def cmd_web_pack(args: argparse.Namespace) -> int:
    pack = create_web_benchmark_pack(
        source=args.source,
        prompt_key=args.prompt,
        max_input_tokens=args.max_input_tokens,
        output_dir=args.output_dir,
        encoding_name=args.encoding,
    )
    print(f"Created prompt pack: {pack['prompt_pack_path']}")
    print(f"Created response template: {pack['responses_json_path']}")
    print(f"Exact input content tokens (tiktoken): {pack['actual_input_tokens']}")
    return 0


def cmd_web_score(args: argparse.Namespace) -> int:
    path = Path(args.json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    scored = score_web_responses(payload, encoding_name=args.encoding)
    out_path = path.with_name(path.stem + "_scored.json")
    out_path.write_text(json.dumps({"source": payload.get("source"), "results": scored}, indent=2), encoding="utf-8")

    print(f"Scored {len(scored)} web models -> {out_path}\n")
    for row in scored:
        if row["status"] != "scored":
            print(f"- {row['name']}: PENDING (no response_text filled in)")
            continue
        print(
            f"- {row['name']}: tokens={row['tiktoken_tokens']} | words={row['word_count']} | "
            f"TTR={row['lexical_diversity']} | retention={row['keyword_retention']} | "
            f"bigram_overlap={row['bigram_source_overlap']} | compliant={row['format_compliant']} ({row['format_note']})"
        )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from server import run_server

    run_server(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Website Summarizer & Cloud/Local LLM Experiment Workbench"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Check tiktoken, Ollama, Gemini, and Groq readiness")
    p_check.set_defaults(func=cmd_check)

    p_sum = sub.add_parser("summarize", help="Summarize a URL or local file on one or more providers")
    p_sum.add_argument("source", help="URL (https://...) or local HTML/txt path")
    p_sum.add_argument("--providers", default="ollama,gemini", help="Comma-separated provider[:model] list")
    p_sum.add_argument("--prompt", default="bullets", choices=list(PROMPT_TEMPLATES.keys()))
    p_sum.add_argument("--temperature", type=float, default=0.3)
    p_sum.add_argument("--max-input-tokens", type=int, default=2000)
    p_sum.add_argument("--max-output-tokens", type=int, default=300)
    p_sum.add_argument("--encoding", default=DEFAULT_ENCODING)
    p_sum.add_argument("--gemini-key", default=None)
    p_sum.add_argument("--groq-key", default=None)
    p_sum.set_defaults(func=cmd_summarize)

    p_exp = sub.add_parser("experiment", help="Run prompt, temperature, and token sweeps")
    p_exp.add_argument("source", help="URL or local HTML/txt path")
    p_exp.add_argument("--providers", default="ollama,gemini", help="Comma-separated provider[:model] list")
    p_exp.add_argument("--prompts", default="tldr,bullets,executive,eli5,json_structured,strict_grounded")
    p_exp.add_argument("--temperatures", default="0.0,0.3,0.7,1.2")
    p_exp.add_argument("--input-budgets", default="400,1200,3000")
    p_exp.add_argument("--output-budgets", default="80,200,450")
    p_exp.add_argument("--repeats", type=int, default=2, help="Repeats per temperature for variance check")
    p_exp.add_argument("--output-dir", default="results")
    p_exp.add_argument("--encoding", default=DEFAULT_ENCODING)
    p_exp.add_argument("--gemini-key", default=None)
    p_exp.add_argument("--groq-key", default=None)
    p_exp.set_defaults(func=cmd_experiment)

    p_wp = sub.add_parser("web-pack", help="Generate copy-paste prompt pack for ChatGPT/Gemini/Claude/Meta AI/Perplexity")
    p_wp.add_argument("source", help="URL or local HTML/txt path")
    p_wp.add_argument("--prompt", default="bullets", choices=list(PROMPT_TEMPLATES.keys()))
    p_wp.add_argument("--max-input-tokens", type=int, default=2000)
    p_wp.add_argument("--output-dir", default="results")
    p_wp.add_argument("--encoding", default=DEFAULT_ENCODING)
    p_wp.set_defaults(func=cmd_web_pack)

    p_ws = sub.add_parser("web-score", help="Score filled-in web_models_responses.json")
    p_ws.add_argument("json_path", help="Path to web_models_responses.json")
    p_ws.add_argument("--encoding", default=DEFAULT_ENCODING)
    p_ws.set_defaults(func=cmd_web_score)

    p_srv = sub.add_parser("serve", help="Launch the interactive local Web Workbench")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
