"""Local HTTP server powering the interactive Website Summarizer Workbench."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False

from src.experiments import run_experiment_suite, run_single
from src.fetcher import extract_from_html, fetch_page
from src.metrics import evaluate_summary
from src.prompts import PROMPT_TEMPLATES, build_prompt
from src.providers import build_provider, detect_environment
from src.tokenizer import DEFAULT_ENCODING, HAS_TIKTOKEN, count_tokens
from src.web_benchmark import FREE_WEB_MODELS, score_web_responses

STATIC_DIR = Path(__file__).parent / "static"


def _resolve_page(body: dict):
    source = (body.get("source") or "").strip()
    raw_text = (body.get("raw_text") or "").strip()
    encoding = body.get("encoding") or DEFAULT_ENCODING
    if source:
        return fetch_page(source, encoding_name=encoding)
    if raw_text:
        if "<html" in raw_text[:400].lower() or "<body" in raw_text[:400].lower():
            return extract_from_html(raw_text, source="pasted-html", encoding_name=encoding)
        stats = count_tokens(raw_text, encoding_name=encoding)
        from src.fetcher import PageContent

        return PageContent(
            source="pasted-text",
            title="Pasted Content",
            description="",
            text=raw_text,
            raw_html_chars=len(raw_text),
            raw_html_tokens=stats.tokens,
            clean_chars=stats.characters,
            clean_tokens=stats.tokens,
            clean_words=stats.words,
            encoding=stats.encoding,
            tiktoken_exact=stats.is_exact,
        )
    raise ValueError("Provide either a webpage URL/path ('source') or 'raw_text'.")


def _build_providers_from_payload(body: dict, encoding: str):
    load_dotenv(override=True)
    providers = []
    specs = body.get("providers") or []
    gemini_key = (body.get("gemini_key") or "").strip() or None
    groq_key = (body.get("groq_key") or "").strip() or None
    ollama_url = (body.get("ollama_url") or "").strip() or None

    for item in specs:
        pname = (item.get("provider") or "").strip().lower()
        model = (item.get("model") or "").strip() or None
        if not pname:
            continue
        api_key = gemini_key if pname == "gemini" else (groq_key if pname == "groq" else None)
        providers.append(
            build_provider(
                pname,
                model=model,
                api_key=api_key,
                base_url=ollama_url,
                encoding_name=encoding,
            )
        )
    if not providers:
        raise ValueError("Select at least one provider (e.g. Ollama, Gemini, Groq, or Mock).")
    return providers


class WorkbenchHandler(BaseHTTPRequestHandler):
    """REST + static handler for the Website Summarizer Workbench."""

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
        return

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        data = self.rfile.read(length)
        return json.loads(data.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            index_file = STATIC_DIR / "index.html"
            content = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if parsed.path == "/api/status":
            load_dotenv(override=True)
            env = detect_environment()
            env["tiktoken_installed"] = HAS_TIKTOKEN
            env["default_encoding"] = DEFAULT_ENCODING
            env["prompts"] = [
                {"key": p.key, "label": p.label, "description": p.user_instruction}
                for p in PROMPT_TEMPLATES.values()
            ]
            env["free_web_models"] = FREE_WEB_MODELS
            self._send_json(env)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            body = self._read_json()
            encoding = body.get("encoding") or DEFAULT_ENCODING

            if parsed.path == "/api/summarize":
                page = _resolve_page(body)
                providers = _build_providers_from_payload(body, encoding)
                prompt_key = body.get("prompt_key") or "bullets"
                temperature = float(body.get("temperature", 0.3))
                max_in = body.get("max_input_tokens")
                max_in = int(max_in) if max_in not in (None, "", 0, "0") else None
                max_out = int(body.get("max_output_tokens", 300))

                runs = []
                for prov in providers:
                    rec = run_single(
                        page=page,
                        provider=prov,
                        prompt_key=prompt_key,
                        temperature=temperature,
                        max_input_tokens=max_in,
                        max_output_tokens=max_out,
                        encoding_name=encoding,
                    )
                    runs.append(rec.flat_dict())
                self._send_json({"page": page.to_dict(), "runs": runs})
                return

            if parsed.path == "/api/experiment":
                page = _resolve_page(body)
                providers = _build_providers_from_payload(body, encoding)
                prompts = body.get("prompts") or ["tldr", "bullets", "executive", "eli5", "json_structured", "strict_grounded"]
                temps = [float(t) for t in (body.get("temperatures") or [0.0, 0.3, 0.7, 1.2])]
                in_caps = [None if x in (None, "full") else int(x) for x in (body.get("input_budgets") or [400, 1200, 2500])]
                out_caps = [int(x) for x in (body.get("output_budgets") or [80, 200, 400])]
                repeats = int(body.get("repeats", 2))

                # If source was raw pasted text, write a temp file or pass via helper
                if body.get("source"):
                    res = run_experiment_suite(
                        source=body["source"].strip(),
                        providers=providers,
                        prompt_keys=prompts,
                        temperatures=temps,
                        input_budgets=in_caps,
                        output_budgets=out_caps,
                        temp_repeats=repeats,
                        output_dir="results",
                        encoding_name=encoding,
                    )
                else:
                    temp_file = Path("results") / "_pasted_source.txt"
                    temp_file.parent.mkdir(parents=True, exist_ok=True)
                    temp_file.write_text(page.text, encoding="utf-8")
                    res = run_experiment_suite(
                        source=str(temp_file),
                        providers=providers,
                        prompt_keys=prompts,
                        temperatures=temps,
                        input_budgets=in_caps,
                        output_budgets=out_caps,
                        temp_repeats=repeats,
                        output_dir="results",
                        encoding_name=encoding,
                    )
                self._send_json(res)
                return

            if parsed.path == "/api/web-pack":
                page = _resolve_page(body)
                prompt_key = body.get("prompt_key") or "bullets"
                max_in = body.get("max_input_tokens")
                max_in = int(max_in) if max_in not in (None, "", 0, "0") else 2000
                clipped, actual_in, truncated = page.slice_for_budget(max_in, encoding_name=encoding)
                sys_p, usr_p = build_prompt(prompt_key, page.title, page.source, clipped)
                self._send_json(
                    {
                        "page": page.to_dict(),
                        "prompt_key": prompt_key,
                        "actual_input_tokens": actual_in,
                        "truncated": truncated,
                        "source_text_for_scoring": clipped,
                        "combined_prompt": f"{sys_p}\n\n{usr_p}",
                    }
                )
                return

            if parsed.path == "/api/web-score":
                scored = score_web_responses(body, encoding_name=encoding)
                self._send_json({"results": scored})
                return

            if parsed.path == "/api/tokenize":
                text = body.get("text") or ""
                res = count_tokens(text, encoding_name=encoding)
                self._send_json(
                    {
                        "tokens": res.tokens,
                        "words": res.words,
                        "characters": res.characters,
                        "chars_per_token": res.chars_per_token,
                        "encoding": res.encoding,
                        "is_exact": res.is_exact,
                    }
                )
                return

            if parsed.path == "/api/save-key":
                provider = (body.get("provider") or "").strip().lower()
                api_key = (body.get("api_key") or "").strip()
                if provider not in ("gemini", "groq"):
                    raise ValueError("Provider must be 'gemini' or 'groq'.")
                if not api_key or "\n" in api_key or "\r" in api_key:
                    raise ValueError("Enter a valid single-line API key.")
                env_var = "GEMINI_API_KEY" if provider == "gemini" else "GROQ_API_KEY"
                env_path = Path(__file__).parent / ".env"
                if env_path.exists():
                    lines = env_path.read_text(encoding="utf-8").splitlines()
                else:
                    example = Path(__file__).parent / ".env.example"
                    lines = example.read_text(encoding="utf-8").splitlines() if example.exists() else []
                pattern = re.compile(rf"^\s*{env_var}\s*=")
                updated = False
                new_lines = []
                for line in lines:
                    if pattern.match(line):
                        new_lines.append(f"{env_var}={api_key}")
                        updated = True
                    else:
                        new_lines.append(line)
                if not updated:
                    new_lines.append(f"{env_var}={api_key}")
                env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                os.environ[env_var] = api_key
                self._send_json({"saved": True, "provider": provider, "env_var": env_var})
                return

            self._send_json({"error": "Unknown API endpoint"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), WorkbenchHandler)
    print(f"Website Summarizer Workbench running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
        server.server_close()


if __name__ == "__main__":
    run_server()
