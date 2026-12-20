"""Unit tests for fetcher, tokenizer, metrics, mock experiments, and web benchmark."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from server import WorkbenchHandler
from src.experiments import run_experiment_suite, run_single
from src.fetcher import extract_from_html
from src.metrics import check_format_compliance, evaluate_summary, pairwise_jaccard_similarity
from src.providers import MockProvider
from src.tokenizer import count_tokens, truncate_to_tokens
from src.web_benchmark import create_web_benchmark_pack, score_web_responses


SAMPLE_HTML = """
<!doctype html>
<html>
<head>
  <title>Understanding Tokenization and Temperature in LLMs</title>
  <meta name="description" content="How prompts, temperature, and tokens affect language models." />
  <style>body { color: #111; }</style>
  <script>console.log("tracking noise");</script>
</head>
<body>
  <nav><a href="/">Home</a> <a href="/about">About</a> <a href="/pricing">Pricing</a></nav>
  <main>
    <h1>Understanding Tokenization and Temperature in LLMs</h1>
    <p>Large language models process text as subword tokens rather than raw characters. Tools like tiktoken split prose into predictable token IDs so developers can budget context windows accurately.</p>
    <p>Temperature controls randomness during sampling. Near zero, outputs become deterministic and consistent across repeated runs. Higher temperatures increase lexical diversity and creative phrasing, but can reduce strict format compliance.</p>
    <p>Prompt design shapes structure and grounding. Asking for JSON or numbered bullets constrains the output shape, while input and output token limits cap how much context the model sees and how verbose its summary can be.</p>
  </main>
  <footer>Copyright 2026 Example Corp. Privacy Policy.</footer>
</body>
</html>
"""


class SummarizerTests(unittest.TestCase):
    def test_html_extraction_removes_boilerplate(self) -> None:
        page = extract_from_html(SAMPLE_HTML, source="https://example.com/llm")
        self.assertTrue(page.tiktoken_exact)
        self.assertEqual(page.title, "Understanding Tokenization and Temperature in LLMs")
        self.assertNotIn("tracking noise", page.text)
        self.assertNotIn("Privacy Policy", page.text)
        self.assertIn("subword tokens", page.text)
        self.assertGreater(page.raw_html_tokens, page.clean_tokens)
        self.assertGreater(page.noise_reduction_pct, 10.0)

    def test_tokenizer_and_truncation(self) -> None:
        text = " ".join(f"token{i}" for i in range(120))
        full = count_tokens(text)
        self.assertGreater(full.tokens, 50)
        clipped, clipped_tokens, truncated = truncate_to_tokens(text, max_tokens=25)
        self.assertTrue(truncated)
        self.assertLessEqual(clipped_tokens, 25)
        self.assertLess(len(clipped), len(text))

    def test_format_compliance_checks(self) -> None:
        ok_tldr, _ = check_format_compliance("This page explains how tokenization and temperature affect LLM summaries.", "tldr")
        self.assertTrue(ok_tldr)

        ok_bullets, _ = check_format_compliance("- A\n- B\n- C\n- D\n- E", "bullets")
        self.assertTrue(ok_bullets)

        bad_bullets, _ = check_format_compliance("- A\n- B", "bullets")
        self.assertFalse(bad_bullets)

        ok_json, _ = check_format_compliance(
            '{"topic":"LLMs","summary":"Two sentences here. Second one.","key_facts":["a","b","c"],"target_audience":"devs"}',
            "json_structured",
        )
        self.assertTrue(ok_json)

    def test_pairwise_jaccard(self) -> None:
        same = pairwise_jaccard_similarity(["hello world foo", "hello world foo"])
        diff = pairwise_jaccard_similarity(["alpha beta gamma", "delta epsilon zeta"])
        self.assertEqual(same, 1.0)
        self.assertEqual(diff, 0.0)

    def test_single_and_experiment_suite_with_mock_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html_path = Path(tmp) / "sample.html"
            html_path.write_text(SAMPLE_HTML, encoding="utf-8")

            provider = MockProvider()
            page = extract_from_html(SAMPLE_HTML, source=str(html_path))
            rec = run_single(page, provider, prompt_key="json_structured", temperature=0.2, max_output_tokens=200)
            self.assertIsNone(rec.result.error)
            self.assertTrue(rec.metrics.format_compliant)

            out_dir = Path(tmp) / "results"
            suite = run_experiment_suite(
                source=str(html_path),
                providers=[provider],
                prompt_keys=("tldr", "bullets", "json_structured"),
                temperatures=(0.0, 0.8),
                input_budgets=(40, 120),
                output_budgets=(40, 150),
                temp_repeats=2,
                output_dir=out_dir,
            )
            self.assertEqual(len(suite["records"]), 3 + 2 * 2 + 2 + 2)
            self.assertTrue(Path(suite["artifacts"]["json"]).exists())
            self.assertTrue(Path(suite["artifacts"]["csv"]).exists())
            self.assertTrue(Path(suite["artifacts"]["markdown"]).exists())

    def test_web_benchmark_pack_and_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html_path = Path(tmp) / "sample.html"
            html_path.write_text(SAMPLE_HTML, encoding="utf-8")
            pack = create_web_benchmark_pack(str(html_path), prompt_key="bullets", output_dir=tmp)
            self.assertTrue(Path(pack["prompt_pack_path"]).exists())
            self.assertTrue(Path(pack["responses_json_path"]).exists())

            payload = {
                "prompt_key": "bullets",
                "actual_input_tokens": 100,
                "source_text_for_scoring": extract_from_html(SAMPLE_HTML).text,
                "responses": [
                    {
                        "id": "chatgpt_web",
                        "name": "ChatGPT (Free Web)",
                        "response_text": "- Tokens split text via tiktoken.\n- Temperature tunes randomness.\n- Low temp is deterministic.\n- Prompts enforce structure.\n- Token budgets cap context.",
                    },
                    {
                        "id": "gemini_web",
                        "name": "Gemini (Free Web)",
                        "response_text": "",
                    },
                ],
            }
            scored = score_web_responses(payload)
            self.assertEqual(scored[0]["status"], "scored")
            self.assertTrue(scored[0]["format_compliant"])
            self.assertEqual(scored[1]["status"], "pending")

    def test_workbench_server_endpoints(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), WorkbenchHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=10) as resp:
                status_data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(status_data["tiktoken_installed"])
                self.assertEqual(len(status_data["free_web_models"]), 5)

            req_body = json.dumps(
                {
                    "raw_text": SAMPLE_HTML,
                    "prompt_key": "bullets",
                    "temperature": 0.2,
                    "max_input_tokens": 500,
                    "max_output_tokens": 150,
                    "providers": [{"provider": "mock", "model": "mock-summarizer-v1"}],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/summarize",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                sum_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(sum_data["runs"]), 1)
                self.assertIsNone(sum_data["runs"][0]["error"])
                self.assertGreater(sum_data["runs"][0]["tiktoken_output_tokens"], 0)

            bad_key_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/save-key",
                data=json.dumps({"provider": "unknown", "api_key": "abc"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_key_req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
