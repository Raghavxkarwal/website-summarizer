"""Model provider abstractions for local (Ollama) and cloud (Gemini, Groq) LLMs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import time
from typing import Optional

import requests

from .tokenizer import DEFAULT_ENCODING, count_tokens


@dataclass
class GenerationResult:
    """Unified output and telemetry from any local or cloud model call."""

    provider: str
    model: str
    kind: str  # "local", "cloud", or "mock"
    text: str
    temperature: float
    max_output_tokens: int
    latency_sec: float
    tiktoken_prompt_tokens: int
    tiktoken_output_tokens: int
    provider_prompt_tokens: Optional[int] = None
    provider_output_tokens: Optional[int] = None
    tokens_per_sec: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class BaseProvider:
    name: str = "base"
    kind: str = "base"

    def __init__(self, model: str, encoding_name: str = DEFAULT_ENCODING):
        self.model = model
        self.encoding_name = encoding_name

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_output_tokens: int = 300,
    ) -> GenerationResult:
        raise NotImplementedError

    def _tiktoken_counts(self, system_prompt: str, user_prompt: str, output_text: str) -> tuple[int, int]:
        full_in = f"{system_prompt}\n{user_prompt}".strip()
        in_count = count_tokens(full_in, self.encoding_name).tokens
        out_count = count_tokens(output_text, self.encoding_name).tokens
        return in_count, out_count


class OllamaProvider(BaseProvider):
    """Local LLM runner via Ollama REST API."""

    name = "ollama"
    kind = "local"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 180,
        encoding_name: str = DEFAULT_ENCODING,
    ):
        super().__init__(
            model=model or os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            encoding_name=encoding_name,
        )
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_output_tokens: int = 300,
    ) -> GenerationResult:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_output_tokens),
            },
        }
        start = time.perf_counter()
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            text = (data.get("message") or {}).get("content", "").strip()
            latency = round(time.perf_counter() - start, 3)

            p_prompt = data.get("prompt_eval_count")
            p_out = data.get("eval_count")
            eval_ns = data.get("eval_duration")
            tps = None
            if p_out and eval_ns and eval_ns > 0:
                tps = round(p_out / (eval_ns / 1e9), 2)
            elif latency > 0 and text:
                _, tk_out_tmp = self._tiktoken_counts(system_prompt, user_prompt, text)
                tps = round(tk_out_tmp / latency, 2)

            tk_in, tk_out = self._tiktoken_counts(system_prompt, user_prompt, text)
            return GenerationResult(
                provider=self.name,
                model=self.model,
                kind=self.kind,
                text=text,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                latency_sec=latency,
                tiktoken_prompt_tokens=tk_in,
                tiktoken_output_tokens=tk_out,
                provider_prompt_tokens=p_prompt,
                provider_output_tokens=p_out,
                tokens_per_sec=tps,
            )
        except Exception as exc:
            latency = round(time.perf_counter() - start, 3)
            tk_in, _ = self._tiktoken_counts(system_prompt, user_prompt, "")
            return GenerationResult(
                provider=self.name,
                model=self.model,
                kind=self.kind,
                text="",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                latency_sec=latency,
                tiktoken_prompt_tokens=tk_in,
                tiktoken_output_tokens=0,
                error=f"Ollama error ({self.base_url}): {exc}",
            )


class GeminiProvider(BaseProvider):
    """Cloud LLM runner via Google AI Studio Gemini REST API."""

    name = "gemini"
    kind = "cloud"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 60,
        encoding_name: str = DEFAULT_ENCODING,
    ):
        super().__init__(
            model=model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            encoding_name=encoding_name,
        )
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_output_tokens: int = 300,
    ) -> GenerationResult:
        if not self.api_key:
            tk_in, _ = self._tiktoken_counts(system_prompt, user_prompt, "")
            return GenerationResult(
                provider=self.name,
                model=self.model,
                kind=self.kind,
                text="",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                latency_sec=0.0,
                tiktoken_prompt_tokens=tk_in,
                tiktoken_output_tokens=0,
                error="Missing GEMINI_API_KEY. Set it in .env or pass --gemini-key.",
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": float(temperature),
                "maxOutputTokens": int(max_output_tokens),
            },
        }
        start = time.perf_counter()
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            latency = round(time.perf_counter() - start, 3)

            candidates = data.get("candidates") or []
            parts = []
            if candidates:
                content = candidates[0].get("content") or {}
                for part in content.get("parts") or []:
                    if "text" in part:
                        parts.append(part["text"])
            text = "\n".join(parts).strip()

            usage = data.get("usageMetadata") or {}
            p_prompt = usage.get("promptTokenCount")
            p_out = usage.get("candidatesTokenCount")
            tk_in, tk_out = self._tiktoken_counts(system_prompt, user_prompt, text)
            eff_out = p_out or tk_out
            tps = round(eff_out / latency, 2) if latency > 0 and eff_out else None

            return GenerationResult(
                provider=self.name,
                model=self.model,
                kind=self.kind,
                text=text,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                latency_sec=latency,
                tiktoken_prompt_tokens=tk_in,
                tiktoken_output_tokens=tk_out,
                provider_prompt_tokens=p_prompt,
                provider_output_tokens=p_out,
                tokens_per_sec=tps,
            )
        except Exception as exc:
            latency = round(time.perf_counter() - start, 3)
            tk_in, _ = self._tiktoken_counts(system_prompt, user_prompt, "")
            detail = ""
            if hasattr(exc, "response") and exc.response is not None:
                detail = f" | {exc.response.text[:300]}"
            return GenerationResult(
                provider=self.name,
                model=self.model,
                kind=self.kind,
                text="",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                latency_sec=latency,
                tiktoken_prompt_tokens=tk_in,
                tiktoken_output_tokens=0,
                error=f"Gemini API error: {exc}{detail}",
            )


class GroqProvider(BaseProvider):
    """Cloud LLM runner via Groq OpenAI-compatible REST API."""

    name = "groq"
    kind = "cloud"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 60,
        encoding_name: str = DEFAULT_ENCODING,
    ):
        super().__init__(
            model=model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            encoding_name=encoding_name,
        )
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_output_tokens: int = 300,
    ) -> GenerationResult:
        if not self.api_key:
            tk_in, _ = self._tiktoken_counts(system_prompt, user_prompt, "")
            return GenerationResult(
                provider=self.name,
                model=self.model,
                kind=self.kind,
                text="",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                latency_sec=0.0,
                tiktoken_prompt_tokens=tk_in,
                tiktoken_output_tokens=0,
                error="Missing GROQ_API_KEY. Set it in .env or pass --groq-key.",
            )

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_output_tokens),
        }
        start = time.perf_counter()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            latency = round(time.perf_counter() - start, 3)

            choices = data.get("choices") or []
            text = ""
            if choices:
                text = ((choices[0].get("message") or {}).get("content") or "").strip()

            usage = data.get("usage") or {}
            p_prompt = usage.get("prompt_tokens")
            p_out = usage.get("completion_tokens")
            tk_in, tk_out = self._tiktoken_counts(system_prompt, user_prompt, text)
            eff_out = p_out or tk_out
            tps = round(eff_out / latency, 2) if latency > 0 and eff_out else None

            return GenerationResult(
                provider=self.name,
                model=self.model,
                kind=self.kind,
                text=text,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                latency_sec=latency,
                tiktoken_prompt_tokens=tk_in,
                tiktoken_output_tokens=tk_out,
                provider_prompt_tokens=p_prompt,
                provider_output_tokens=p_out,
                tokens_per_sec=tps,
            )
        except Exception as exc:
            latency = round(time.perf_counter() - start, 3)
            tk_in, _ = self._tiktoken_counts(system_prompt, user_prompt, "")
            detail = ""
            if hasattr(exc, "response") and exc.response is not None:
                detail = f" | {exc.response.text[:300]}"
            return GenerationResult(
                provider=self.name,
                model=self.model,
                kind=self.kind,
                text="",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                latency_sec=latency,
                tiktoken_prompt_tokens=tk_in,
                tiktoken_output_tokens=0,
                error=f"Groq API error: {exc}{detail}",
            )


class MockProvider(BaseProvider):
    """Deterministic offline provider for unit tests and dry runs."""

    name = "mock"
    kind = "mock"

    def __init__(self, model: str = "mock-summarizer-v1", encoding_name: str = DEFAULT_ENCODING):
        super().__init__(model=model, encoding_name=encoding_name)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_output_tokens: int = 300,
    ) -> GenerationResult:
        marker = "--- WEBPAGE CONTENT ---"
        body = user_prompt.split(marker, 1)[-1].strip() if marker in user_prompt else user_prompt
        sentences = [s.strip() for s in body.replace("\n", " ").split(".") if s.strip()]
        snippet = ". ".join(sentences[:3]) + ("." if sentences else "")

        lower_u = user_prompt.lower()
        if "valid json" in lower_u:
            text = json.dumps(
                {
                    "topic": "Webpage Summary",
                    "summary": snippet[:220],
                    "key_facts": sentences[:3] or ["No facts extracted"],
                    "target_audience": "General readers",
                }
            )
        elif "5 concise bullet points" in lower_u:
            bullets = [f"- {s}." for s in (sentences[:5] or ["Summary point"])]
            text = "\n".join(bullets)
        elif "exactly one clear sentence" in lower_u:
            text = (sentences[0] + ".") if sentences else "Summary unavailable."
        else:
            text = snippet or "Mock summary output."

        # Respect max_output_tokens roughly for testing token truncation
        words = text.split()
        max_words = max(5, int(max_output_tokens * 0.75))
        if len(words) > max_words:
            text = " ".join(words[:max_words])

        tk_in, tk_out = self._tiktoken_counts(system_prompt, user_prompt, text)
        return GenerationResult(
            provider=self.name,
            model=self.model,
            kind=self.kind,
            text=text,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            latency_sec=0.02,
            tiktoken_prompt_tokens=tk_in,
            tiktoken_output_tokens=tk_out,
            provider_prompt_tokens=tk_in,
            provider_output_tokens=tk_out,
            tokens_per_sec=round(tk_out / 0.02, 2),
        )


def build_provider(
    provider_name: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    encoding_name: str = DEFAULT_ENCODING,
) -> BaseProvider:
    key = provider_name.strip().lower()
    if key == "ollama":
        return OllamaProvider(model=model, base_url=base_url, encoding_name=encoding_name)
    if key == "gemini":
        return GeminiProvider(model=model, api_key=api_key, encoding_name=encoding_name)
    if key == "groq":
        return GroqProvider(model=model, api_key=api_key, encoding_name=encoding_name)
    if key == "mock":
        return MockProvider(model=model or "mock-summarizer-v1", encoding_name=encoding_name)
    raise ValueError(f"Unsupported provider '{provider_name}'. Choose ollama, gemini, groq, or mock.")


def detect_environment(ollama_base_url: Optional[str] = None) -> dict:
    """Inspect configured keys and local Ollama availability + pulled models."""
    base = (ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
    ollama_status = {"reachable": False, "base_url": base, "models": [], "error": None}
    try:
        resp = requests.get(f"{base}/api/tags", timeout=1.5)
        resp.raise_for_status()
        models = [m.get("name") for m in (resp.json().get("models") or []) if m.get("name")]
        ollama_status["reachable"] = True
        ollama_status["models"] = models
    except Exception as exc:
        ollama_status["error"] = str(exc)

    return {
        "ollama": ollama_status,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
        "groq_model": os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
    }
