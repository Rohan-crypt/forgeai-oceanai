"""Model-agnostic LLM client with retries, prompt loading, and Pydantic JSON repair."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Type, TypeVar

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

logger = logging.getLogger("forgeai.llm")

T = TypeVar("T", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


def load_prompt(template_name: str, **variables: object) -> str:
    """Load a versioned prompt template from prompts/ and format variables."""
    path = PROMPTS_DIR / template_name
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    raw = path.read_text(encoding="utf-8")
    # Strip header comment lines starting with '# '
    lines = [ln for ln in raw.splitlines() if not ln.startswith("# ")]
    template = "\n".join(lines).strip()
    if variables:
        return template.format(**variables)
    return template


def extract_and_repair_json(raw_text: str) -> dict | list:
    """Extract JSON from noisy LLM output and repair common formatting issues."""
    text = raw_text.strip()

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Find first '{' or '['
    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [i for i in (start_obj, start_arr) if i != -1]
    if starts:
        start = min(starts)
        open_ch = text[start]
        close_ch = "}" if open_ch == "{" else "]"
        end = text.rfind(close_ch)
        if end > start:
            text = text[start : end + 1]

    # Attempt direct parse
    for candidate in (
        text,
        # Remove trailing commas before } or ]
        re.sub(r",\s*([}\]])", r"\1", text),
    ):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Fallback: replace unescaped newlines inside strings or control chars
    cleaned = re.sub(r"[\x00-\x1f]+", " ", text)
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    return json.loads(cleaned)


class LLMClient:
    """Unified LLM adapter for OpenAI-compatible endpoints and local Ollama."""

    def __init__(
        self,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        judge_model: str | None = None,
        temperature: float | None = None,
        max_retries: int | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        self.provider = (provider or os.getenv("FORGEAI_PROVIDER", "openai_compatible")).strip().lower()
        self.base_url = (base_url or os.getenv("FORGEAI_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("FORGEAI_API_KEY", "ollama")
        self.model = model or os.getenv("FORGEAI_MODEL", "qwen2.5:7b")
        self.judge_model = judge_model or os.getenv("FORGEAI_JUDGE_MODEL") or self.model
        self.temperature = temperature if temperature is not None else float(os.getenv("FORGEAI_TEMPERATURE", "0.2"))
        self.max_retries = max_retries if max_retries is not None else int(os.getenv("FORGEAI_MAX_RETRIES", "3"))
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else int(os.getenv("FORGEAI_TIMEOUT_SECONDS", "120"))
        )
        self._openai_client: OpenAI | None = None
        if self.provider != "ollama":
            self._openai_client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_seconds,
            )
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_tokens: int = 0
        self.total_latency_seconds: float = 0.0
        self.call_count: int = 0

    def get_usage_stats(self) -> dict[str, object]:
        return {
            "call_count": self.call_count,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_seconds": round(self.total_latency_seconds, 2),
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        """Send a chat completion request with exponential backoff retries."""
        target_model = model or self.model
        temp = self.temperature if temperature is None else temperature
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                if self.provider == "ollama":
                    ollama_url = self.base_url.removesuffix("/v1") + "/api/chat"
                    payload: dict[str, object] = {
                        "model": target_model,
                        "messages": messages,
                        "stream": False,
                        "options": {"temperature": temp},
                    }
                    if json_mode:
                        payload["format"] = "json"
                    resp = httpx.post(ollama_url, json=payload, timeout=self.timeout_seconds)
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["message"]["content"]
                    self.call_count += 1
                    self.total_latency_seconds += time.perf_counter() - t0
                    p_tok = int(data.get("prompt_eval_count") or sum(len(m["content"]) for m in messages) // 4)
                    c_tok = int(data.get("eval_count") or len(content) // 4)
                    self.total_prompt_tokens += p_tok
                    self.total_completion_tokens += c_tok
                    self.total_tokens += p_tok + c_tok
                    return content

                kwargs: dict[str, object] = {
                    "model": target_model,
                    "messages": messages,
                    "temperature": temp,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                try:
                    completion = self._openai_client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
                except Exception as inner_exc:
                    # Some OpenAI-compatible servers reject response_format
                    if json_mode and "response_format" in str(inner_exc).lower():
                        kwargs.pop("response_format", None)
                        completion = self._openai_client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
                    else:
                        raise
                content = completion.choices[0].message.content or ""
                self.call_count += 1
                self.total_latency_seconds += time.perf_counter() - t0
                usage = getattr(completion, "usage", None)
                if usage is not None:
                    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                    t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))
                else:
                    p_tok = sum(len(m["content"]) for m in messages) // 4
                    c_tok = len(content) // 4
                    t_tok = p_tok + c_tok
                self.total_prompt_tokens += p_tok
                self.total_completion_tokens += c_tok
                self.total_tokens += t_tok
                return content
            except Exception as exc:
                last_err = exc
                wait_s = min(2 ** (attempt - 1), 8)
                logger.warning("LLM call attempt %d/%d failed: %s. Retrying in %ds...", attempt, self.max_retries, exc, wait_s)
                time.sleep(wait_s)

        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_err}")

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        *,
        system_prompt: str = "You are a precise assistant that outputs strictly valid JSON.",
        model: str | None = None,
        temperature: float | None = None,
    ) -> T:
        """Call the LLM, repair/parse JSON, and validate against a Pydantic schema."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            raw = self.chat(messages, model=model, temperature=temperature, json_mode=True)
            try:
                parsed = extract_and_repair_json(raw)
                return schema.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = str(exc)
                logger.warning(
                    "Structured parse attempt %d/%d failed for %s: %s",
                    attempt,
                    self.max_retries,
                    schema.__name__,
                    last_error[:200],
                )
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed JSON/schema validation with error:\n{last_error}\n"
                            "Return ONLY valid JSON matching the required schema. No markdown or commentary."
                        ),
                    }
                )
        raise ValueError(f"Failed to parse {schema.__name__} after {self.max_retries} attempts: {last_error}")
