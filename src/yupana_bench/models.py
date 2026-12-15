"""Model adapters (OpenAI-compatible, Anthropic, and MockModel) for yupana-bench.

Uses only the Python standard library (urllib) to keep dependencies minimal.
API keys are always read from environment variables, never hardcoded.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

from yupana_bench.yupana import (
    DEFAULT_SERIALIZATION,
    SERIALIZATION_COUNTS,
    SERIALIZATION_O,
    decimal_to_yupana,
    parse_ascii_table,
    simplify,
    simplify_with_trace,
)

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"

_TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_TEMPERATURE_ERROR_RE = re.compile(r"temperature", re.IGNORECASE)
_REASONING_EFFORT_ERROR_RE = re.compile(r"reasoning_effort", re.IGNORECASE)
_MAX_COMPLETION_TOKENS_ERROR_RE = re.compile(
    r"max_completion_tokens|max_tokens", re.IGNORECASE
)
_DECIMAL_EXPR_RE = re.compile(r"^\s*([0-9]+(?:\s*\+\s*[0-9]+)+)\s*$", re.MULTILINE)
_DECIMAL_TO_YUPANA_RE = re.compile(r"Decimal number:\s*([0-9]+)", re.IGNORECASE)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a model evaluated by ``evaluate.py``."""

    name: str
    provider: str  # "mock" | "openai" | "anthropic"
    model_id: str
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float | None = 0.0
    reasoning_effort: str | None = None  # e.g. "low" | "medium" | "high"
    max_tokens: int = 512
    timeout: float = 60.0
    max_retries: int = 3
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None
    # Optional MockModel parameters (ignored by API providers).
    mock_seed: int = 123
    mock_accuracy: dict[str, float] = field(default_factory=dict)
    mock_truncate_rate: float = 0.0
    mock_malformed_rate: float = 0.0

    def resolved_base_url(self) -> str | None:
        if self.base_url:
            return self.base_url.rstrip("/")
        if self.provider == "openai":
            return DEFAULT_OPENAI_BASE_URL
        if self.provider == "anthropic":
            return DEFAULT_ANTHROPIC_BASE_URL
        return None

    def resolved_api_key_env(self) -> str | None:
        if self.api_key_env:
            return self.api_key_env
        if self.provider == "openai":
            return "OPENAI_API_KEY"
        if self.provider == "anthropic":
            return "ANTHROPIC_API_KEY"
        return None


@dataclass(frozen=True)
class ModelResponse:
    """Standardized output of a single model invocation."""

    text: str
    finish_reason: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    effective_params: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0

    @property
    def is_truncated(self) -> bool:
        """Return True iff generation stopped because it hit ``max_tokens``."""
        return self.finish_reason in ("length", "max_tokens")


class BaseModel(ABC):
    """Abstract interface implemented by all API providers and MockModel."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    def generate(self, prompt: str) -> ModelResponse:
        """Send ``prompt`` to the model and return a ``ModelResponse``."""


def _is_temperature_rejection(status_code: int, body: str) -> bool:
    """Return True if an HTTP 400/422 error indicates unsupported ``temperature``."""
    return status_code in (400, 422) and bool(_TEMPERATURE_ERROR_RE.search(body))


def _is_reasoning_effort_rejection(status_code: int, body: str) -> bool:
    """Return True if an HTTP 400/422 error indicates unsupported ``reasoning_effort``."""
    return status_code in (400, 422) and bool(_REASONING_EFFORT_ERROR_RE.search(body))


def _is_max_tokens_rejection(status_code: int, body: str) -> bool:
    """Return True if an HTTP 400/422 error requests ``max_completion_tokens`` instead."""
    return status_code in (400, 422) and bool(
        _MAX_COMPLETION_TOKENS_ERROR_RE.search(body)
        and "max_completion_tokens" in body.lower()
    )


def _http_post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
) -> tuple[int, str]:
    """Perform an HTTP POST with JSON payload, returning ``(status_code, body_text)``."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), body


class _HTTPModelBase(BaseModel):
    """Shared retry + temperature-fallback machinery for HTTP API models."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        http_post: Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]
        | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(config)
        self._http_post = http_post or _http_post_json
        self._sleep = sleep_fn
        self._omit_temperature = config.temperature is None
        self._omit_reasoning_effort = config.reasoning_effort is None
        self._use_max_completion_tokens = False

    def _get_api_key(self) -> str:
        env_var = self.config.resolved_api_key_env()
        if not env_var:
            raise RuntimeError(f"No API key env var configured for {self.config.name!r}")
        key = os.environ.get(env_var, "").strip()
        if not key:
            raise RuntimeError(
                f"Missing API key in environment variable {env_var!r} "
                f"for model {self.config.name!r}"
            )
        return key

    @abstractmethod
    def _build_request(
        self, prompt: str, *, include_temperature: bool
    ) -> tuple[str, dict[str, str], dict[str, Any], dict[str, Any]]:
        """Return ``(url, headers, payload, effective_params)``."""

    @abstractmethod
    def _parse_response(
        self, body: dict[str, Any], effective_params: dict[str, Any], latency_s: float
    ) -> ModelResponse:
        """Parse provider JSON body into ``ModelResponse``."""

    def generate(self, prompt: str) -> ModelResponse:
        last_error: str = ""
        attempt = 0
        while attempt <= self.config.max_retries:
            include_temp = (
                not self._omit_temperature and self.config.temperature is not None
            )
            url, headers, payload, effective_params = self._build_request(
                prompt, include_temperature=include_temp
            )
            t0 = time.monotonic()
            try:
                status, raw_body = self._http_post(
                    url, headers, payload, self.config.timeout
                )
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = f"Network error: {exc}"
                if attempt < self.config.max_retries:
                    self._sleep(min(2.0**attempt, 16.0))
                    attempt += 1
                    continue
                raise RuntimeError(last_error) from exc

            latency_s = time.monotonic() - t0

            if status == 200:
                parsed = json.loads(raw_body)
                return self._parse_response(parsed, effective_params, latency_s)

            # Some models (e.g. reasoning models) reject `temperature`: omit and retry immediately.
            if include_temp and _is_temperature_rejection(status, raw_body):
                self._omit_temperature = True
                continue

            # Some models reject `reasoning_effort`: omit and retry immediately.
            if (
                not self._omit_reasoning_effort
                and self.config.reasoning_effort is not None
                and _is_reasoning_effort_rejection(status, raw_body)
            ):
                self._omit_reasoning_effort = True
                continue

            # Some OpenAI reasoning models require `max_completion_tokens` instead of `max_tokens`.
            if (
                self.config.provider == "openai"
                and not self._use_max_completion_tokens
                and _is_max_tokens_rejection(status, raw_body)
            ):
                self._use_max_completion_tokens = True
                continue

            last_error = f"HTTP {status}: {raw_body[:300]}"
            if status in _TRANSIENT_HTTP_CODES and attempt < self.config.max_retries:
                self._sleep(min(2.0**attempt, 16.0))
                attempt += 1
                continue

            raise RuntimeError(
                f"API request failed for {self.config.name!r} ({last_error})"
            )

        raise RuntimeError(
            f"API request exhausted retries for {self.config.name!r} ({last_error})"
        )


class OpenAICompatibleModel(_HTTPModelBase):
    """Adapter for OpenAI-compatible ``/chat/completions`` endpoints."""

    def _build_request(
        self, prompt: str, *, include_temperature: bool
    ) -> tuple[str, dict[str, str], dict[str, Any], dict[str, Any]]:
        api_key = self._get_api_key()
        base_url = self.config.resolved_base_url() or DEFAULT_OPENAI_BASE_URL
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        tokens_key = (
            "max_completion_tokens"
            if self._use_max_completion_tokens
            else "max_tokens"
        )
        payload: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": [{"role": "user", "content": prompt}],
            tokens_key: self.config.max_tokens,
        }
        effective_params: dict[str, Any] = {
            "model": self.config.model_id,
            tokens_key: self.config.max_tokens,
        }
        if include_temperature and self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
            effective_params["temperature"] = self.config.temperature
        if (
            not self._omit_reasoning_effort
            and self.config.reasoning_effort is not None
        ):
            payload["reasoning_effort"] = self.config.reasoning_effort
            effective_params["reasoning_effort"] = self.config.reasoning_effort
        return url, headers, payload, effective_params

    def _parse_response(
        self, body: dict[str, Any], effective_params: dict[str, Any], latency_s: float
    ) -> ModelResponse:
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI response missing choices: {body}")
        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        finish_reason = str(choice.get("finish_reason") or "unknown")
        usage = body.get("usage") or {}
        return ModelResponse(
            text=text,
            finish_reason=finish_reason,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            effective_params=effective_params,
            latency_s=latency_s,
        )


class AnthropicModel(_HTTPModelBase):
    """Adapter for Anthropic ``/messages`` endpoints."""

    def _build_request(
        self, prompt: str, *, include_temperature: bool
    ) -> tuple[str, dict[str, str], dict[str, Any], dict[str, Any]]:
        api_key = self._get_api_key()
        base_url = self.config.resolved_base_url() or DEFAULT_ANTHROPIC_BASE_URL
        url = f"{base_url}/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": DEFAULT_ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        tokens_key = (
            "max_completion_tokens"
            if self._use_max_completion_tokens
            else "max_tokens"
        )
        payload: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": [{"role": "user", "content": prompt}],
            tokens_key: self.config.max_tokens,
        }
        effective_params: dict[str, Any] = {
            "model": self.config.model_id,
            tokens_key: self.config.max_tokens,
        }
        if include_temperature and self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
            effective_params["temperature"] = self.config.temperature
        if (
            not self._omit_reasoning_effort
            and self.config.reasoning_effort is not None
        ):
            payload["reasoning_effort"] = self.config.reasoning_effort
            effective_params["reasoning_effort"] = self.config.reasoning_effort
        return url, headers, payload, effective_params

    def _parse_response(
        self, body: dict[str, Any], effective_params: dict[str, Any], latency_s: float
    ) -> ModelResponse:
        content_blocks = body.get("content") or []
        text_parts = [
            block.get("text", "")
            for block in content_blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        text = "".join(text_parts)
        finish_reason = str(body.get("stop_reason") or "unknown")
        usage = body.get("usage") or {}
        return ModelResponse(
            text=text,
            finish_reason=finish_reason,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            effective_params=effective_params,
            latency_s=latency_s,
        )


class MockModel(BaseModel):
    """Deterministic zero-cost model for testing the full evaluation pipeline.

    Solves prompts directly from the prompt text (never peeking at ground truth)
    and injects configurable error, truncation, and malformed-output rates.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self._rng = random.Random(config.mock_seed)
        self._accuracy: dict[str, float] = {
            "decimal_to_decimal": 0.95,
            "yupana_to_decimal": 0.75,
            "yupana_simplify": 0.65,
            "yupana_moves": 0.70,
            "decimal_to_yupana": 0.70,
            **config.mock_accuracy,
        }

    def _detect_task_and_solve(self, prompt: str) -> tuple[str, int, str]:
        """Parse the prompt directly to recover ``(task, exact_sum, serialization)``."""
        serialization = (
            SERIALIZATION_O
            if "repeated 'o'" in prompt
            else SERIALIZATION_COUNTS
        )

        if "Current board (turn " in prompt:
            board, _ = parse_ascii_table(prompt, serialization=serialization, strict=False)
            return "yupana_moves_turn", board.to_int(), serialization

        if "Legal Tawa Pukllay moves" in prompt and "Now solve this board:" in prompt:
            tail = prompt.split("Now solve this board:", 1)[1]
            board, _ = parse_ascii_table(tail, serialization=serialization, strict=False)
            return "yupana_moves", board.to_int(), serialization

        if "Decimal number:" in prompt:
            m = _DECIMAL_TO_YUPANA_RE.search(prompt)
            if m:
                return "decimal_to_yupana", int(m.group(1)), serialization

        if "Stacked board:" in prompt:
            board, _ = parse_ascii_table(prompt, serialization=serialization, strict=False)
            simplified = simplify(board)
            return "yupana_simplify", simplified.to_int(), serialization

        if "Board 1:" in prompt:
            chunks = re.split(r"Board\s+\d+:", prompt)[1:]
            total = 0
            for chunk in chunks:
                board, _ = parse_ascii_table(
                    chunk, serialization=serialization, strict=False
                )
                total += board.to_int()
            return "yupana_to_decimal", total, serialization

        match = _DECIMAL_EXPR_RE.search(prompt)
        if match:
            nums = [int(tok.strip()) for tok in match.group(1).split("+")]
            return "decimal_to_decimal", sum(nums), "decimal"

        raise ValueError("MockModel could not infer task from prompt")

    def generate(self, prompt: str) -> ModelResponse:
        task, true_sum, serialization = self._detect_task_and_solve(prompt)
        effective_params: dict[str, Any] = {
            "model": self.config.model_id,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.temperature is not None:
            effective_params["temperature"] = self.config.temperature
        if self.config.reasoning_effort is not None:
            effective_params["reasoning_effort"] = self.config.reasoning_effort

        in_tokens = max(1, len(prompt) // 4)

        # Simulate max_tokens truncation.
        if self.config.mock_truncate_rate > 0 and self._rng.random() < self.config.mock_truncate_rate:
            return ModelResponse(
                text="Let me compute this step by step...\nFirst, looking at row 1...",
                finish_reason="length",
                input_tokens=in_tokens,
                output_tokens=self.config.max_tokens,
                effective_params=effective_params,
                latency_s=0.001,
            )

        # Simulate malformed (unparseable) response.
        if self.config.mock_malformed_rate > 0 and self._rng.random() < self.config.mock_malformed_rate:
            return ModelResponse(
                text="I am not sure how to read this board.",
                finish_reason="stop",
                input_tokens=in_tokens,
                output_tokens=12,
                effective_params=effective_params,
                latency_s=0.001,
            )

        p_correct = self._accuracy.get(task, 0.8)
        is_correct = self._rng.random() < p_correct
        pred_val = true_sum if is_correct else max(0, (true_sum + 10) % 100_000)
        if not is_correct and pred_val == true_sum:
            pred_val = (true_sum + 1) % 100_000

        if task == "yupana_moves_turn":
            board, _ = parse_ascii_table(prompt, serialization=serialization, strict=False)
            _, ref_moves = simplify_with_trace(board)
            if not ref_moves:
                text = "DONE"
            elif self._rng.random() < self._accuracy.get("yupana_moves", 0.7):
                text = f"{ref_moves[0].move}@{ref_moves[0].row}"
            else:
                text = "iskay@10000"  # Deliberately likely-illegal move for testing
        elif task == "yupana_moves":
            tail = prompt.split("Now solve this board:", 1)[1]
            board, _ = parse_ascii_table(tail, serialization=serialization, strict=False)
            _, ref_moves = simplify_with_trace(board)
            if is_correct:
                lines = [
                    f"{i}. {m.move}@{m.row}" for i, m in enumerate(ref_moves, start=1)
                ]
                lines.append("DONE")
                text = "Answer:\n" + "\n".join(lines)
            else:
                # Inject a realistic illegal move (or stopped_early) for testing.
                if ref_moves:
                    lines = [f"1. {ref_moves[0].move}@{ref_moves[0].row}", "2. pisqa@10000", "DONE"]
                else:
                    lines = ["1. iskay@10", "DONE"]
                text = "Answer:\n" + "\n".join(lines)
        elif task in ("yupana_simplify", "decimal_to_yupana"):
            board_str = decimal_to_yupana(pred_val).to_ascii(serialization=serialization)
            text = f"Canonical board:\nAnswer:\n{board_str}"
        else:
            text = f"Computing the sum carefully.\nAnswer: {pred_val}"

        return ModelResponse(
            text=text,
            finish_reason="stop",
            input_tokens=in_tokens,
            output_tokens=max(1, len(text) // 4),
            effective_params=effective_params,
            latency_s=0.001,
        )


def build_model(config: ModelConfig) -> BaseModel:
    """Instantiate the appropriate ``BaseModel`` adapter for ``config``."""
    if config.provider == "mock":
        return MockModel(config)
    if config.provider == "openai":
        return OpenAICompatibleModel(config)
    if config.provider == "anthropic":
        return AnthropicModel(config)
    raise ValueError(f"Unsupported provider: {config.provider!r}")
