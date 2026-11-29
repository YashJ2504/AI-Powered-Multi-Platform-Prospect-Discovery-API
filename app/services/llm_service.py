"""Thin wrapper around OpenAI Structured Outputs with model fallback and token accounting."""

from __future__ import annotations

import contextvars
import logging
import time
from dataclasses import dataclass, field
from typing import TypeVar

from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel

from app.config import get_settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    pass


@dataclass
class LLMUsage:
    calls: list[dict] = field(default_factory=list)

    @property
    def input_tokens(self) -> int:
        return sum(c["input_tokens"] for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c["output_tokens"] for c in self.calls)


# Per-request usage collector (set by the orchestrator, read for logging/benchmarks).
current_usage: contextvars.ContextVar[LLMUsage | None] = contextvars.ContextVar("current_usage", default=None)


def _is_reasoning_model(model: str) -> bool:
    return model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


class LLMService:
    def __init__(self, client: AsyncOpenAI | None = None) -> None:
        s = get_settings()
        self.settings = s
        self.client = client or (
            AsyncOpenAI(api_key=s.openai_api_key, timeout=s.openai_timeout_seconds, max_retries=2)
            if s.openai_api_key
            else None
        )

    @property
    def configured(self) -> bool:
        return self.client is not None

    async def parse(self, *, stage: str, system: str, user: str, schema: type[T], max_output_tokens: int = 4000) -> T:
        """Call the primary model, falling back to the secondary model on failure."""
        if not self.client:
            raise LLMUnavailableError("OPENAI_API_KEY is not configured")
        models = [self.settings.openai_model]
        if self.settings.openai_fallback_model and self.settings.openai_fallback_model not in models:
            models.append(self.settings.openai_fallback_model)

        last_exc: Exception | None = None
        for model in models:
            kwargs: dict = {
                "model": model,
                "input": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "text_format": schema,
                "max_output_tokens": max_output_tokens,
            }
            if _is_reasoning_model(model) and self.settings.openai_reasoning_effort:
                kwargs["reasoning"] = {"effort": self.settings.openai_reasoning_effort}
            started = time.perf_counter()
            try:
                try:
                    resp = await self.client.responses.parse(**kwargs)
                except BadRequestError as exc:
                    # Not every reasoning model accepts every effort value (e.g. "none"): retry the SAME
                    # model with its default reasoning instead of silently dropping to the fallback.
                    if "reasoning" not in kwargs or "reasoning" not in str(exc).lower():
                        raise
                    log.warning("LLM %s: %s rejected reasoning effort %r; retrying with model default",
                                stage, model, self.settings.openai_reasoning_effort)
                    kwargs.pop("reasoning")
                    started = time.perf_counter()
                    resp = await self.client.responses.parse(**kwargs)
            except Exception as exc:  # noqa: BLE001 - any provider error triggers fallback
                last_exc = exc
                log.warning("LLM %s failed on %s: %s", stage, model, str(exc)[:300])
                continue
            elapsed = int((time.perf_counter() - started) * 1000)
            usage = getattr(resp, "usage", None)
            record = {
                "stage": stage,
                "model": model,
                "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                "output_tokens": getattr(usage, "output_tokens", 0) or 0,
                "latency_ms": elapsed,
            }
            if (collector := current_usage.get()) is not None:
                collector.calls.append(record)
            log.info("llm stage=%s model=%s in=%s out=%s ms=%s", stage, model,
                     record["input_tokens"], record["output_tokens"], elapsed)
            parsed = resp.output_parsed
            if parsed is None:
                last_exc = RuntimeError(f"{model} returned no parsed output (refusal or truncation)")
                log.warning("LLM %s: %s", stage, last_exc)
                continue
            return parsed
        raise LLMUnavailableError(f"All LLM models failed for {stage}: {last_exc}")
