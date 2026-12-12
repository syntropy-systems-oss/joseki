"""Minimal token, FLOP, and env-step run ledger (with configurable safety ceilings)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import ComputeBudget


@dataclass
class RunLedger:
    compute_budget: ComputeBudget
    train_budget: ComputeBudget
    max_no_edit_turns: int = 20
    max_turns: int = 250
    max_billed_tokens: int = 0
    max_wall_seconds: float = 3600.0
    max_submit_attempts: int = 8

    # LLM token accounting (billed_agent_tokens = output_tokens + thinking_tokens)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    turns: int = 0
    truncated_turns: int = 0
    refusal_turns: int = 0
    thinking_strip_retries: int = 0
    peak_context_tokens: int = 0
    inference_seconds: float = 0.0
    prompt_eval_seconds: float = 0.0
    generation_seconds: float = 0.0
    provider_retry_sleep_seconds: float = 0.0
    session_wall_seconds: float = 0.0

    # Cumulative host-metered exploration compute (from `test` actions)
    compute_flops_used: int = 0
    compute_env_steps_used: int = 0
    test_runs: int = 0
    submit_attempts: int = 0
    no_edit_turns: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def billed_agent_tokens(self) -> int:
        return self.output_tokens + self.thinking_tokens

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_input_tokens - self.cache_creation_input_tokens)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.billed_agent_tokens

    @property
    def compute_exhausted(self) -> bool:
        return (
            self.compute_flops_used >= self.compute_budget.flops
            or self.compute_env_steps_used >= self.compute_budget.env_steps
        )

    @property
    def remaining_compute(self) -> ComputeBudget:
        return ComputeBudget(
            flops=max(0, self.compute_budget.flops - self.compute_flops_used),
            env_steps=max(0, self.compute_budget.env_steps - self.compute_env_steps_used),
        )

    def record_llm(
        self,
        *,
        input_tokens: int | None,
        output_tokens: int | None,
        thinking_tokens: int | None = 0,
        elapsed_s: float | None = 0.0,
        cached_input_tokens: int | None = 0,
        cache_creation_input_tokens: int | None = 0,
        finish_reason: str | None = None,
        prompt_eval_s: float | None = 0.0,
        generation_s: float | None = 0.0,
        retry_sleep_s: float | None = 0.0,
        thinking_stripped: bool = False,
    ) -> None:
        in_tok = max(0, int(input_tokens or 0))
        cached_tok = max(0, int(cached_input_tokens or 0))
        cache_create_tok = max(0, int(cache_creation_input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        think_tok = max(0, int(thinking_tokens or 0))
        el_s = max(0.0, float(elapsed_s or 0.0))
        pe_s = max(0.0, float(prompt_eval_s or 0.0))
        gen_s = max(0.0, float(generation_s or 0.0))
        sleep_s = max(0.0, float(retry_sleep_s or 0.0))

        self.input_tokens += in_tok
        self.cached_input_tokens += cached_tok
        self.cache_creation_input_tokens += cache_create_tok
        self.output_tokens += out_tok
        self.thinking_tokens += think_tok
        self.peak_context_tokens = max(self.peak_context_tokens, in_tok)
        self.inference_seconds += el_s
        self.prompt_eval_seconds += pe_s
        self.generation_seconds += gen_s
        self.provider_retry_sleep_seconds += sleep_s
        self.turns += 1
        if finish_reason == "length":
            self.truncated_turns += 1
        if finish_reason == "content_filter":
            self.refusal_turns += 1
        if thinking_stripped:
            self.thinking_strip_retries += 1

    def limit_reached(self, wall_seconds: float = 0.0) -> str | None:
        """Return stop_reason string if any rollout safety cap is reached, else None."""
        if self.max_no_edit_turns > 0 and self.no_edit_turns >= self.max_no_edit_turns:
            return "max_no_edit_turns"
        if self.max_turns > 0 and self.turns >= self.max_turns:
            return "max_turns"
        if self.max_billed_tokens > 0 and self.billed_agent_tokens >= self.max_billed_tokens:
            return "max_billed_tokens"
        if self.max_wall_seconds > 0 and wall_seconds >= self.max_wall_seconds:
            return "max_wall_seconds"
        if self.max_submit_attempts > 0 and self.submit_attempts >= self.max_submit_attempts:
            return "max_submit_attempts"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "compute_budget": self.compute_budget.to_dict(),
            "train_budget": self.train_budget.to_dict(),
            "max_no_edit_turns": self.max_no_edit_turns,
            "max_turns": self.max_turns,
            "max_billed_tokens": self.max_billed_tokens,
            "max_wall_seconds": self.max_wall_seconds,
            "max_submit_attempts": self.max_submit_attempts,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "kv_cache_hit_rate": round(self.cached_input_tokens / self.input_tokens, 4) if self.input_tokens else 0.0,
            "peak_context_tokens": self.peak_context_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "billed_agent_tokens": self.billed_agent_tokens,
            "total_tokens": self.total_tokens,
            "truncated_turns": self.truncated_turns,
            "refusal_turns": self.refusal_turns,
            "thinking_strip_retries": self.thinking_strip_retries,
            "turns": self.turns,
            "inference_seconds": round(self.inference_seconds, 3),
            "prompt_eval_seconds": round(self.prompt_eval_seconds, 3),
            "generation_seconds": round(self.generation_seconds, 3),
            "provider_retry_sleep_seconds": round(self.provider_retry_sleep_seconds, 3),
            "session_wall_seconds": round(self.session_wall_seconds, 3),
            "effective_tps": round(self.billed_agent_tokens / self.inference_seconds, 2)
            if self.inference_seconds > 0
            else 0.0,
            "compute_flops_used": self.compute_flops_used,
            "compute_env_steps_used": self.compute_env_steps_used,
            "test_runs": self.test_runs,
            "submit_attempts": self.submit_attempts,
            "no_edit_turns": self.no_edit_turns,
            "timing_mode": "flops_and_env_steps",
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        compute_budget: ComputeBudget | None = None,
        train_budget: ComputeBudget | None = None,
    ) -> RunLedger:
        cb_raw = data.get("compute_budget") or {}
        tb_raw = data.get("train_budget") or {}
        cb = compute_budget or ComputeBudget(flops=int(cb_raw.get("flops", 0)), env_steps=int(cb_raw.get("env_steps", 0)))
        tb = train_budget or ComputeBudget(flops=int(tb_raw.get("flops", 0)), env_steps=int(tb_raw.get("env_steps", 0)))
        return cls(
            compute_budget=cb,
            train_budget=tb,
            max_no_edit_turns=int(data.get("max_no_edit_turns", 20)),
            max_turns=int(data.get("max_turns", 250)),
            max_billed_tokens=int(data.get("max_billed_tokens", 0)),
            max_wall_seconds=float(data.get("max_wall_seconds", 3600.0)),
            max_submit_attempts=int(data.get("max_submit_attempts", 8)),
            input_tokens=int(data.get("input_tokens", 0)),
            cached_input_tokens=int(data.get("cached_input_tokens", 0)),
            cache_creation_input_tokens=int(data.get("cache_creation_input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            thinking_tokens=int(data.get("thinking_tokens", 0)),
            turns=int(data.get("turns", 0)),
            truncated_turns=int(data.get("truncated_turns", 0)),
            refusal_turns=int(data.get("refusal_turns", 0)),
            thinking_strip_retries=int(data.get("thinking_strip_retries", 0)),
            peak_context_tokens=int(data.get("peak_context_tokens", 0)),
            inference_seconds=float(data.get("inference_seconds", 0.0)),
            prompt_eval_seconds=float(data.get("prompt_eval_seconds", 0.0)),
            generation_seconds=float(data.get("generation_seconds", 0.0)),
            provider_retry_sleep_seconds=float(data.get("provider_retry_sleep_seconds", 0.0)),
            session_wall_seconds=float(data.get("session_wall_seconds", 0.0)),
            compute_flops_used=int(data.get("compute_flops_used", 0)),
            compute_env_steps_used=int(data.get("compute_env_steps_used", 0)),
            test_runs=int(data.get("test_runs", 0)),
            submit_attempts=int(data.get("submit_attempts", 0)),
            no_edit_turns=int(data.get("no_edit_turns", 0)),
        )
