"""Standard API backends for Joseki (OpenAI-compatible & Anthropic Messages).

Model-agnostic by design: local servers (vLLM, SGLang, Ollama, llama.cpp, or any
custom OpenAI-compatible bridge) connect via `OPENAI_BASE_URL` or `openai:model@url`.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

_TRANSIENT_HTTP_STATUS = (429, 500, 502, 503, 504, 529)
_REMOTE_MAX_ATTEMPTS = 13  # 2+4+8+16+32+64 + 6*120 = 846s (~14.1 min) outage ride-through
_LOCAL_MAX_ATTEMPTS = 6


def _text_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:24]


def _is_local_url(base_url: str) -> bool:
    u = (base_url or "").lower()
    return u.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]", "http://host.docker.internal"))


def _retry_wait_seconds(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        ra = retry_after.strip()
        if ra.replace(".", "", 1).isdigit():
            return min(max(1.0, float(ra)), 120.0)
    return min(max(1.0, (2.0 ** attempt) * 2.0), 120.0)


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    thinking: str
    tool_calls: list[ToolCall]
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    elapsed_s: float
    cached_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    finish_reason: str = ""
    prompt_eval_s: float | None = None
    generation_s: float | None = None
    thinking_blocks: list[dict[str, Any]] = field(default_factory=list)
    raw_usage: dict[str, Any] = field(default_factory=dict)
    retry_sleep_s: float = 0.0
    thinking_stripped: bool = False


class LLMBackend(ABC):
    name: str

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        ...

    def restore_from_trace(self, trace_path: Path) -> int:
        """Rehydrate provider-specific reasoning/thinking caches from prior trace.jsonl events."""
        return 0

    def close(self) -> None:
        pass


class OpenAIBackend(LLMBackend):
    """Any OpenAI-compatible Chat Completions API (OpenAI, OpenRouter, Gemini, vLLM, oMLX, Ollama)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temp: float | None = None,
        extra_body: dict[str, Any] | None = None,
        fallback_openai_env: bool = True,
    ):
        self.model = model
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        if api_key:
            self.api_key = api_key
        elif fallback_openai_env:
            self.api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPEN_AI_API_KEY") or "local"
        else:
            raise ValueError(f"Missing API key for model {model!r} at {self.base_url} (refusing to fall back to OPENAI_API_KEY).")
        self.temp = temp
        self.extra_body = dict(extra_body or {})
        self.name = model.replace("/", "_")
        self._client = httpx.Client(timeout=1800.0)
        self._signed_thinking_by_tool_id: dict[str, list[dict[str, Any]]] = {}
        self._signed_thinking_by_text_hash: dict[str, list[dict[str, Any]]] = {}
        self._tool_extra_content: dict[str, dict[str, Any]] = {}
        self._responses_reasoning_by_call_id: dict[str, list[dict[str, Any]]] = {}
        self._responses_reasoning_by_text_hash: dict[str, list[dict[str, Any]]] = {}

    def _use_responses_api(self) -> bool:
        if self.extra_body.get("use_responses"):
            return True
        if self.base_url == "https://api.openai.com/v1" and (
            self.model.startswith(("gpt-5.", "gpt-5-", "gpt-6.", "gpt-6-"))
            or self.model in ("gpt-5", "gpt-6")
            or "codex" in self.model
        ):
            return True
        return False

    def _chat_responses(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
    ) -> LLMResponse:
        instructions_parts: list[str] = []
        input_items: list[dict[str, Any]] = []
        for m in messages:
            role = str(m.get("role") or "")
            if role in ("system", "developer"):
                txt = m.get("content") or ""
                if isinstance(txt, list):
                    txt = "\n".join(str(b.get("text", "")) for b in txt if isinstance(b, dict))
                if str(txt).strip():
                    instructions_parts.append(str(txt))
                continue
            if role == "user":
                input_items.append({"role": "user", "content": m.get("content") or ""})
                continue
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                txt = m.get("content") or ""
                # Re-attach preserved encrypted reasoning items before assistant message/tool calls
                if tcs:
                    first_id = str(tcs[0].get("id") or "")
                    for r_item in self._responses_reasoning_by_call_id.get(first_id, []):
                        input_items.append(r_item)
                elif isinstance(txt, str) and txt:
                    for r_item in self._responses_reasoning_by_text_hash.get(_text_fingerprint(txt), []):
                        input_items.append(r_item)
                if isinstance(txt, str) and txt:
                    input_items.append({"role": "assistant", "content": txt})
                for tc in tcs:
                    fn = tc["function"]
                    args = fn.get("arguments", "{}")
                    if not isinstance(args, str):
                        args = json.dumps(args)
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": str(tc["id"]),
                            "name": str(fn["name"]),
                            "arguments": args,
                        }
                    )
                continue
            if role == "tool":
                out_str = m.get("content")
                if not isinstance(out_str, str):
                    out_str = json.dumps(out_str)
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": str(m.get("tool_call_id") or ""),
                        "output": out_str,
                    }
                )

        options = dict(self.extra_body)
        options.pop("use_responses", None)
        options.pop("temperature", None)
        for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            if key in options:
                opt_val = int(options.pop(key))
                max_tokens = min(max_tokens, opt_val) if max_tokens else opt_val
        effort = options.pop("reasoning_effort", None)
        reasoning_cfg = options.pop("reasoning", None)
        if effort and not reasoning_cfg:
            reasoning_cfg = {"effort": str(effort)}

        payload: dict[str, Any] = {
            **options,
            "model": self.model,
            "input": input_items,
            "store": False,
            "stream": True,
        }
        if max_tokens is not None and max_tokens > 0:
            payload["max_output_tokens"] = int(max_tokens)
        if instructions_parts:
            payload["instructions"] = "\n\n".join(instructions_parts)
        if reasoning_cfg:
            payload["reasoning"] = reasoning_cfg
            payload.setdefault("include", ["reasoning.encrypted_content"])
        if tools:
            resp_tools = []
            for t in tools:
                if t.get("type") == "function" and "function" in t:
                    fn = t["function"]
                    resp_tools.append(
                        {
                            "type": "function",
                            "name": fn["name"],
                            "description": fn.get("description", ""),
                            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                            "strict": bool(fn.get("strict", False)),
                        }
                    )
                else:
                    resp_tools.append(t)
            payload["tools"] = resp_tools

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        resp_obj: dict[str, Any] | None = None
        retry_sleep_s = 0.0
        max_attempts = _LOCAL_MAX_ATTEMPTS if _is_local_url(self.base_url) else _REMOTE_MAX_ATTEMPTS
        for attempt in range(max_attempts):
            try:
                completed: dict[str, Any] | None = None
                with self._client.stream(
                    "POST",
                    f"{self.base_url}/responses",
                    headers=headers,
                    json=payload,
                    timeout=httpx.Timeout(connect=30.0, read=900.0, write=60.0, pool=30.0),
                ) as r:
                    if r.status_code in _TRANSIENT_HTTP_STATUS and attempt < max_attempts - 1:
                        r.read()
                        wait_s = _retry_wait_seconds(attempt, r.headers.get("retry-after"))
                        time.sleep(wait_s)
                        retry_sleep_s += wait_s
                        continue
                    if r.status_code >= 400:
                        err_body = r.read().decode("utf-8", errors="replace")[:500]
                        raise RuntimeError(f"OpenAI /v1/responses HTTP {r.status_code}: {err_body}")
                    for raw_ln in r.iter_lines():
                        ln = raw_ln.strip()
                        if not ln.startswith("data:"):
                            continue
                        ds = ln[5:].strip()
                        if not ds or ds == "[DONE]":
                            continue
                        ev = json.loads(ds)
                        etype = ev.get("type")
                        if etype in ("response.completed", "response.incomplete") and isinstance(ev.get("response"), dict):
                            completed = ev["response"]
                        elif etype == "response.failed":
                            err = (ev.get("response") or {}).get("error") or ev
                            raise RuntimeError(f"OpenAI /v1/responses failed: {err}")
                if completed is None:
                    if attempt < max_attempts - 1:
                        wait_s = _retry_wait_seconds(attempt)
                        time.sleep(wait_s)
                        retry_sleep_s += wait_s
                        continue
                    raise RuntimeError("OpenAI /v1/responses stream ended without response.completed")
                resp_obj = completed
                break
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    wait_s = _retry_wait_seconds(attempt)
                    time.sleep(wait_s)
                    retry_sleep_s += wait_s
                    continue
                raise
        if resp_obj is None:
            raise RuntimeError(f"OpenAI /v1/responses failed after retries: {last_exc}")
        elapsed = max(0.0, (time.perf_counter() - t0) - retry_sleep_s)

        content_parts: list[str] = []
        calls: list[ToolCall] = []
        reasoning_items: list[dict[str, Any]] = []
        for item in resp_obj.get("output") or []:
            itype = item.get("type")
            if itype == "reasoning":
                if item.get("encrypted_content"):
                    reasoning_items.append(
                        {
                            "type": "reasoning",
                            "id": item.get("id"),
                            "summary": item.get("summary") or [],
                            "encrypted_content": item["encrypted_content"],
                        }
                    )
            elif itype == "message":
                for part in item.get("content") or []:
                    if part.get("type") in ("output_text", "text") and part.get("text"):
                        content_parts.append(str(part["text"]))
            elif itype == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or "call")
                raw_args = item.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed = {}
                calls.append(
                    ToolCall(
                        id=call_id,
                        name=str(item["name"]),
                        args=parsed if isinstance(parsed, dict) else {},
                    )
                )

        content_str = "".join(content_parts)
        if reasoning_items:
            if calls:
                self._responses_reasoning_by_call_id[calls[0].id] = reasoning_items
            elif content_str:
                self._responses_reasoning_by_text_hash[_text_fingerprint(content_str)] = reasoning_items

        usage = resp_obj.get("usage")
        if not isinstance(usage, dict) or "output_tokens" not in usage:
            raise ValueError("OpenAI /v1/responses omitted authoritative output_tokens usage")
        in_tok = int(usage.get("input_tokens", 0) or 0)
        in_det = usage.get("input_tokens_details") or {}
        cached_in = int(in_det.get("cached_tokens", 0) or 0)
        cache_create = int(in_det.get("cache_write_tokens", 0) or 0)
        total_out = int(usage["output_tokens"] or 0)
        out_det = usage.get("output_tokens_details") or {}
        think_tok = int(out_det.get("reasoning_tokens", 0) or 0)
        # OpenAI Responses `output_tokens` ALREADY includes `reasoning_tokens`.
        # Split into non-reasoning visible output + reasoning so ledger.billed_agent_tokens == total_out.
        visible_out = max(0, total_out - think_tok)
        total_tok = int(usage.get("total_tokens", 0) or 0)
        if total_tok > 0 and (in_tok + visible_out + think_tok != total_tok):
            raise ValueError(
                f"Inconsistent OpenAI /v1/responses usage: input={in_tok}, "
                f"output={total_out}, reasoning={think_tok}, total={total_tok}"
            )
        finish_reason = str(resp_obj.get("status") or "")
        inc_reason = str(((resp_obj.get("incomplete_details") or {}).get("reason")) or "")
        if finish_reason == "incomplete" and inc_reason == "max_output_tokens":
            finish_reason = "length"
        elif calls and finish_reason == "completed":
            finish_reason = "tool_calls"
        elif finish_reason == "completed":
            finish_reason = "stop"

        return LLMResponse(
            content=content_str,
            tool_calls=calls,
            input_tokens=in_tok,
            output_tokens=visible_out,
            thinking_tokens=think_tok,
            thinking="",
            thinking_blocks=reasoning_items,
            elapsed_s=round(elapsed, 3),
            cached_input_tokens=cached_in,
            cache_creation_input_tokens=cache_create,
            finish_reason=finish_reason,
            raw_usage=dict(usage),
            retry_sleep_s=round(retry_sleep_s, 3),
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
    ) -> LLMResponse:
        if self._use_responses_api():
            return self._chat_responses(messages, tools, max_tokens=max_tokens)
        preserve_reasoning = self.base_url != "https://api.openai.com/v1"
        wire_msgs = []
        for m in messages:
            msg = dict(m)
            if not preserve_reasoning or not msg.get("reasoning_content"):
                msg.pop("reasoning_content", None)
            if msg.get("tool_calls"):
                wire_tcs = []
                for tc in msg["tool_calls"]:
                    fn = dict(tc["function"])
                    if not isinstance(fn.get("arguments"), str):
                        fn["arguments"] = json.dumps(fn.get("arguments", {}))
                    tc_out: dict[str, Any] = {"id": tc["id"], "type": "function", "function": fn}
                    ec = tc.get("extra_content") or self._tool_extra_content.get(str(tc.get("id", "")))
                    if ec:
                        tc_out["extra_content"] = ec
                    wire_tcs.append(tc_out)
                msg["tool_calls"] = wire_tcs
            wire_msgs.append(msg)

        options = dict(self.extra_body)
        explicit_temp_none = "temperature" in options and options["temperature"] is None
        if explicit_temp_none:
            options.pop("temperature")
        limit_field = "max_completion_tokens" if (
            self.base_url == "https://api.openai.com/v1" or "max_completion_tokens" in options
        ) else "max_tokens"
        for key in ("max_tokens", "max_completion_tokens"):
            if key in options:
                opt_val = int(options.pop(key))
                max_tokens = min(max_tokens, opt_val) if max_tokens else opt_val
        payload: dict[str, Any] = {
            **options,
            "model": self.model,
            "messages": wire_msgs,
        }
        if max_tokens is not None and max_tokens > 0:
            payload[limit_field] = int(max_tokens)
        if self.temp is not None and not explicit_temp_none and (
            self.base_url != "https://api.openai.com/v1" or not self.model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        ):
            payload.setdefault("temperature", self.temp)
        if tools:
            payload["tools"] = tools

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        use_stream = (
            "generativelanguage.googleapis.com" in self.base_url
            or self.base_url == "https://api.openai.com/v1"
        )
        if use_stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        t0 = time.perf_counter()
        last_exc: Exception | None = None
        data: dict[str, Any] | None = None
        retry_sleep_s = 0.0
        max_attempts = _LOCAL_MAX_ATTEMPTS if _is_local_url(self.base_url) else _REMOTE_MAX_ATTEMPTS
        for attempt in range(max_attempts):
            try:
                if not use_stream:
                    r = self._client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                    if r.status_code in _TRANSIENT_HTTP_STATUS and attempt < max_attempts - 1:
                        wait_s = _retry_wait_seconds(attempt, r.headers.get("retry-after"))
                        time.sleep(wait_s)
                        retry_sleep_s += wait_s
                        continue
                    r.raise_for_status()
                    data = r.json()
                    break

                # Streaming SSE path (keeps long thinking turns alive & avoids idle TCP drops)
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                msg_extra_content: dict[str, Any] | None = None
                tc_accum: dict[int, dict[str, Any]] = {}
                finish_reason_s = ""
                usage_s: dict[str, Any] = {}
                with self._client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=httpx.Timeout(connect=30.0, read=900.0, write=60.0, pool=30.0),
                ) as r:
                    if r.status_code in _TRANSIENT_HTTP_STATUS and attempt < max_attempts - 1:
                        r.read()
                        wait_s = _retry_wait_seconds(attempt, r.headers.get("retry-after"))
                        time.sleep(wait_s)
                        retry_sleep_s += wait_s
                        continue
                    if r.status_code >= 400:
                        r.read()
                        r.raise_for_status()
                    for raw_ln in r.iter_lines():
                        ln = raw_ln.strip()
                        if not ln.startswith("data:"):
                            continue
                        ds = ln[5:].strip()
                        if not ds or ds == "[DONE]":
                            continue
                        ev = json.loads(ds)
                        if ev.get("usage"):
                            usage_s = ev["usage"]
                        choices = ev.get("choices") or []
                        if not choices:
                            continue
                        ch0 = choices[0]
                        if ch0.get("finish_reason"):
                            finish_reason_s = str(ch0["finish_reason"])
                        delta = ch0.get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(str(delta["content"]))
                        rc = delta.get("reasoning_content") or delta.get("reasoning")
                        if rc:
                            reasoning_parts.append(str(rc))
                        if delta.get("extra_content"):
                            msg_extra_content = dict(delta["extra_content"])
                        for tc_d in delta.get("tool_calls") or []:
                            idx = int(tc_d.get("index", len(tc_accum)))
                            cur = tc_accum.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc_d.get("id"):
                                cur["id"] = str(tc_d["id"])
                            if tc_d.get("extra_content"):
                                cur["extra_content"] = dict(tc_d["extra_content"])
                            fn_d = tc_d.get("function") or {}
                            if fn_d.get("name"):
                                cur["function"]["name"] += str(fn_d["name"])
                            if fn_d.get("arguments"):
                                cur["function"]["arguments"] += str(fn_d["arguments"])
                if "completion_tokens" not in usage_s and attempt < max_attempts - 1:
                    wait_s = _retry_wait_seconds(attempt)
                    time.sleep(wait_s)
                    retry_sleep_s += wait_s
                    continue
                msg_s: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(content_parts),
                }
                if reasoning_parts:
                    msg_s["reasoning_content"] = "".join(reasoning_parts)
                if msg_extra_content:
                    msg_s["extra_content"] = msg_extra_content
                if tc_accum:
                    msg_s["tool_calls"] = [tc_accum[k] for k in sorted(tc_accum)]
                data = {
                    "choices": [{"message": msg_s, "finish_reason": finish_reason_s}],
                    "usage": usage_s,
                }
                break
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    wait_s = _retry_wait_seconds(attempt)
                    time.sleep(wait_s)
                    retry_sleep_s += wait_s
                    continue
                raise
        if data is None:
            raise RuntimeError(f"OpenAI-compatible request failed after retries: {last_exc}")
        elapsed = max(0.0, (time.perf_counter() - t0) - retry_sleep_s)

        choice_obj = data["choices"][0]
        choice = choice_obj["message"]
        finish_reason = str(choice_obj.get("finish_reason") or "")
        content = choice.get("content") or ""
        thinking = choice.get("reasoning_content") or choice.get("reasoning") or ""
        thinking_blocks: list[dict[str, Any]] = []
        if choice.get("extra_content"):
            thinking_blocks.append({"type": "message_extra_content", "extra_content": dict(choice["extra_content"])})
        calls: list[ToolCall] = []
        for tc in choice.get("tool_calls") or []:
            fn = tc["function"]
            raw_args = fn.get("arguments", "{}")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed = {}
            tc_id = tc.get("id", "call")
            if tc.get("extra_content"):
                ec_copy = dict(tc["extra_content"])
                self._tool_extra_content[str(tc_id)] = ec_copy
                thinking_blocks.append({"type": "tool_extra_content", "tool_call_id": str(tc_id), "extra_content": ec_copy})
            calls.append(
                ToolCall(
                    id=tc_id,
                    name=fn["name"],
                    args=parsed if isinstance(parsed, dict) else {},
                )
            )

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_in = int(prompt_details.get("cached_tokens", 0) or 0)
        cache_create = int(prompt_details.get("cache_write_tokens", 0) or 0)
        if "completion_tokens" not in usage:
            raise ValueError("Backend omitted completion token usage required for budgeted runs")
        out_tok = int(usage["completion_tokens"])
        details = usage.get("completion_tokens_details") or {}
        think_tok = int(details.get("reasoning_tokens", 0) or 0)
        total_tok = int(usage.get("total_tokens", 0) or 0)
        if think_tok > 0:
            if total_tok > 0 and (in_tok + out_tok + think_tok == total_tok):
                # Thought-exclusive completion_tokens (e.g. Gemini compat reporting thoughts separately)
                visible_out = out_tok
            elif total_tok > 0 and (in_tok + out_tok == total_tok):
                # Thought-inclusive completion_tokens (OpenAI Chat Completions standard)
                visible_out = max(0, out_tok - think_tok)
            elif total_tok > 0:
                raise ValueError(
                    f"Inconsistent completion token usage: prompt={in_tok}, completion={out_tok}, "
                    f"reasoning={think_tok}, total={total_tok}"
                )
            else:
                visible_out = max(0, out_tok - think_tok)
        else:
            # Gemini's OpenAI-compatible endpoint reports visible completion_tokens separately from
            # thinking tokens, while total_tokens = prompt_tokens + completion_tokens + thinking_tokens.
            inferred_think = max(0, total_tok - in_tok - out_tok) if total_tok > 0 else 0
            think_tok = inferred_think
            visible_out = out_tok
        prompt_eval_s = (
            round(float(usage["prompt_eval_duration"]), 3)
            if usage.get("prompt_eval_duration") is not None
            else None
        )
        generation_s = (
            round(float(usage["generation_duration"]), 3)
            if usage.get("generation_duration") is not None
            else None
        )
        return LLMResponse(
            content=content,
            thinking=thinking,
            tool_calls=calls,
            input_tokens=in_tok,
            output_tokens=visible_out,
            thinking_tokens=think_tok,
            elapsed_s=round(elapsed, 3),
            cached_input_tokens=cached_in,
            cache_creation_input_tokens=cache_create,
            finish_reason=finish_reason,
            prompt_eval_s=prompt_eval_s,
            generation_s=generation_s,
            thinking_blocks=thinking_blocks,
            raw_usage=dict(usage),
            retry_sleep_s=round(retry_sleep_s, 3),
        )

    def restore_from_trace(self, trace_path: Path) -> int:
        if not trace_path.is_file():
            return 0
        restored = 0
        for raw_ln in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            try:
                ev = json.loads(ln)
            except ValueError:
                continue
            if ev.get("type") != "proxy_llm_turn":
                continue
            blocks = ev.get("thinking_blocks") or []
            if not isinstance(blocks, list) or not blocks:
                continue
            reasoning_items: list[dict[str, Any]] = []
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "tool_extra_content" and blk.get("tool_call_id") and isinstance(blk.get("extra_content"), dict):
                    self._tool_extra_content[str(blk["tool_call_id"])] = dict(blk["extra_content"])
                    restored += 1
                elif bt == "reasoning" and blk.get("encrypted_content"):
                    reasoning_items.append(dict(blk))
            if reasoning_items:
                tcs = ev.get("tool_calls") or []
                if tcs and isinstance(tcs[0], dict) and tcs[0].get("id"):
                    self._responses_reasoning_by_call_id[str(tcs[0]["id"])] = reasoning_items
                    restored += 1
                elif ev.get("assistant_text"):
                    self._responses_reasoning_by_text_hash[_text_fingerprint(str(ev["assistant_text"]))] = reasoning_items
                    restored += 1
        return restored

    def close(self) -> None:
        self._client.close()


class AnthropicBackend(LLMBackend):
    """Anthropic Messages API backend."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temp: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ):
        self.model = model
        self.base_url = (base_url or "https://api.anthropic.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.temp = temp
        self.extra_body = dict(extra_body or {})
        self.name = model.replace("/", "_")
        self._client = httpx.Client(timeout=1800.0)
        self._signed_thinking_by_tool_id: dict[str, list[dict[str, Any]]] = {}
        self._signed_thinking_by_text_hash: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _extract_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
            return "\n".join(p for p in parts if p)
        return str(content)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
    ) -> LLMResponse:
        system_parts: list[str] = []
        wire_msgs: list[dict[str, Any]] = []

        def _append_msg(role: str, blocks: list[dict[str, Any]]) -> None:
            if not blocks:
                return
            if wire_msgs and wire_msgs[-1]["role"] == role:
                wire_msgs[-1]["content"].extend(blocks)
            else:
                wire_msgs.append({"role": role, "content": list(blocks)})

        for m in messages:
            role = m["role"]
            if role in ("system", "developer"):
                txt = self._extract_text(m.get("content"))
                if txt:
                    system_parts.append(txt)
            elif role == "user":
                txt = self._extract_text(m.get("content"))
                _append_msg("user", [{"type": "text", "text": txt or " "}])
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                tcs = m.get("tool_calls") or []
                txt = self._extract_text(m.get("content"))
                if tcs:
                    first_id = str(tcs[0].get("id") or "")
                    if first_id in self._signed_thinking_by_tool_id:
                        blocks.extend(self._signed_thinking_by_tool_id[first_id])
                elif txt:
                    fp = _text_fingerprint(txt)
                    if fp in self._signed_thinking_by_text_hash:
                        blocks.extend(self._signed_thinking_by_text_hash[fp])
                if txt:
                    blocks.append({"type": "text", "text": txt})
                for tc in tcs:
                    fn = tc["function"]
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    if not isinstance(args, dict):
                        args = {}
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": args})
                if not blocks:
                    blocks.append({"type": "text", "text": " "})
                _append_msg("assistant", blocks)
            elif role == "tool":
                txt = self._extract_text(m.get("content"))
                _append_msg(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.get("tool_call_id", "call"),
                            "content": txt,
                        }
                    ],
                )

        # Prompt caching (1h TTL so >5-minute test/submit calls keep warm KV prefix)
        cache_ctrl = {"type": "ephemeral", "ttl": "1h"}
        for msg in reversed(wire_msgs):
            if msg["role"] == "user" and msg["content"]:
                msg["content"][-1] = {**msg["content"][-1], "cache_control": cache_ctrl}
                break

        anth_tools: list[dict[str, Any]] = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]
        if anth_tools:
            anth_tools[-1]["cache_control"] = cache_ctrl

        options = dict(self.extra_body)
        explicit_temp_none = "temperature" in options and options["temperature"] is None
        if explicit_temp_none:
            options.pop("temperature")
        eff_max = int(max_tokens) if (max_tokens is not None and max_tokens > 0) else 64000
        if "max_tokens" in options:
            eff_max = min(eff_max, int(options.pop("max_tokens")))
        payload: dict[str, Any] = {
            **options,
            "model": self.model,
            "max_tokens": eff_max,
            "messages": wire_msgs,
            "stream": True,
        }
        if self.temp is not None and not explicit_temp_none and "thinking" not in options:
            payload.setdefault("temperature", self.temp)
        if anth_tools:
            payload["tools"] = anth_tools
        if system_parts:
            payload["system"] = [
                {
                    "type": "text",
                    "text": "\n\n".join(system_parts),
                    "cache_control": cache_ctrl,
                }
            ]

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        t0 = time.perf_counter()
        assembled_blocks: list[dict[str, Any]] = []
        usage: dict[str, Any] = {}
        raw_stop = ""
        stripped_thinking_retry = False
        retry_sleep_s = 0.0
        max_attempts = _LOCAL_MAX_ATTEMPTS if _is_local_url(self.base_url) else _REMOTE_MAX_ATTEMPTS
        for attempt in range(max_attempts):
            blocks_by_idx: dict[int, dict[str, Any]] = {}
            json_bufs: dict[int, list[str]] = {}
            usage = {}
            raw_stop = ""
            saw_terminal = False
            stream_overloaded = False
            try:
                with self._client.stream("POST", f"{self.base_url}/messages", headers=headers, json=payload) as r:
                    if r.status_code in _TRANSIENT_HTTP_STATUS and attempt < max_attempts - 1:
                        r.read()
                        wait_s = _retry_wait_seconds(attempt, r.headers.get("retry-after"))
                        time.sleep(wait_s)
                        retry_sleep_s += wait_s
                        continue
                    if r.status_code == 400 and not stripped_thinking_retry:
                        err_body = r.read().decode("utf-8", errors="replace").lower()
                        if any(k in err_body for k in ("thinking", "signature", "redacted_thinking")):
                            stripped_thinking_retry = True
                            # Clear cached historical blocks so subsequent turns do not repeat the 400 loop
                            self._signed_thinking_by_tool_id.clear()
                            self._signed_thinking_by_text_hash.clear()
                            for msg in payload.get("messages") or []:
                                if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
                                    kept = [
                                        b
                                        for b in msg["content"]
                                        if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))
                                    ]
                                    msg["content"] = kept or [{"type": "text", "text": "(continued)"}]
                            continue
                        r.raise_for_status()
                    if r.status_code >= 400:
                        r.read()
                        r.raise_for_status()
                    for line in r.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw_ev = line[5:].strip()
                        if not raw_ev or raw_ev == "[DONE]":
                            continue
                        ev = json.loads(raw_ev)
                        et = ev.get("type")
                        if et == "message_start":
                            msg_u = (ev.get("message") or {}).get("usage") or {}
                            usage.update(msg_u)
                        elif et == "content_block_start":
                            idx = int(ev.get("index", len(blocks_by_idx)))
                            blk = dict(ev.get("content_block") or {})
                            blocks_by_idx[idx] = blk
                            if blk.get("type") == "tool_use":
                                json_bufs[idx] = []
                        elif et == "content_block_delta":
                            idx = int(ev.get("index", 0))
                            blk = blocks_by_idx.get(idx)
                            delta = ev.get("delta") or {}
                            dt = delta.get("type")
                            if blk is not None:
                                if dt == "text_delta":
                                    blk["text"] = str(blk.get("text") or "") + str(delta.get("text") or "")
                                elif dt == "thinking_delta":
                                    blk["thinking"] = str(blk.get("thinking") or "") + str(delta.get("thinking") or "")
                                elif dt == "signature_delta":
                                    blk["signature"] = str(blk.get("signature") or "") + str(delta.get("signature") or "")
                                elif dt == "input_json_delta":
                                    json_bufs.setdefault(idx, []).append(str(delta.get("partial_json") or ""))
                        elif et == "content_block_stop":
                            idx = int(ev.get("index", 0))
                            blk = blocks_by_idx.get(idx)
                            if blk is not None and blk.get("type") == "tool_use":
                                raw_json = "".join(json_bufs.get(idx) or []).strip()
                                if raw_json:
                                    try:
                                        blk["input"] = json.loads(raw_json)
                                    except json.JSONDecodeError:
                                        blk["input"] = {}
                        elif et == "message_delta":
                            delta = ev.get("delta") or {}
                            if delta.get("stop_reason"):
                                raw_stop = str(delta["stop_reason"])
                                saw_terminal = True
                            ev_u = ev.get("usage") or {}
                            for uk, uv in ev_u.items():
                                if uv is not None:
                                    usage[uk] = uv
                        elif et == "message_stop":
                            saw_terminal = True
                        elif et == "error":
                            err_obj = ev.get("error") or {}
                            if err_obj.get("type") in ("overloaded_error", "rate_limit_error") and attempt < max_attempts - 1:
                                stream_overloaded = True
                                break
                            raise RuntimeError(f"Anthropic stream error: {ev}")
            except httpx.TransportError:
                if attempt < max_attempts - 1:
                    wait_s = min(2.0 ** (attempt + 1), 120.0)
                    time.sleep(wait_s)
                    retry_sleep_s += wait_s
                    continue
                raise
            if stream_overloaded:
                wait_s = min(2.0 ** (attempt + 1), 120.0)
                time.sleep(wait_s)
                retry_sleep_s += wait_s
                continue
            if not saw_terminal or not raw_stop:
                raise RuntimeError("Anthropic SSE stream ended prematurely without terminal message_delta/stop_reason")
            assembled_blocks = [blocks_by_idx[i] for i in sorted(blocks_by_idx)]
            break
        elapsed = max(0.0, (time.perf_counter() - t0) - retry_sleep_s)

        text_parts: list[str] = []
        think_parts: list[str] = []
        thinking_blocks: list[dict[str, Any]] = []
        calls: list[ToolCall] = []
        for blk in assembled_blocks:
            bt = blk.get("type")
            if bt == "text":
                text_parts.append(blk.get("text", ""))
            elif bt == "thinking":
                think_parts.append(blk.get("thinking", ""))
                thinking_blocks.append(dict(blk))
            elif bt == "redacted_thinking":
                thinking_blocks.append(dict(blk))
            elif bt == "tool_use":
                calls.append(ToolCall(id=blk["id"], name=blk["name"], args=blk.get("input") or {}))
        joined_text = "\n".join(text_parts)
        if thinking_blocks:
            if calls:
                self._signed_thinking_by_tool_id[calls[0].id] = thinking_blocks
            elif joined_text:
                self._signed_thinking_by_text_hash[_text_fingerprint(joined_text)] = thinking_blocks

        if "output_tokens" not in usage:
            raise ValueError("Backend omitted output token usage required for budgeted runs")
        cached_in = int(usage.get("cache_read_input_tokens", 0) or 0)
        cache_create = int(usage.get("cache_creation_input_tokens", 0) or 0)
        total_out = int(usage["output_tokens"])
        out_details = usage.get("output_tokens_details") or {}
        think_tok = int(out_details.get("thinking_tokens", 0) or 0)
        visible_out = max(0, total_out - think_tok)
        stop_map = {
            "end_turn": "stop",
            "max_tokens": "length",
            "tool_use": "tool_calls",
            "stop_sequence": "stop",
            "refusal": "content_filter",
            "pause_turn": "stop",
        }
        return LLMResponse(
            content=joined_text,
            thinking="\n".join(think_parts),
            tool_calls=calls,
            input_tokens=int(usage.get("input_tokens", 0) or 0) + cached_in + cache_create,
            output_tokens=visible_out,
            thinking_tokens=think_tok,
            elapsed_s=round(elapsed, 3),
            cached_input_tokens=cached_in,
            cache_creation_input_tokens=cache_create,
            finish_reason=stop_map.get(raw_stop, raw_stop),
            thinking_blocks=thinking_blocks,
            raw_usage=dict(usage),
            retry_sleep_s=round(retry_sleep_s, 3),
            thinking_stripped=stripped_thinking_retry,
        )

    def restore_from_trace(self, trace_path: Path) -> int:
        if not trace_path.is_file():
            return 0
        restored = 0
        for raw_ln in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            try:
                ev = json.loads(ln)
            except ValueError:
                continue
            if ev.get("type") != "proxy_llm_turn":
                continue
            blocks = ev.get("thinking_blocks") or []
            if not isinstance(blocks, list) or not blocks:
                continue
            signed = [dict(b) for b in blocks if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking")]
            if not signed:
                continue
            tcs = ev.get("tool_calls") or []
            if tcs and isinstance(tcs[0], dict) and tcs[0].get("id"):
                self._signed_thinking_by_tool_id[str(tcs[0]["id"])] = signed
                restored += 1
            elif ev.get("assistant_text"):
                self._signed_thinking_by_text_hash[_text_fingerprint(str(ev["assistant_text"]))] = signed
                restored += 1
        return restored

    def close(self) -> None:
        self._client.close()


def make_openai_backend(
    model: str,
    *,
    temp: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> LLMBackend:
    if "@" in model:
        m, url = model.split("@", 1)
        return OpenAIBackend(m, base_url=url, api_key=api_key, temp=temp, extra_body=extra_body)
    return OpenAIBackend(model, base_url=base_url, api_key=api_key, temp=temp, extra_body=extra_body)


def make_anthropic_backend(
    model: str,
    *,
    temp: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> LLMBackend:
    return AnthropicBackend(model, base_url=base_url, api_key=api_key, temp=temp, extra_body=extra_body)


def make_gemini_backend(
    model: str,
    *,
    temp: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> LLMBackend:
    return OpenAIBackend(
        model,
        base_url=base_url or os.environ.get("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
        temp=temp,
        extra_body=extra_body,
        fallback_openai_env=False,
    )


_BACKENDS: dict[str, Any] = {
    "openai": make_openai_backend,
    "anthropic": make_anthropic_backend,
    "gemini": make_gemini_backend,
}


def make_backend(
    model_spec: str,
    *,
    temp: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> LLMBackend:
    """Resolve provider/model specs:
      - openai:<model>[@<base_url>]
      - anthropic:<model>
      - gemini:<model>
      - <model> (defaults to OpenAI-compatible using base_url / OPENAI_BASE_URL)
    """
    if ":" in model_spec:
        provider, rest = model_spec.split(":", 1)
        factory = _BACKENDS.get(provider)
        if factory is not None:
            return factory(rest, temp=temp, base_url=base_url, api_key=api_key, extra_body=extra_body)
    if "@" in model_spec and "http" in model_spec:
        m, url = model_spec.split("@", 1)
        return OpenAIBackend(m, base_url=url, api_key=api_key, temp=temp, extra_body=extra_body)
    return OpenAIBackend(model_spec, base_url=base_url, api_key=api_key, temp=temp, extra_body=extra_body)
