"""Unified host-side MeteringProxy + 3-action HTTP bridge for all Joseki harnesses.

Routes:
  - GET  /v1/models              -> advertises the active model alias
  - POST /v1/chat/completions    -> meters LLM turns, flushes trace.jsonl + run.json incrementally,
                                    tracks consecutive no-edit turns on train.py, and stops rollout
                                    once submitted or max_no_edit_turns is reached
  - POST /v1/joseki/test         -> executes train.py under remaining compute_budget
  - POST /v1/joseki/submit       -> grades train.py under train_budget; ends rollout on pass
  - GET  /v1/joseki/state        -> returns rollout state for harness plugins
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .backends import LLMBackend
from .ledger import RunLedger
from .proxy_bridge import MAX_BODY


def _sha256_file_opt(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MeteringProxy:
    """Single authenticated HTTP server shared by LLM traffic and Joseki's 3-action runtime."""

    def __init__(
        self,
        backend: LLMBackend,
        ledger: RunLedger,
        workspace: Path,
        trace_path: Path,
        *,
        on_test: Callable[[dict[str, Any]], dict[str, Any]],
        on_submit: Callable[[dict[str, Any]], dict[str, Any]],
        on_turn_flush: Callable[[], None] | None = None,
        model_alias: str | None = None,
        default_max_tokens: int | None = None,
    ):
        self.backend = backend
        self.ledger = ledger
        self.workspace = workspace.resolve()
        self.trace_path = trace_path
        self.on_test = on_test
        self.on_submit = on_submit
        self.on_turn_flush = on_turn_flush
        self.model_alias = model_alias or backend.name
        self.default_max_tokens = int(default_max_tokens) if (default_max_tokens and default_max_tokens > 0) else None

        self.port = 0
        self.api_key = secrets.token_urlsafe(32)
        self.failed = False
        self.submitted = False
        self.stop_reason: str | None = None
        self._started_at = time.monotonic()
        self._last_train_sha = _sha256_file_opt(self.workspace / "train.py")
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def _current_limit_reason(self) -> str | None:
        active_wall = max(0.0, (time.monotonic() - self._started_at) - self.ledger.provider_retry_sleep_seconds)
        return self.ledger.limit_reached(active_wall)

    @property
    def should_stop(self) -> bool:
        return self.submitted or self.failed or (self._current_limit_reason() is not None)

    def _log(self, ev: dict[str, Any]) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **ev}) + "\n")

    def _update_no_edit_counter(self) -> bool:
        """Compare train.py SHA-256 since previous turn; return True if edited."""
        cur = _sha256_file_opt(self.workspace / "train.py")
        if cur != self._last_train_sha:
            self._last_train_sha = cur
            self.ledger.no_edit_turns = 0
            return True
        if self.ledger.turns > 0:
            self.ledger.no_edit_turns += 1
        return False

    def state_payload(self) -> dict[str, Any]:
        return {
            "submitted": self.submitted,
            "failed": self.failed,
            "should_stop": self.should_stop,
            "stop_reason": self.stop_reason,
            "no_edit_turns": self.ledger.no_edit_turns,
            "max_no_edit_turns": self.ledger.max_no_edit_turns,
            "turns": self.ledger.turns,
            "compute_used": {
                "flops": self.ledger.compute_flops_used,
                "env_steps": self.ledger.compute_env_steps_used,
            },
            "compute_budget": self.ledger.compute_budget.to_dict(),
            "compute_exhausted": self.ledger.compute_exhausted,
        }

    def start(self) -> None:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: ARG002
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any] | None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length == 0:
                        return {}
                    if not 0 < length <= MAX_BODY:
                        self._send_json(413, {"error": {"message": "Invalid request size"}})
                        return None
                    req = json.loads(self.rfile.read(length))
                    if not isinstance(req, dict):
                        raise ValueError
                    return req
                except (ValueError, UnicodeError):
                    self._send_json(400, {"error": {"message": "Invalid JSON request"}})
                    return None

            def authorized(self) -> bool:
                actual = self.headers.get("Authorization", "").encode()
                if hmac.compare_digest(actual, f"Bearer {proxy.api_key}".encode()):
                    return True
                self._send_json(401, {"error": {"message": "Invalid proxy credential"}})
                return False

            def do_GET(self) -> None:
                if not self.authorized():
                    return
                path = self.path.rstrip("/")
                if path in ("/v1/models", "/models"):
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": proxy.model_alias, "object": "model"}]},
                    )
                elif path in ("/v1/joseki/state", "/joseki/state"):
                    with proxy._lock:
                        self._send_json(200, proxy.state_payload())
                else:
                    self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

            def do_POST(self) -> None:
                if not self.authorized():
                    return
                path = self.path.rstrip("/")

                if path in ("/v1/joseki/test", "/joseki/test"):
                    req = self._read_json()
                    if req is None:
                        return
                    with proxy._lock:
                        if proxy.submitted:
                            self._send_json(200, {"ok": False, "output": "Rollout already submitted."})
                            return
                        lim = proxy._current_limit_reason()
                        if lim:
                            proxy.stop_reason = lim
                            self._send_json(200, {"ok": False, "output": f"Rollout stopped: {lim} reached."})
                            return
                        result = proxy.on_test(req)
                        out_txt = str(result.get("output") or "")
                        proxy._log(
                            {
                                "type": "action_test",
                                "turn": proxy.ledger.turns,
                                "ok": bool(result.get("ok")),
                                "flops_used": proxy.ledger.compute_flops_used,
                                "env_steps_used": proxy.ledger.compute_env_steps_used,
                                "output_tail": out_txt[-1000:],
                            }
                        )
                        if proxy.on_turn_flush:
                            proxy.on_turn_flush()
                    self._send_json(200, result)
                    return

                if path in ("/v1/joseki/submit", "/joseki/submit"):
                    req = self._read_json()
                    if req is None:
                        return
                    with proxy._lock:
                        if proxy.submitted:
                            self._send_json(200, {"passed": True, "message": "Rollout already submitted."})
                            return
                        # Allow an already-admitted final turn to complete its pending `submit` call;
                        # only enforce max_submit_attempts here (LLM limits block the *next* LLM turn).
                        if (
                            proxy.ledger.max_submit_attempts > 0
                            and proxy.ledger.submit_attempts >= proxy.ledger.max_submit_attempts
                        ):
                            proxy.stop_reason = "max_submit_attempts"
                            self._send_json(
                                200,
                                {"passed": False, "message": "Rollout stopped: max_submit_attempts reached."},
                            )
                            return
                        result = proxy.on_submit(req)
                        if result.get("passed"):
                            proxy.submitted = True
                            proxy.stop_reason = "submitted"
                        proxy._log(
                            {
                                "type": "action_submit",
                                "turn": proxy.ledger.turns,
                                "passed": bool(result.get("passed")),
                                "message": str(result.get("message") or "")[-1000:],
                            }
                        )
                        if proxy.on_turn_flush:
                            proxy.on_turn_flush()
                    self._send_json(200, result)
                    return

                if path not in ("/v1/chat/completions", "/chat/completions"):
                    self._send_json(404, {"error": {"message": f"Unsupported endpoint: {self.path}"}})
                    return

                req = self._read_json()
                if req is None:
                    return

                with proxy._lock:
                    if proxy.submitted:
                        self._send_json(
                            429,
                            {"error": {"message": "Submission passed; rollout complete.", "type": "rollout_complete"}},
                        )
                        return
                    if proxy.failed:
                        self._send_json(502, {"error": {"message": "Backend metering failed"}})
                        return
                    proxy._update_no_edit_counter()
                    lim = proxy._current_limit_reason()
                    if lim:
                        proxy.stop_reason = lim
                        self._send_json(
                            429,
                            {
                                "error": {
                                    "message": f"Stopped: rollout limit reached ({lim}).",
                                    "type": lim,
                                }
                            },
                        )
                        return

                    messages = req.get("messages") or []
                    norm_msgs = []
                    for m in messages:
                        mc = dict(m)
                        if mc.get("tool_calls"):
                            fixed = []
                            for tc in mc["tool_calls"]:
                                fn = dict(tc.get("function") or {})
                                a = fn.get("arguments", {})
                                if isinstance(a, str):
                                    try:
                                        a = json.loads(a)
                                    except json.JSONDecodeError:
                                        a = {}
                                fn["arguments"] = a
                                fixed.append({"id": tc.get("id", "call"), "type": "function", "function": fn})
                            mc["tool_calls"] = fixed
                        norm_msgs.append(mc)

                    tools = req.get("tools") or []
                    req_max: int | None = proxy.default_max_tokens
                    if proxy.ledger.max_billed_tokens > 0:
                        rem_tok = max(1, proxy.ledger.max_billed_tokens - proxy.ledger.billed_agent_tokens)
                        req_max = min(req_max, rem_tok) if req_max else rem_tok
                    want_stream = bool(req.get("stream", False))

                    try:
                        resp = proxy.backend.chat(norm_msgs, tools, max_tokens=req_max)
                    except Exception as exc:  # noqa: BLE001
                        proxy.failed = True
                        proxy.stop_reason = "backend_failed"
                        proxy._log(
                            {
                                "type": "backend_error",
                                "turn": proxy.ledger.turns + 1,
                                "error_type": type(exc).__name__,
                                "error": str(exc)[:1000],
                            }
                        )
                        if proxy.on_turn_flush:
                            proxy.on_turn_flush()
                        self._send_json(502, {"error": {"message": f"Backend request failed: {type(exc).__name__}"}})
                        return

                    in_tok = int(resp.input_tokens or 0)
                    cached_tok = int(resp.cached_input_tokens or 0)
                    cache_create_tok = int(resp.cache_creation_input_tokens or 0)
                    out_tok = int(resp.output_tokens or 0)
                    think_tok = int(resp.thinking_tokens or 0)
                    el_s = float(resp.elapsed_s or 0.0)
                    pe_s = float(resp.prompt_eval_s or 0.0)
                    gen_s = float(resp.generation_s or 0.0)
                    retry_sleep_s = float(resp.retry_sleep_s or 0.0)

                    proxy.ledger.record_llm(
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        thinking_tokens=think_tok,
                        elapsed_s=el_s,
                        cached_input_tokens=cached_tok,
                        cache_creation_input_tokens=cache_create_tok,
                        finish_reason=resp.finish_reason,
                        prompt_eval_s=pe_s,
                        generation_s=gen_s,
                        retry_sleep_s=retry_sleep_s,
                        thinking_stripped=bool(resp.thinking_stripped),
                    )
                    uncached_in = max(0, in_tok - cached_tok - cache_create_tok)
                    billed_turn = out_tok + think_tok
                    turn_tps = round(billed_turn / el_s, 2) if el_s > 0 else 0.0
                    proxy_ev: dict[str, Any] = {
                        "type": "proxy_llm_turn",
                        "turn": proxy.ledger.turns,
                        "input_tokens": in_tok,
                        "cached_input_tokens": cached_tok,
                        "cache_creation_input_tokens": cache_create_tok,
                        "uncached_input_tokens": uncached_in,
                        "output_tokens": out_tok,
                        "thinking_tokens": think_tok,
                        "finish_reason": resp.finish_reason,
                        "elapsed_s": el_s,
                        "prompt_eval_s": pe_s,
                        "generation_s": gen_s,
                        "retry_sleep_s": retry_sleep_s,
                        "turn_tps": turn_tps,
                        "no_edit_turns": proxy.ledger.no_edit_turns,
                        "assistant_text": (resp.content or "")[:2000],
                        "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in resp.tool_calls],
                    }
                    if resp.raw_usage:
                        proxy_ev["raw_usage"] = resp.raw_usage
                    if resp.thinking_stripped:
                        proxy_ev["thinking_stripped"] = True
                    if resp.thinking_blocks:
                        proxy_ev["thinking_blocks"] = resp.thinking_blocks
                    proxy._log(proxy_ev)
                    if proxy.on_turn_flush:
                        proxy.on_turn_flush()

                wire_tcs = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                    for c in resp.tool_calls
                ]
                finish = "tool_calls" if wire_tcs else (resp.finish_reason or "stop")
                usage = {
                    "prompt_tokens": resp.input_tokens,
                    "completion_tokens": resp.output_tokens + resp.thinking_tokens,
                    "total_tokens": resp.input_tokens + resp.output_tokens + resp.thinking_tokens,
                    "prompt_tokens_details": {"cached_tokens": resp.cached_input_tokens},
                    "completion_tokens_details": {"reasoning_tokens": resp.thinking_tokens},
                }

                if not want_stream:
                    msg: dict[str, Any] = {"role": "assistant", "content": resp.content or None}
                    if resp.thinking:
                        msg["reasoning_content"] = resp.thinking
                    if wire_tcs:
                        msg["tool_calls"] = wire_tcs
                    self._send_json(
                        200,
                        {
                            "id": f"chatcmpl-joseki-{proxy.ledger.turns}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": proxy.model_alias,
                            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                            "usage": usage,
                        },
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                cid = f"chatcmpl-joseki-{proxy.ledger.turns}"
                created = int(time.time())

                def emit(delta: dict[str, Any], finish_reason: str | None = None, inc_usage: bool = False) -> None:
                    chunk: dict[str, Any] = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": proxy.model_alias,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                    }
                    if inc_usage:
                        chunk["usage"] = usage
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()

                if resp.thinking:
                    emit({"role": "assistant", "reasoning_content": resp.thinking})
                if resp.content:
                    emit({"role": "assistant", "content": resp.content})
                if wire_tcs:
                    emit({"role": "assistant", "tool_calls": [{"index": i, **tc} for i, tc in enumerate(wire_tcs)]})
                emit({}, finish_reason=finish, inc_usage=True)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
