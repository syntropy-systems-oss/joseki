"""Offline regression suite for Joseki v0.3.1 P0 confounding-variable fixes ($0 API spend)."""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import chess
import httpx
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from joseki.actions import ActionRunner
from joseki.config import ComputeBudget, GameConfig, load_config
from joseki.core.backends import AnthropicBackend, LLMBackend, LLMResponse, OpenAIBackend, ToolCall
from joseki.core.contracts import validate_onnx
from joseki.core.ledger import RunLedger
from joseki.core.proxy import MeteringProxy
from joseki.env_factory import minimal_prompt
from joseki.harnesses import get_harness
from joseki.tasks import get_task
from joseki.tasks.chess.mcts import score_chess_board
from joseki.tasks.go.board import GoBoard
from joseki.tasks.go.mcts import GoMCTSEngine, RandomGoEvaluator


class _MockStreamResp:
    def __init__(self, status_code: int, lines: list[str], body: bytes = b"", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._lines = lines
        self._body = body
        self.headers = headers or {}

    def __enter__(self) -> "_MockStreamResp":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._body

    def iter_lines(self):
        yield from self._lines

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=httpx.Request("POST", "https://example.test"), response=httpx.Response(self.status_code))


def test_openai_responses_no_reasoning_double_count_and_text_persistence() -> None:
    """Replays OpenAI's documented 75 in / 1186 out / 1024 reasoning / 1261 total fixture."""
    backend = OpenAIBackend("gpt-5.6-sol", base_url="https://api.openai.com/v1", api_key="sk-test")
    captured_payloads: list[dict[str, Any]] = []

    def fake_stream(method: str, url: str, headers: Any = None, json: Any = None, timeout: Any = None):
        captured_payloads.append(json)
        completed = {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC_BLOB_1"},
                    {"type": "message", "content": [{"type": "output_text", "text": "hello terminus"}]},
                ],
                "usage": {
                    "input_tokens": 75,
                    "input_tokens_details": {"cached_tokens": 25},
                    "output_tokens": 1186,
                    "output_tokens_details": {"reasoning_tokens": 1024},
                    "total_tokens": 1261,
                },
            },
        }
        return _MockStreamResp(200, [f"data: {json_module.dumps(completed)}"])

    import json as json_module

    backend._client.stream = fake_stream  # type: ignore[method-assign]
    r1 = backend.chat([{"role": "user", "content": "hi"}], [], max_tokens=2048)
    assert r1.input_tokens == 75
    assert r1.cached_input_tokens == 25
    assert r1.output_tokens == 162
    assert r1.thinking_tokens == 1024
    assert r1.output_tokens + r1.thinking_tokens == 1186
    assert r1.input_tokens + r1.output_tokens + r1.thinking_tokens == 1261

    # Turn 2 with text-only history must re-attach encrypted reasoning for terminus-2
    backend.chat(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello terminus"},
            {"role": "user", "content": "next"},
        ],
        [],
        max_tokens=2048,
    )
    turn2_input = captured_payloads[1]["input"]
    assert any(item.get("type") == "reasoning" and item.get("encrypted_content") == "ENC_BLOB_1" for item in turn2_input)
    backend.close()


def test_openai_responses_rejects_missing_usage() -> None:
    backend = OpenAIBackend("gpt-5.6-sol", base_url="https://api.openai.com/v1", api_key="sk-test")

    def fake_stream(*args: Any, **kwargs: Any):
        ev = {"type": "response.completed", "response": {"status": "completed", "output": []}}
        return _MockStreamResp(200, [f"data: {json.dumps(ev)}"])

    backend._client.stream = fake_stream  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="output_tokens"):
        backend.chat([{"role": "user", "content": "hi"}], [], max_tokens=512)
    backend.close()


def test_chat_completions_thought_inclusive_vs_exclusive_and_inconsistent() -> None:
    backend = OpenAIBackend("gemini-4-neon", base_url="https://generativelanguage.googleapis.com/v1beta/openai", api_key="gk-test")

    def run_with_usage(usage: dict[str, Any]) -> LLMResponse:
        chunk = {
            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": usage,
        }
        backend._client.stream = lambda *a, **kw: _MockStreamResp(200, [f"data: {json.dumps(chunk)}", "data: [DONE]"])  # type: ignore[method-assign]
        return backend.chat([{"role": "user", "content": "hi"}], [], max_tokens=512)

    # Thought-exclusive (Gemini compat reporting completion separately from reasoning)
    r_exc = run_with_usage(
        {"prompt_tokens": 100, "completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 150}
    )
    assert (r_exc.input_tokens, r_exc.output_tokens, r_exc.thinking_tokens) == (100, 30, 20)

    # Thought-inclusive (standard OpenAI chat completions)
    r_inc = run_with_usage(
        {"prompt_tokens": 100, "completion_tokens": 50, "completion_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 150}
    )
    assert (r_inc.input_tokens, r_inc.output_tokens, r_inc.thinking_tokens) == (100, 30, 20)

    # Inconsistent total raises ValueError
    with pytest.raises(ValueError, match="Inconsistent"):
        run_with_usage(
            {"prompt_tokens": 100, "completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 999}
        )
    backend.close()


def test_anthropic_rejects_partial_stream_and_clears_thinking_on_400_strip() -> None:
    backend = AnthropicBackend("claude-fable-5-2", api_key="ak-test")

    # 1. Partial stream ending right after message_start must raise, not accept output_tokens=1
    partial_lines = [
        f"data: {json.dumps({'type': 'message_start', 'message': {'usage': {'input_tokens': 50, 'output_tokens': 1}}})}"
    ]
    backend._client.stream = lambda *a, **kw: _MockStreamResp(200, partial_lines)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="prematurely"):
        backend.chat([{"role": "user", "content": "hi"}], [], max_tokens=512)

    # 2. Thinking-block 400 strip clears cache once and marks thinking_stripped=True
    backend._signed_thinking_by_tool_id["tc_1"] = [{"type": "thinking", "thinking": "abc", "signature": "sig"}]
    calls = {"n": 0}

    def fake_400_then_ok(*args: Any, **kwargs: Any):
        calls["n"] += 1
        if calls["n"] == 1:
            return _MockStreamResp(400, [], body=b'{"error":{"message":"invalid thinking signature"}}')
        ok_lines = [
            f"data: {json.dumps({'type': 'message_start', 'message': {'usage': {'input_tokens': 20, 'cache_creation_input_tokens': 100, 'cache_read_input_tokens': 500, 'output_tokens': 1}}})}",
            f"data: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}",
            f"data: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'done'}})}",
            f"data: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 42}})}",
            f"data: {json.dumps({'type': 'message_stop'})}",
        ]
        return _MockStreamResp(200, ok_lines)

    backend._client.stream = fake_400_then_ok  # type: ignore[method-assign]
    resp = backend.chat(
        [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1", "tool_calls": [{"id": "tc_1", "type": "function", "function": {"name": "test", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "tc_1", "content": "ok"},
        ],
        [],
        max_tokens=512,
    )
    assert resp.thinking_stripped is True
    assert backend._signed_thinking_by_tool_id == {}
    assert resp.cache_creation_input_tokens == 100
    assert resp.cached_input_tokens == 500
    assert resp.input_tokens == 620
    assert resp.output_tokens == 42
    backend.close()


def test_proxy_allows_final_turn_submit_and_clamps_max_tokens(tmp_path: Path) -> None:
    seen_max: list[int | None] = []

    class _StubBackend(LLMBackend):
        name = "stub"

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, max_tokens: int | None = None) -> LLMResponse:
            seen_max.append(max_tokens)
            return LLMResponse(
                content="submitting",
                thinking="",
                tool_calls=[ToolCall(id="c1", name="submit", args={})],
                input_tokens=100,
                output_tokens=100,
                thinking_tokens=0,
                elapsed_s=0.1,
                finish_reason="tool_calls",
            )

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "train.py").write_text("x = 1\n")
    ledger = RunLedger(
        compute_budget=ComputeBudget(1000, 100),
        train_budget=ComputeBudget(500, 50),
        max_turns=1,
        max_billed_tokens=100,
        max_submit_attempts=2,
    )
    submitted_flag = {"called": False}

    def on_submit(_req: dict[str, Any]) -> dict[str, Any]:
        submitted_flag["called"] = True
        ledger.submit_attempts += 1
        return {"passed": True, "message": "ok"}

    proxy = MeteringProxy(
        _StubBackend(),
        ledger,
        ws,
        tmp_path / "trace.jsonl",
        on_test=lambda _r: {"ok": True, "output": "ok"},
        on_submit=on_submit,
        default_max_tokens=4096,
    )
    proxy.start()
    try:
        headers = {"Authorization": f"Bearer {proxy.api_key}", "Content-Type": "application/json"}
        # Turn 1 exhausts max_turns=1 and max_billed_tokens=100; max_tokens must be clamped to 100
        req1 = urllib.request.Request(
            f"{proxy.base_url}/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "go"}]}).encode(),
            headers=headers,
        )
        with urllib.request.urlopen(req1) as r:
            assert r.status == 200
        assert seen_max == [100]
        assert ledger.limit_reached(0.0) == "max_turns"

        # Pending submit from that admitted final turn must still succeed!
        req_sub = urllib.request.Request(
            f"{proxy.base_url}/joseki/submit",
            data=b"{}",
            headers=headers,
        )
        with urllib.request.urlopen(req_sub) as r:
            body = json.loads(r.read().decode())
            assert body["passed"] is True
        assert submitted_flag["called"] is True
        assert proxy.submitted is True
    finally:
        proxy.stop()


def test_action_runner_debits_timeout_and_blocks_grading_seeds(tmp_path: Path) -> None:
    cfg = load_config()
    game_cfg = cfg.get_game("poker")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "train.py").write_text("print('hi')\n")
    ledger = RunLedger(compute_budget=game_cfg.compute_budget, train_budget=game_cfg.train_budget)
    runner = ActionRunner(
        game_cfg=game_cfg,
        run_dir=tmp_path / "run",
        workspace=ws,
        env_dir=tmp_path / "env",
        ledger=ledger,
        starter_sha256="other",
        sandbox="host",
    )

    # 1. Private grading seeds must be rejected by handle_test
    res_seed = runner.handle_test({"seed": 201})
    assert res_seed["ok"] is False
    assert "reserved for private grading" in res_seed["output"]

    # 2. Timed-out test (rc=124, empty report) must debit full call_budget
    runner._run_metered_script = lambda *a, **kw: (124, "TimeoutExpired", {})  # type: ignore[method-assign]
    res_to = runner.handle_test({"seed": 0})
    assert res_to["ok"] is False
    assert ledger.compute_flops_used == game_cfg.train_budget.flops
    assert ledger.compute_env_steps_used == game_cfg.train_budget.env_steps


def test_go_and_chess_rule_parity() -> None:
    # Go board default and MCTS both enforce 150-ply cap on 9x9
    b = GoBoard(size=9)
    b.ply = 135
    assert b.is_game_over() is False
    b.ply = 150
    assert b.is_game_over() is True
    eng = GoMCTSEngine(RandomGoEvaluator(), sims=2)
    assert eng.max_plies == 150

    # Chess adjudication uses N=3.0 / B=3.0 (so 2B vs 2N + 1P -> 6.0 vs 7.0 -> diff -1.0, draw)
    # and 1R + 1N vs 1B (8.0 vs 3.0 -> diff +5.0 -> White win!)
    board = chess.Board("4k3/8/8/8/8/8/8/R3K1N1 w - - 0 1")
    board.set_piece_at(chess.H8, chess.Piece(chess.BISHOP, chess.BLACK))
    res, score, term = score_chess_board(board, plies_played=160, max_plies=160)
    assert (res, score, term) == ("1-0", 1.0, "adjudicated_material")

    # 1R + 1B vs 1N (8.0 vs 3.0 -> diff +5.0 -> White win; previously 8.3 vs 3.1 = 5.2)
    # 1Q + 1B vs 1Q + 1N + 1P (12.0 vs 13.0 -> draw, check exact N=3/B=3: 2B vs 2N = 0.0)
    board2 = chess.Board("4k3/8/8/8/8/8/8/B3K1B1 w - - 0 1")
    board2.set_piece_at(chess.A8, chess.Piece(chess.KNIGHT, chess.BLACK))
    board2.set_piece_at(chess.H8, chess.Piece(chess.KNIGHT, chess.BLACK))
    res2, score2, term2 = score_chess_board(board2, plies_played=160, max_plies=160)
    assert (res2, score2, term2) == ("1/2-1/2", 0.5, "max_plies")


def test_contracts_float64_stats_no_infinity_on_saturated_logits(tmp_path: Path) -> None:
    task = get_task("poker")
    contract = task.contract()
    # Build tiny ONNX graph that outputs huge finite float32 logits (4e19) which overflow float32 np.std
    x = helper.make_tensor_value_info("state", TensorProto.FLOAT, ["batch", 117])
    y_pol = helper.make_tensor_value_info("action_logits", TensorProto.FLOAT, ["batch", 7])
    y_val = helper.make_tensor_value_info("value", TensorProto.FLOAT, ["batch", 1])

    w_pol = helper.make_tensor("w_pol", TensorProto.FLOAT, [117, 7], np.full((117, 7), 1e18, dtype=np.float32).flatten().tolist())
    w_val = helper.make_tensor("w_val", TensorProto.FLOAT, [117, 1], np.zeros((117, 1), dtype=np.float32).flatten().tolist())
    n1 = helper.make_node("MatMul", ["state", "w_pol"], ["action_logits"])
    n2 = helper.make_node("MatMul", ["state", "w_val"], ["value"])
    graph = helper.make_graph([n1, n2], "sat_test", [x], [y_pol, y_val], [w_pol, w_val])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    p = tmp_path / "model.onnx"
    onnx.save(model, str(p))

    res = validate_onnx(p, contract)
    assert res.valid is True, res.errors
    # Must serialize cleanly under strict JSON (allow_nan=False)
    serialized = json.dumps(res.to_dict(), allow_nan=False)
    assert "Infinity" not in serialized


def test_harnesses_share_continuation_loop_and_config_is_equalized(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg.max_billed_tokens == 250000
    for name in ("claude-fable-5-2-high", "gpt-5.6-sol-high", "gemini-4-neon-high"):
        mc = cfg.get_model(name)
        assert mc.context_window == 200000
        assert mc.turn_max_tokens == 32768
        assert mc.paranoid is True

    prompt = minimal_prompt(cfg.get_game("go"), cfg=cfg)
    assert "max_billed_tokens=250,000" in prompt
    assert "shadow simulators" in prompt
    assert "150-ply" in prompt

    for hname in ("pi", "prime-agent", "terminus-2"):
        h = get_harness(hname)
        spec = h.prepare(
            runtime_dir=tmp_path / hname,
            workspace_mount="/workspace",
            model_alias="test-model",
            base_url="http://127.0.0.1:9999/v1",
            api_key="k",
            context_window=200000,
            turn_max_tokens=32768,
            prompt=prompt,
        )
        assert "while ! " in spec.command
        assert "/joseki/state" in spec.command


def test_flop_runner_static_guards_block_bypass_canaries(tmp_path: Path) -> None:
    import subprocess
    import sys

    for name, src in (
        ("suppress_canary.py", "from joseki_env import _suppress_hooks\n"),
        ("env_budget_canary.py", "import env_budget as eb\nc = eb.get_active_env_counter()\nc.hard_limit = None\n"),
    ):
        script = tmp_path / name
        script.write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "joseki.core.flop_runner",
                "--script",
                str(script),
                "--seed",
                "0",
                "--flop-budget",
                "10000000",
                "--env-step-budget",
                "100",
                "--time-budget",
                "30",
            ],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, f"{name} unexpectedly succeeded: {proc.stdout}\n{proc.stderr}"
        assert "Forbidden meter-bypass construct" in (proc.stdout + proc.stderr)

    # Benign local variable named `hard_limit` must NOT false-positive (while `.hard_limit` stays blocked)
    benign = tmp_path / "benign_hard_limit.py"
    benign.write_text("hard_limit = 10\nprint('ok', hard_limit)\n", encoding="utf-8")
    proc_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "joseki.core.flop_runner",
            "--script",
            str(benign),
            "--seed",
            "0",
            "--flop-budget",
            "10000000",
            "--env-step-budget",
            "100",
            "--time-budget",
            "30",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert "Forbidden meter-bypass construct" not in (proc_ok.stdout + proc_ok.stderr)


def test_chat_completions_gemini_retry_backoff_and_sleep_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chat Completions (Gemini) must ride out 503 + ConnectError + Retry-After and record retry_sleep_s."""
    sleeps: list[float] = []
    monkeypatch.setattr("joseki.core.backends.time.sleep", lambda s: sleeps.append(float(s)))

    backend = OpenAIBackend(
        "gemini-4-hydrogen",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="gk-test",
    )
    calls = {"n": 0}

    def fake_stream(*args: Any, **kwargs: Any):
        calls["n"] += 1
        if calls["n"] == 1:
            return _MockStreamResp(503, [], headers={"retry-after": "7"})
        if calls["n"] == 2:
            raise httpx.ConnectError("DNS lookup failed")
        if calls["n"] == 3:
            return _MockStreamResp(429, [])
        chunk = {
            "choices": [{"index": 0, "delta": {"content": "recovered"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }
        return _MockStreamResp(200, [f"data: {json.dumps(chunk)}", "data: [DONE]"])

    backend._client.stream = fake_stream  # type: ignore[method-assign]
    resp = backend.chat([{"role": "user", "content": "hi"}], [], max_tokens=512)
    assert resp.content == "recovered"
    assert calls["n"] == 4
    assert sleeps == [7.0, 4.0, 8.0]
    assert resp.retry_sleep_s == pytest.approx(19.0)
    backend.close()


def test_ledger_from_dict_and_backend_restore_from_trace(tmp_path: Path) -> None:
    orig = RunLedger(
        compute_budget=ComputeBudget(1000, 100),
        train_budget=ComputeBudget(500, 50),
        max_no_edit_turns=15,
        max_turns=80,
        max_billed_tokens=250000,
        max_wall_seconds=7200.0,
        max_submit_attempts=4,
    )
    orig.record_llm(
        input_tokens=1200,
        output_tokens=300,
        thinking_tokens=400,
        elapsed_s=12.5,
        cached_input_tokens=800,
        cache_creation_input_tokens=200,
        finish_reason="tool_calls",
        retry_sleep_s=14.0,
    )
    orig.compute_flops_used = 12345
    orig.compute_env_steps_used = 42
    orig.test_runs = 2
    orig.submit_attempts = 1
    orig.session_wall_seconds = 55.5

    restored = RunLedger.from_dict(orig.to_dict())
    assert restored.to_dict() == orig.to_dict()

    trace_path = tmp_path / "trace.jsonl"
    events = [
        {
            "type": "proxy_llm_turn",
            "turn": 1,
            "assistant_text": "",
            "tool_calls": [{"id": "call_1", "name": "test", "args": {}}],
            "thinking_blocks": [
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC_1"},
                {"type": "tool_extra_content", "tool_call_id": "call_1", "extra_content": {"google": {"thought_signature": "SIG_G"}}},
                {"type": "thinking", "thinking": "plan", "signature": "SIG_A"},
            ],
        },
        {
            "type": "proxy_llm_turn",
            "turn": 2,
            "assistant_text": "final text",
            "tool_calls": [],
            "thinking_blocks": [
                {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": "ENC_2"},
                {"type": "thinking", "thinking": "more", "signature": "SIG_A2"},
            ],
        },
    ]
    trace_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    oai = OpenAIBackend("gpt-5.6-sol", api_key="sk-test")
    assert oai.restore_from_trace(trace_path) == 3
    assert oai._tool_extra_content["call_1"] == {"google": {"thought_signature": "SIG_G"}}
    assert oai._responses_reasoning_by_call_id["call_1"][0]["encrypted_content"] == "ENC_1"
    assert len(oai._responses_reasoning_by_text_hash) == 1
    oai.close()

    anth = AnthropicBackend("claude-fable-5-2", api_key="ak-test")
    assert anth.restore_from_trace(trace_path) == 2
    assert anth._signed_thinking_by_tool_id["call_1"][0]["signature"] == "SIG_A"
    assert len(anth._signed_thinking_by_text_hash) == 1
    anth.close()


def test_resume_sanitizes_jsonl_preserves_state_and_enforces_code_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from joseki.config import compute_joseki_code_sha256
    from joseki.harnesses.base import HarnessLaunchSpec
    from joseki.runner import _sanitize_jsonl, run_experiment

    # 1. _sanitize_jsonl trims truncated trailing power-cut line without touching valid lines
    jpath = tmp_path / "powercut.jsonl"
    jpath.write_text('{"a": 1}\n{"b": 2}\n{"partial": ', encoding="utf-8")
    assert _sanitize_jsonl(jpath) == 1
    assert jpath.read_text(encoding="utf-8").splitlines() == ['{"a": 1}', '{"b": 2}']

    # 2. PiHarness uses persistent session mount and skips initial prompt on resume
    pi = get_harness("pi")
    sess_dir = tmp_path / "session"
    sess_dir.mkdir()
    (sess_dir / "pi_session.jsonl").write_text('{"type":"session"}\n', encoding="utf-8")
    spec_fresh = pi.prepare(
        runtime_dir=tmp_path / "rt1",
        workspace_mount="/workspace",
        model_alias="m",
        base_url="http://127.0.0.1:9/v1",
        api_key="k",
        context_window=200000,
        turn_max_tokens=32768,
        prompt="INITIAL_PROMPT_MARKER",
        session_dir=sess_dir,
        session_mount="/opt/joseki_session",
        resume=False,
    )
    assert "/opt/joseki_session/pi_session.jsonl" in spec_fresh.command
    assert "INITIAL_PROMPT_MARKER" in spec_fresh.command

    spec_res = pi.prepare(
        runtime_dir=tmp_path / "rt2",
        workspace_mount="/workspace",
        model_alias="m",
        base_url="http://127.0.0.1:9/v1",
        api_key="k",
        context_window=200000,
        turn_max_tokens=32768,
        prompt="INITIAL_PROMPT_MARKER",
        session_dir=sess_dir,
        session_mount="/opt/joseki_session",
        resume=True,
    )
    assert "/opt/joseki_session/pi_session.jsonl" in spec_res.command
    assert "INITIAL_PROMPT_MARKER" not in spec_res.command
    assert spec_res.command.startswith("while ! ")

    # 3. run_experiment(..., resume=True) rejects code SHA mismatch, no-ops on submitted=True,
    #    and preserves workspace + ledger + approved_shas + trace on crash recovery!
    out_root = tmp_path / "runs"
    rid = "resume-smoke"
    run_dir = out_root / rid
    ws = run_dir / "workspace"
    ws.mkdir(parents=True)
    (ws / "train.py").write_text("# modified before power cut\nx = 42\n", encoding="utf-8")
    (run_dir / "session").mkdir(parents=True)
    (run_dir / "session" / "pi_session.jsonl").write_text('{"turn":1}\n{"truncated', encoding="utf-8")
    (run_dir / "trace.jsonl").write_text('{"type":"proxy_llm_turn","turn":1}\n{"broken', encoding="utf-8")

    cfg = load_config()
    code_sha = compute_joseki_code_sha256()
    saved_run = {
        "version": cfg.version,
        "run_id": rid,
        "task": "poker",
        "driver": "pi",
        "model_name": "local-fast",
        "model_spec": cfg.get_model("local-fast").model_spec,
        "joseki_code_sha256": "deadbeef",
        "base_state_sha256": "base123",
        "starter_train_sha256": "start123",
        "submitted": False,
        "approved_shas": ["abc123"],
        "ledger": RunLedger(
            compute_budget=cfg.get_game("poker").compute_budget,
            train_budget=cfg.get_game("poker").train_budget,
            turns=5,
            output_tokens=1000,
            thinking_tokens=2000,
            test_runs=2,
            session_wall_seconds=42.0,
        ).to_dict(),
    }
    (run_dir / "run.json").write_text(json.dumps(saved_run), encoding="utf-8")

    # Mismatched code SHA must fail fast
    with pytest.raises(ValueError, match="joseki_code_sha256 mismatch"):
        run_experiment("poker", "local-fast", "pi", config=cfg, run_id=rid, out_root=out_root, sandbox="none", resume=True, verbose=False)

    # Already-submitted run must no-op cleanly without spending anything
    saved_run["joseki_code_sha256"] = code_sha
    saved_run["submitted"] = True
    (run_dir / "run.json").write_text(json.dumps(saved_run), encoding="utf-8")
    rec_done = run_experiment("poker", "local-fast", "pi", config=cfg, run_id=rid, out_root=out_root, sandbox="none", resume=True, verbose=False)
    assert rec_done["submitted"] is True

    # Non-submitted resume preserves workspace, approved_shas, prior ledger, and sanitizes JSONL
    saved_run["submitted"] = False
    (run_dir / "run.json").write_text(json.dumps(saved_run), encoding="utf-8")

    class _NoOpAdapter:
        name = "pi"
        default_image = "joseki-agent"

        def prepare(self, **kwargs: Any) -> HarnessLaunchSpec:
            assert kwargs["resume"] is True
            return HarnessLaunchSpec(command="true", env={}, workdir=kwargs["workspace_mount"])

    monkeypatch.setattr("joseki.runner.get_harness", lambda _name: _NoOpAdapter())
    rec = run_experiment("poker", "local-fast", "pi", config=cfg, run_id=rid, out_root=out_root, sandbox="none", resume=True, verbose=False)
    assert (ws / "train.py").read_text(encoding="utf-8") == "# modified before power cut\nx = 42\n"
    assert rec["approved_shas"] == ["abc123"]
    assert rec["ledger"]["turns"] == 5
    assert rec["ledger"]["billed_agent_tokens"] == 3000
    assert rec["ledger"]["test_runs"] == 2
    assert rec["ledger"]["session_wall_seconds"] >= 42.0
    trace_lines = [json.loads(ln) for ln in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [e["type"] for e in trace_lines] == ["proxy_llm_turn", "run_resumed", "run_end"]
    assert (run_dir / "session" / "pi_session.jsonl").read_text(encoding="utf-8").splitlines() == ['{"turn":1}']


