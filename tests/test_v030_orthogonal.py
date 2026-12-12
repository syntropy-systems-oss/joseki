"""Tests for Joseki v0.3.0 orthogonal boundaries, 3-action runtime, TDA Hold'em v3, and Codex bugfixes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from joseki.actions import ActionRunner
from joseki.config import (
    ComputeBudget,
    GameConfig,
    compute_base_state_sha256,
    compute_joseki_code_sha256,
    load_config,
)
from joseki.core.ledger import RunLedger
from joseki.core.pool import pack_submission, verify_bundle
from joseki.env_factory import build_readonly_env, init_minimal_workspace, minimal_prompt
from joseki.harnesses import get_harness, list_harnesses
from joseki.tasks import get_task
from joseki.tasks.poker.engine import ACTION_BET_33, ACTION_BET_67, NUM_FEATURES, PokerHandState, deal_hand


def _load_env_module(env_dir: Path):
    sys.path.insert(0, str(env_dir))
    try:
        for key in list(sys.modules):
            if key == "_game_impl" or key.startswith("_game_impl.") or key == "joseki_env":
                sys.modules.pop(key, None)
        spec = importlib.util.spec_from_file_location("joseki_env", env_dir / "joseki_env.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if str(env_dir) in sys.path:
            sys.path.remove(str(env_dir))


def test_config_and_provenance_hashes(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg.version.startswith("0.3.")
    assert cfg.max_no_edit_turns == 20
    assert set(cfg.games) >= {"chess", "go", "poker"}
    assert set(list_harnesses()) == {"pi", "prime-agent", "terminus-2"}
    code_sha = compute_joseki_code_sha256()
    assert len(code_sha) == 64

    ws = tmp_path / "ws"
    env_dir = tmp_path / "env"
    init_minimal_workspace("poker", ws)
    build_readonly_env("poker", env_dir)
    base_sha1 = compute_base_state_sha256(ws, env_dir)
    base_sha2 = compute_base_state_sha256(ws, env_dir)
    assert base_sha1 == base_sha2 and len(base_sha1) == 64

    # Poker prompt must advertise the real 500,000 parameter limit (not 2,000,000)
    poker_prompt = minimal_prompt(cfg.get_game("poker"))
    assert "500,000" in poker_prompt and "(117,)" in poker_prompt


@pytest.mark.parametrize("game", ["chess", "go", "poker"])
def test_universal_starter_and_actions_across_all_games(game: str, tmp_path: Path) -> None:
    run_dir = tmp_path / f"run_{game}"
    ws = run_dir / "workspace"
    env_dir = run_dir / "readonly_env"
    starter_sha = init_minimal_workspace(game, ws)
    build_readonly_env(game, env_dir)

    gcfg = GameConfig(
        name=game,
        compute_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        train_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        seeds=(201,),
    )
    assert game in minimal_prompt(gcfg)
    ledger = RunLedger(compute_budget=gcfg.compute_budget, train_budget=gcfg.train_budget)
    runner = ActionRunner(
        game_cfg=gcfg,
        run_dir=run_dir,
        workspace=ws,
        env_dir=env_dir,
        ledger=ledger,
        starter_sha256=starter_sha,
    )

    # 1. `test` works on universal starter train.py and records positive FLOPs
    t_res = runner.handle_test({"seed": 0})
    assert t_res["ok"] is True, t_res["output"]
    assert ledger.compute_flops_used > 0

    # 2. `submit` rejects unchanged starter
    s_unchanged = runner.handle_submit({})
    assert s_unchanged["passed"] is False
    assert "unchanged" in s_unchanged["message"].lower()

    # 3. Edit train.py (add one env.step call) -> `submit` passes and seals seed_201
    src = (ws / "train.py").read_text(encoding="utf-8")
    edited = src.replace(
        "obs = env.reset(seed=env.seed)",
        "obs = env.reset(seed=env.seed)\n    mask = env.legal_mask()\n    obs, _, _ = env.step(int(mask.nonzero()[0][0]))",
    )
    (ws / "train.py").write_text(edited, encoding="utf-8")

    s_ok = runner.handle_submit({})
    assert s_ok["passed"] is True, s_ok["message"]
    assert (run_dir / "retrain" / "retrain.json").is_file()
    assert (run_dir / "retrain" / "seed_201" / "model.onnx").is_file()
    assert runner.retrain_result is not None
    assert runner.retrain_result["results"][0]["flop_report"]["measured_env_steps"] == 1


def test_handle_test_fails_when_onnx_missing(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_no_onnx"
    ws = run_dir / "workspace"
    env_dir = run_dir / "readonly_env"
    starter_sha = init_minimal_workspace("poker", ws)
    build_readonly_env("poker", env_dir)
    (ws / "train.py").write_text(
        "import torch\nx = torch.ones(4, 16)\nprint((x @ x.T).sum().item())\n",
        encoding="utf-8",
    )

    gcfg = GameConfig(
        name="poker",
        compute_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        train_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        seeds=(201,),
    )
    ledger = RunLedger(compute_budget=gcfg.compute_budget, train_budget=gcfg.train_budget)
    runner = ActionRunner(
        game_cfg=gcfg,
        run_dir=run_dir,
        workspace=ws,
        env_dir=env_dir,
        ledger=ledger,
        starter_sha256=starter_sha,
    )
    res = runner.handle_test({"seed": 0})
    assert res["ok"] is False
    assert "ONNX MISSING" in res["output"]


def test_ledger_handles_none_timings() -> None:
    ledger = RunLedger(
        compute_budget=ComputeBudget(flops=1000, env_steps=100),
        train_budget=ComputeBudget(flops=1000, env_steps=100),
    )
    ledger.record_llm(
        input_tokens=100,
        output_tokens=20,
        thinking_tokens=None,
        cached_input_tokens=None,
        elapsed_s=None,
        prompt_eval_s=None,
        generation_s=None,
    )
    assert ledger.turns == 1
    assert ledger.billed_agent_tokens == 20
    assert ledger.total_tokens == 120


def test_go_env_terminal_scoring_two_passes(tmp_path: Path) -> None:
    env_dir = tmp_path / "go_env"
    build_readonly_env("go", env_dir)
    mod = _load_env_module(env_dir)
    e = mod.GoEnv()
    obs = e.reset()
    # B1: komi must match arena (6.5 -> plane 8 == 0.65)
    assert obs[8, 0, 0] == pytest.approx(0.65, abs=1e-5)
    assert e.board.komi == 6.5
    # Illegal move must not corrupt the board (falls back safely)
    e.step(999)
    e.reset()
    _, r1, d1 = e.step(81)  # Black passes
    assert not d1 and r1 == 0.0
    _, r2, d2 = e.step(81)  # White passes -> game ends, komi=6.5 gives White win (+1.0 for mover White)
    assert d2 is True
    assert r2 == 1.0


def test_chess_env_clone_preserves_stack(tmp_path: Path) -> None:
    env_dir = tmp_path / "chess_env"
    build_readonly_env("chess", env_dir)
    mod = _load_env_module(env_dir)
    e = mod.ChessEnv()
    e.reset()
    mask = e.legal_mask()
    e.step(int(mask.nonzero()[0][0]))
    c = e.clone()
    assert len(c.board.move_stack) == 1


def test_poker_117_feature_no_board_aliasing() -> None:
    assert NUM_FEATURES == 117
    # Card ID = rank*4 + suit (rank 0=2..12=A, suit 0=c,1=d,2=h,3=s)
    def cid(r: int, s: int) -> int:
        return r * 4 + s

    hole0 = (cid(12, 3), cid(11, 3))  # As Ks
    hole1 = (cid(0, 0), cid(1, 0))    # 2c 3c
    # Same marginal rank & suit histograms (2,3,4,9,T and 3 spades, 1 heart, 1 diamond), distinct boards!
    b1 = (cid(0, 3), cid(1, 3), cid(2, 3), cid(7, 2), cid(8, 1))  # 2s 3s 4s 9h Td
    b2 = (cid(0, 2), cid(1, 1), cid(2, 3), cid(7, 3), cid(8, 3))  # 2h 3d 4s 9s Ts
    h1 = PokerHandState(holes=(hole0, hole1), full_board=b1, street=3)
    h2 = PokerHandState(holes=(hole0, hole1), full_board=b2, street=3)
    v1 = h1.encode(0)
    v2 = h2.encode(0)
    assert v1.shape == (117,)
    assert not np.array_equal(v1, v2)


def test_harness_adapters_prepare_cleanly(tmp_path: Path) -> None:
    for hname in list_harnesses():
        adapter = get_harness(hname)
        rt = tmp_path / hname
        rt.mkdir()
        spec = adapter.prepare(
            runtime_dir=rt,
            workspace_mount="/workspace",
            model_alias="local-fast",
            base_url="http://127.0.0.1:9999/v1",
            api_key="tok",
            context_window=32768,
            turn_max_tokens=4096,
            prompt="test prompt",
        )
        assert spec.command and spec.workdir == "/workspace"


def test_poker_tda_v3_min_raise_and_uncapped_raises() -> None:
    hand = deal_hand(np.random.default_rng(42))
    raises = 0
    for _ in range(10):
        if hand.done:
            break
        legal = hand.legal_actions()
        non_allin_raises = [a for a in legal if a in (ACTION_BET_33, ACTION_BET_67)]
        if not non_allin_raises:
            break
        opp = 1 - hand.turn
        prev_opp = hand.street_contrib[opp]
        prev_min = hand.last_full_raise
        act = non_allin_raises[0]
        hand.step(act)
        me = 1 - hand.turn
        inc = hand.street_contrib[me] - prev_opp
        assert inc >= prev_min
        raises += 1
    assert raises >= 5


def test_pack_and_verify_bundle_v030(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_pack"
    ws = run_dir / "workspace"
    env_dir = run_dir / "readonly_env"
    starter_sha = init_minimal_workspace("poker", ws)
    build_readonly_env("poker", env_dir)
    src = (ws / "train.py").read_text(encoding="utf-8").replace("64", "32")
    (ws / "train.py").write_text(src, encoding="utf-8")

    gcfg = GameConfig(
        name="poker",
        compute_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        train_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        seeds=(201,),
    )
    ledger = RunLedger(compute_budget=gcfg.compute_budget, train_budget=gcfg.train_budget)
    runner = ActionRunner(
        game_cfg=gcfg,
        run_dir=run_dir,
        workspace=ws,
        env_dir=env_dir,
        ledger=ledger,
        starter_sha256=starter_sha,
    )
    assert runner.handle_submit({})["passed"] is True
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "version": "0.3.0",
                "run_id": "run_pack",
                "task": "poker",
                "driver": "pi",
                "model_name": "local-fast",
                "model_spec": "openai:local-fast",
                "backend": "openai",
                "joseki_code_sha256": compute_joseki_code_sha256(),
                "base_state_sha256": compute_base_state_sha256(ws, env_dir),
                "submitted": True,
                "stop_reason": "submitted",
                "ledger": ledger.to_dict(),
                "hardware": {"sandbox": "docker", "device": "cpu"},
            }
        ),
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "bundle"
    mf = pack_submission(get_task("poker"), run_dir, bundle_dir)
    ok, errs = verify_bundle(bundle_dir)
    assert ok, errs
    assert mf["seeds"][0]["seed"] == 201
    # Verify legal-state output_stats exist
    assert "value" in mf["seeds"][0]["validation"]["output_stats"]
    # Verify CLI tournament entrant loader reads packed bundles (manifest.json)
    from joseki.cli import _entrants_from_run_dir

    entrants = _entrants_from_run_dir(get_task("poker"), bundle_dir)
    assert len(entrants) == 1 and entrants[0].entrant_id == "run_pack#s201"
    assert entrants[0].metadata["parent_run_id"] == "run_pack"
    with pytest.raises(ValueError):
        _entrants_from_run_dir(get_task("poker"), tmp_path / "empty_dir")


def test_symlink_safety_and_elo_order_invariance(tmp_path: Path) -> None:
    from joseki.actions import _safe_regular_file, _write_text_nofollow
    from joseki.core.elo import compute_elo_ratings
    from joseki.core.task import MatchRecord

    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("DO NOT TOUCH", encoding="utf-8")

    # Symlink report must be rejected
    sym_rep = work / ".flop_runner_report.json"
    sym_rep.symlink_to(outside)
    assert _safe_regular_file(sym_rep, work) is False

    # Symlink train.log must be unlinked and replaced without overwriting outside target
    sym_log = work / "train.log"
    sym_log.symlink_to(outside)
    _write_text_nofollow(sym_log, "safe log")
    assert outside.read_text(encoding="utf-8") == "DO NOT TOUCH"
    assert not sym_log.is_symlink() and sym_log.read_text(encoding="utf-8") == "safe log"

    # Bootstrap CIs must be invariant to MatchRecord ordering
    games = [
        MatchRecord(
            game_id=f"g{i}",
            white_id="a" if i % 2 == 0 else "b",
            black_id="b" if i % 2 == 0 else "a",
            result="1-0" if i % 3 != 0 else "0-1",
            score_white=1.0 if i % 3 != 0 else 0.0,
            opening_name=f"op{i // 2}",
            opening_fen="",
            termination="ok",
            plies=10,
            moves_san=[],
            moves_uci=[],
            evals=[],
            white_avg_ms=1.0,
            black_avg_ms=1.0,
            opening_idx=i // 2,
        )
        for i in range(12)
    ]
    r_fwd = {r.entrant_id: r for r in compute_elo_ratings(["a", "b"], games, anchor_id="b", anchor_elo=400.0, n_bootstrap=200, seed=7)}
    r_rev = {r.entrant_id: r for r in compute_elo_ratings(["a", "b"], list(reversed(games)), anchor_id="b", anchor_elo=400.0, n_bootstrap=200, seed=7)}
    assert r_fwd["a"].elo == r_rev["a"].elo
    assert r_fwd["a"].ci_low == r_rev["a"].ci_low
    assert r_fwd["a"].ci_high == r_rev["a"].ci_high


def test_flop_runner_blocks_threads_subprocesses_forgery_and_sealed_imports(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_guard"
    ws = run_dir / "workspace"
    env_dir = run_dir / "readonly_env"
    starter_sha = init_minimal_workspace("poker", ws)
    build_readonly_env("poker", env_dir)
    gcfg = GameConfig(
        name="poker",
        compute_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        train_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        seeds=(201,),
    )
    bad_scripts = [
        "import threading\nt = threading.Thread(target=lambda: None)\nt.start()\nt.join()\n",
        "import subprocess\nsubprocess.run(['true'])\n",
        "import os\nos._exit(0)\n",
        "from joseki.tasks.poker.task import SEALED_DEAL_PACKS\nprint(len(SEALED_DEAL_PACKS))\n",
    ]
    for code in bad_scripts:
        (ws / "train.py").write_text(code, encoding="utf-8")
        ledger = RunLedger(compute_budget=gcfg.compute_budget, train_budget=gcfg.train_budget)
        runner = ActionRunner(
            game_cfg=gcfg,
            run_dir=run_dir,
            workspace=ws,
            env_dir=env_dir,
            ledger=ledger,
            starter_sha256=starter_sha,
        )
        res = runner.handle_test({"seed": 0})
        assert res["ok"] is False, f"Expected guard rejection for:\n{code}\nGot: {res}"


def test_ledger_safety_caps_and_gemini_key_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    from joseki.core.backends import make_gemini_backend

    ledger = RunLedger(
        compute_budget=ComputeBudget(1000, 100),
        train_budget=ComputeBudget(1000, 100),
        max_no_edit_turns=20,
        max_turns=5,
        max_billed_tokens=500,
        max_wall_seconds=60.0,
        max_submit_attempts=2,
    )
    assert ledger.limit_reached(10.0) is None
    assert ledger.limit_reached(60.0) == "max_wall_seconds"
    ledger.turns = 5
    assert ledger.limit_reached(10.0) == "max_turns"
    ledger.turns = 1
    ledger.output_tokens = 500
    assert ledger.limit_reached(10.0) == "max_billed_tokens"
    ledger.output_tokens = 0
    ledger.submit_attempts = 2
    assert ledger.limit_reached(10.0) == "max_submit_attempts"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak-to-google")
    with pytest.raises(ValueError, match="refusing to fall back"):
        make_gemini_backend("gemini-4-neon")


def test_paranoid_review_gate_approve_reject_and_dedup(tmp_path: Path) -> None:
    import threading
    import time

    cfg = load_config()
    assert cfg.get_model("qwen4-35b-a3b").paranoid is True
    assert cfg.get_model("inkling2mini").paranoid is False

    run_dir = tmp_path / "run_paranoid"
    ws = run_dir / "workspace"
    env_dir = run_dir / "readonly_env"
    starter_sha = init_minimal_workspace("poker", ws)
    build_readonly_env("poker", env_dir)

    gcfg = GameConfig(
        name="poker",
        compute_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        train_budget=ComputeBudget(flops=10_000_000_000, env_steps=10_000),
        seeds=(201,),
    )
    ledger = RunLedger(compute_budget=gcfg.compute_budget, train_budget=gcfg.train_budget)
    pauses: list[float] = []
    runner = ActionRunner(
        game_cfg=gcfg,
        run_dir=run_dir,
        workspace=ws,
        env_dir=env_dir,
        ledger=ledger,
        starter_sha256=starter_sha,
        paranoid=True,
        on_review_pause=pauses.append,
    )

    def _decide(approved: bool, reason: str = "") -> None:
        pending = run_dir / "pending_review.json"
        for _ in range(100):
            if pending.is_file():
                info = json.loads(pending.read_text(encoding="utf-8"))
                (run_dir / "review_decision.json").write_text(
                    json.dumps({"sha256": info["train_py_sha256"], "approved": approved, "reason": reason}),
                    encoding="utf-8",
                )
                return
            time.sleep(0.05)

    # 1. Rejecting prevents execution and bills 0 test runs
    t_rej = threading.Thread(target=_decide, args=(False, "unsafe code"))
    t_rej.start()
    res_rej = runner.handle_test({"seed": 0})
    t_rej.join()
    assert res_rej["ok"] is False and "unsafe code" in res_rej["output"]
    assert ledger.test_runs == 0 and len(pauses) == 1

    # 2. Approving executes the exact reviewed bytes, and a second call with same SHA does not re-pause
    t_ok = threading.Thread(target=_decide, args=(True,))
    t_ok.start()
    res_ok = runner.handle_test({"seed": 0})
    t_ok.join()
    assert res_ok["ok"] is True, res_ok["output"]
    assert ledger.test_runs == 1 and len(pauses) == 2

    res_cached = runner.handle_test({"seed": 0})
    assert res_cached["ok"] is True and len(pauses) == 2
