"""Single clean rollout runner — Joseki manages where/when it runs; the harness owns 100% of the loop."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .actions import ActionRunner
from .config import (
    JosekiConfig,
    compute_base_state_sha256,
    compute_git_commit,
    compute_joseki_code_sha256,
    load_config,
)
from .core.backends import make_backend
from .core.execution import ContainerConfig, Execution
from .core.hardware import hardware_info
from .core.ledger import RunLedger
from .core.proxy import MeteringProxy
from .core.proxy_bridge import container_proxy
from .core.retrain import has_valid_python_syntax, sha256_file
from .env_factory import build_readonly_env, init_minimal_workspace, minimal_prompt
from .harnesses import get_harness


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace path via sibling temp file + os.replace (power-flicker safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sanitize_jsonl(path: Path) -> int:
    """Drop any truncated/corrupt trailing JSONL lines (e.g. from hard power loss); return dropped count."""
    if not path.is_file():
        return 0
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    good: list[str] = []
    dropped = 0
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        try:
            json.loads(s)
            good.append(s)
        except ValueError:
            dropped += 1
    if dropped > 0:
        _atomic_write_text(path, ("\n".join(good) + "\n") if good else "")
    return dropped


def run_experiment(
    game: str,
    model: str,
    harness: str,
    *,
    config: JosekiConfig | None = None,
    run_id: str | None = None,
    out_root: Path | None = None,
    sandbox: str = "docker",
    image: str | None = None,
    device: str = "cpu",
    paranoid: bool | None = None,
    resume: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one orthogonal (game, model, harness) experiment strictly driven by joseki.config.json."""
    cfg = config or load_config()
    game_cfg = cfg.get_game(game)
    model_cfg = cfg.get_model(model)
    adapter = get_harness(harness)
    eff_paranoid = model_cfg.paranoid if paranoid is None else bool(paranoid)

    root = (out_root or (Path.cwd() / ".joseki" / "runs")).resolve()
    if resume and not run_id:
        raise ValueError("--resume requires an explicit --run-id pointing to an existing run directory.")
    rid = run_id or f"{game_cfg.name}-{model_cfg.name}-{adapter.name}-{int(time.time())}"
    run_dir = root / rid
    workspace = run_dir / "workspace"
    env_dir = run_dir / "readonly_env"
    session_dir = run_dir / "session"
    trace_path = run_dir / "trace.jsonl"
    run_json_path = run_dir / "run.json"

    joseki_code_sha = compute_joseki_code_sha256()
    git_commit = compute_git_commit()

    prior_wall_s = 0.0
    prior_approved_shas: set[str] = set()
    if resume:
        if not run_json_path.is_file():
            raise FileNotFoundError(f"Cannot resume {rid!r}: missing {run_json_path}")
        prev = json.loads(run_json_path.read_text(encoding="utf-8"))
        if prev.get("task") != game_cfg.name or prev.get("model_name") != model_cfg.name or prev.get("driver") != adapter.name:
            raise ValueError(
                f"Cannot resume {rid!r}: existing run is ({prev.get('task')}, {prev.get('model_name')}, {prev.get('driver')}), "
                f"requested ({game_cfg.name}, {model_cfg.name}, {adapter.name})."
            )
        if prev.get("joseki_code_sha256") != joseki_code_sha:
            raise ValueError(
                f"Cannot resume {rid!r}: joseki_code_sha256 mismatch "
                f"(run={str(prev.get('joseki_code_sha256'))[:12]}, current={joseki_code_sha[:12]})."
            )
        if prev.get("submitted") is True:
            if verbose:
                print(f"[joseki] {rid} already submitted; nothing to resume.", flush=True)
            return prev
        if not workspace.is_dir():
            raise FileNotFoundError(f"Cannot resume {rid!r}: missing workspace {workspace}")
        session_dir.mkdir(parents=True, exist_ok=True)
        for stale_review in (run_dir / "pending_review.json", run_dir / "review_decision.json"):
            stale_review.unlink(missing_ok=True)
        _sanitize_jsonl(trace_path)
        for sess_f in session_dir.glob("*.jsonl"):
            _sanitize_jsonl(sess_f)
        build_readonly_env(game_cfg.name, env_dir)
        starter_sha = str(prev.get("starter_train_sha256") or "")
        base_state_sha = str(prev.get("base_state_sha256") or compute_base_state_sha256(workspace, env_dir))
        ledger = RunLedger.from_dict(
            prev.get("ledger") or {},
            compute_budget=game_cfg.compute_budget,
            train_budget=game_cfg.train_budget,
        )
        prior_wall_s = float(ledger.session_wall_seconds)
        prior_approved_shas = set(prev.get("approved_shas") or ())
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        # Start fresh if reusing an existing run_id so stale workspace/trace/retrain/session files are never mixed
        for stale in (workspace, session_dir, run_dir / "retrain", run_dir / "submit_attempts"):
            if stale.exists():
                shutil.rmtree(stale)
        for stale_review in (run_dir / "pending_review.json", run_dir / "review_decision.json", run_dir / "last_ok_train.py"):
            stale_review.unlink(missing_ok=True)
        session_dir.mkdir(parents=True, exist_ok=True)
        trace_path.write_text("", encoding="utf-8")
        starter_sha = init_minimal_workspace(game_cfg.name, workspace)
        build_readonly_env(game_cfg.name, env_dir)
        base_state_sha = compute_base_state_sha256(workspace, env_dir)
        ledger = RunLedger(
            compute_budget=game_cfg.compute_budget,
            train_budget=game_cfg.train_budget,
            max_no_edit_turns=cfg.max_no_edit_turns,
            max_turns=cfg.max_turns,
            max_billed_tokens=cfg.max_billed_tokens,
            max_wall_seconds=cfg.max_wall_seconds,
            max_submit_attempts=cfg.max_submit_attempts,
        )

    if sandbox in ("docker", "podman"):
        os.chmod(session_dir, 0o777)

    proxy_ref: list[MeteringProxy] = []
    review_pause_s = 0.0

    def _on_review_pause(wait_s: float) -> None:
        nonlocal review_pause_s
        w = max(0.0, float(wait_s))
        review_pause_s += w
        if proxy_ref:
            proxy_ref[0]._started_at += w

    eff_device = device
    if eff_device == "auto":
        eff_device = "cuda" if shutil.which("nvidia-smi") else "cpu"

    action_runner = ActionRunner(
        game_cfg=game_cfg,
        run_dir=run_dir,
        workspace=workspace,
        env_dir=env_dir,
        ledger=ledger,
        starter_sha256=starter_sha,
        sandbox=sandbox,
        image="joseki-runtime",
        device=eff_device,
        paranoid=eff_paranoid,
        approved_shas=prior_approved_shas,
        on_review_pause=_on_review_pause,
    )
    backend = make_backend(
        model_cfg.model_spec,
        temp=model_cfg.temp,
        base_url=model_cfg.base_url,
        api_key=model_cfg.api_key,
        extra_body=model_cfg.extra_body,
    )
    if resume:
        backend.restore_from_trace(trace_path)
    model_alias = model_cfg.model_spec.split(":", 1)[-1].split("@", 1)[0]
    agent_img = image or adapter.default_image
    hardware = (
        {
            "sandbox": sandbox,
            "device": eff_device,
            "agent_image": agent_img,
            "compute_image": "joseki-runtime",
            "controller": hardware_info(),
        }
        if sandbox in ("docker", "podman")
        else {**hardware_info(), "sandbox": "host"}
    )
    t0 = time.perf_counter()

    def _build_record(
        *,
        exit_code: int | None = None,
        stop_reason: str | None = None,
        auto_submitted: bool = False,
        submitted_train_sha256: str | None = None,
    ) -> dict[str, Any]:
        ledger.session_wall_seconds = round(prior_wall_s + max(0.0, time.perf_counter() - t0 - review_pause_s), 3)
        train_py = workspace / "train.py"
        is_submitted = bool(proxy.submitted or auto_submitted)
        default_stop = "submitted" if is_submitted else ("running" if exit_code is None else "completed")
        return {
            "version": cfg.version,
            "run_id": rid,
            "task": game_cfg.name,
            "driver": adapter.name,
            "model_name": model_cfg.name,
            "model_spec": model_cfg.model_spec,
            "backend": backend.name,
            "inference": model_cfg.to_dict(),
            "git_commit": git_commit,
            "joseki_code_sha256": joseki_code_sha,
            "base_state_sha256": base_state_sha,
            "starter_train_sha256": starter_sha,
            "final_train_sha256": sha256_file(train_py) if train_py.is_file() else "",
            "submitted_train_sha256": submitted_train_sha256 or (sha256_file(train_py) if (is_submitted and train_py.is_file()) else ""),
            "unchanged_starter": (sha256_file(train_py) == starter_sha) if train_py.is_file() else True,
            "recipe_syntax_ok": has_valid_python_syntax(train_py) if train_py.is_file() else False,
            "submitted": is_submitted,
            "auto_submitted": bool(auto_submitted),
            "stop_reason": stop_reason or proxy.stop_reason or default_stop,
            "exit_code": exit_code,
            "approved_shas": action_runner.approved_shas,
            "ledger": ledger.to_dict(),
            "hardware": hardware,
        }

    def _flush_run_json() -> None:
        _atomic_write_text(run_json_path, json.dumps(_build_record(), indent=2))

    proxy = MeteringProxy(
        backend,
        ledger,
        workspace,
        trace_path,
        on_test=action_runner.handle_test,
        on_submit=action_runner.handle_submit,
        on_turn_flush=_flush_run_json,
        model_alias=model_alias,
        default_max_tokens=model_cfg.turn_max_tokens,
    )
    if resume:
        proxy._started_at -= prior_wall_s + ledger.provider_retry_sleep_seconds
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "type": "run_resumed",
                        "prior_turns": ledger.turns,
                        "prior_billed_tokens": ledger.billed_agent_tokens,
                    }
                )
                + "\n"
            )
    proxy_ref.append(proxy)
    proxy.start()
    _flush_run_json()

    prompt = minimal_prompt(game_cfg, cfg=cfg)
    rc = 0
    log_mode = "a" if resume else "w"
    try:
        with tempfile.TemporaryDirectory(prefix="joseki-rt-") as rt_tmp:
            runtime_dir = Path(rt_tmp)
            os.chmod(runtime_dir, 0o777)

            if sandbox in ("docker", "podman"):
                exec_cfg = Execution(
                    ContainerConfig(sandbox, image or adapter.default_image),
                    device="cpu",
                    extra_mounts=(
                        (env_dir / "joseki_env.py", "/opt/joseki_env/joseki_env.py", "ro"),
                        (runtime_dir, "/opt/joseki_runtime", "rw"),
                        (session_dir, "/opt/joseki_session", "rw"),
                    ),
                )
                with exec_cfg.session(workspace) as session, container_proxy(session, proxy.port) as bridge_url:
                    launch = adapter.prepare(
                        runtime_dir=runtime_dir,
                        workspace_mount="/workspace",
                        model_alias=model_alias,
                        base_url=bridge_url,
                        api_key=proxy.api_key,
                        context_window=model_cfg.context_window,
                        turn_max_tokens=model_cfg.turn_max_tokens,
                        prompt=prompt,
                        session_dir=session_dir,
                        session_mount="/opt/joseki_session",
                        resume=resume,
                    )
                    run_env = dict(launch.env)
                    log_path = run_dir / "harness.log"
                    with log_path.open(log_mode, encoding="utf-8") as logf:
                        proc = session.popen(
                            ["/bin/sh", "-lc", launch.command],
                            extra_env=run_env,
                            stdin=subprocess.DEVNULL,
                            stdout=logf,
                            stderr=subprocess.STDOUT,
                        )
                        watchdog_s = float(cfg.max_wall_seconds) + 1800.0 if cfg.max_wall_seconds and cfg.max_wall_seconds > 0 else None
                        t_start = time.monotonic()
                        submitted_at: float | None = None
                        rc = 0
                        while True:
                            try:
                                rc = proc.wait(timeout=2.0)
                                break
                            except subprocess.TimeoutExpired:
                                now = time.monotonic()
                                if proxy.submitted:
                                    if submitted_at is None:
                                        submitted_at = now
                                    elif now - submitted_at >= 20.0:
                                        proc.terminate()
                                        try:
                                            rc = proc.wait(timeout=10.0)
                                        except subprocess.TimeoutExpired:
                                            proc.kill()
                                            rc = proc.wait()
                                        rc = 0
                                        break
                                if watchdog_s is not None and not (run_dir / "pending_review.json").is_file() and (now - t_start - review_pause_s) >= watchdog_s:
                                    proc.kill()
                                    proc.wait()
                                    proxy.stop_reason = proxy.stop_reason or "max_wall_seconds"
                                    rc = 124
                                    break
            else:
                launch = adapter.prepare(
                    runtime_dir=runtime_dir,
                    workspace_mount=str(workspace),
                    model_alias=model_alias,
                    base_url=proxy.base_url,
                    api_key=proxy.api_key,
                    context_window=model_cfg.context_window,
                    turn_max_tokens=model_cfg.turn_max_tokens,
                    prompt=prompt,
                    session_dir=session_dir,
                    session_mount=str(session_dir),
                    resume=resume,
                )
                run_env = os.environ.copy()
                run_env.update(launch.env)
                prev_py = run_env.get("PYTHONPATH", "")
                run_env["PYTHONPATH"] = f"{prev_py}{os.pathsep}{env_dir}" if prev_py else str(env_dir)
                log_path = run_dir / "harness.log"
                with log_path.open(log_mode, encoding="utf-8") as logf:
                    proc = subprocess.run(
                        ["/bin/sh", "-lc", launch.command],
                        cwd=str(workspace),
                        env=run_env,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                    )
                    rc = proc.returncode
    finally:
        proxy.stop()
        backend.close()

    raw_stop = proxy.stop_reason or (
        "submitted"
        if proxy.submitted
        else (proxy._current_limit_reason() or (f"exit_{rc}" if rc else "completed"))
    )
    auto_submitted = False
    submitted_sha: str | None = None
    final_stop = raw_stop
    if not proxy.submitted and action_runner.last_ok_train_path.is_file():
        if verbose:
            print(
                f"[joseki] {rid} ended ({raw_stop}) without explicit submit; grading last passing train.py...",
                flush=True,
            )
        auto_res = action_runner.grade_last_ok()
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "type": "auto_submit",
                        "raw_stop_reason": raw_stop,
                        "passed": bool(auto_res.get("passed")),
                        "train_sha256": auto_res.get("train_sha256"),
                        "message": str(auto_res.get("message") or "")[:2000],
                    }
                )
                + "\n"
            )
        if auto_res.get("passed"):
            auto_submitted = True
            submitted_sha = str(auto_res.get("train_sha256") or "")
            final_stop = f"auto_submitted_after_{raw_stop}"
            # Ensure workspace/train.py reflects the exact graded last-passing snapshot if modified after last OK test.
            if action_runner.last_ok_train_path.is_file():
                shutil.copyfile(action_runner.last_ok_train_path, workspace / "train.py")

    record = _build_record(
        exit_code=rc,
        stop_reason=final_stop,
        auto_submitted=auto_submitted,
        submitted_train_sha256=submitted_sha,
    )
    _atomic_write_text(run_json_path, json.dumps(record, indent=2))
    with trace_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), "type": "run_end", "summary": record}) + "\n")
    if verbose:
        print(
            f"[joseki] {rid} | submitted={record['submitted']} | stop={record['stop_reason']} | "
            f"turns={ledger.turns} | billed_tok={ledger.billed_agent_tokens:,} | "
            f"test_runs={ledger.test_runs} | submits={ledger.submit_attempts}",
            flush=True,
        )
    return record
