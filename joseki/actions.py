"""Host-side 3-action runtime (`test` and `submit`) shared by all harnesses."""

from __future__ import annotations

import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import ComputeBudget, GameConfig
from .core.execution import ContainerConfig, Execution
from .core.flop_runner import REPORT_FILENAME
from .core.hardware import hardware_info
from .core.ledger import RunLedger
from .core.retrain import has_valid_python_syntax, sha256_file
from .tasks import get_task


def _safe_regular_file(path: Path, root: Path) -> bool:
    """Return True iff path exists, is not a symlink, and resolves inside root."""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (OSError, ValueError):
        return False
    return True


def _write_text_nofollow(path: Path, text: str) -> None:
    """Write a text file without following symlinks (prevents container-created symlink traversal)."""
    if path.is_symlink():
        path.unlink()
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


class ActionRunner:
    """Executes `test` (compute_budget) and `submit` (train_budget) in an isolated runner."""

    def __init__(
        self,
        *,
        game_cfg: GameConfig,
        run_dir: Path,
        workspace: Path,
        env_dir: Path,
        ledger: RunLedger,
        starter_sha256: str,
        sandbox: str = "none",
        image: str = "joseki-runtime",
        device: str = "cpu",
        paranoid: bool = False,
        approved_shas: set[str] | list[str] | None = None,
        on_review_pause: Callable[[float], None] | None = None,
        python_exe: str | None = None,
        test_timeout_s: float = 900.0,
        grade_timeout_s: float = 900.0,
    ):
        self.game_cfg = game_cfg
        self.task = get_task(game_cfg.name)
        self.run_dir = run_dir.resolve()
        self.workspace = workspace.resolve()
        self.env_dir = env_dir.resolve()
        self.ledger = ledger
        self.starter_sha256 = starter_sha256
        self.sandbox = sandbox
        self.image = image
        self.device = device
        self.paranoid = bool(paranoid)
        self.on_review_pause = on_review_pause
        self._approved_shas: set[str] = set(approved_shas or ())
        self.python_exe = python_exe or sys.executable
        self.test_timeout_s = float(test_timeout_s)
        self.grade_timeout_s = float(grade_timeout_s)
        self.retrain_result: dict[str, Any] | None = None
        self.last_ok_train_path = self.run_dir / "last_ok_train.py"
        self.last_ok_train_sha256: str | None = None
        if self.last_ok_train_path.is_file() and not self.last_ok_train_path.is_symlink():
            self.last_ok_train_sha256 = sha256_file(self.last_ok_train_path)

    @property
    def approved_shas(self) -> list[str]:
        return sorted(self._approved_shas)

    def _review_and_snapshot(self, action: str, train_py: Path) -> tuple[bool, bytes | str]:
        """Read train.py bytes; if paranoid mode is enabled, pause until this exact SHA-256 is approved."""
        raw = train_py.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if not self.paranoid or sha in self._approved_shas:
            return True, raw

        self.run_dir.mkdir(parents=True, exist_ok=True)
        snap_path = self.run_dir / "pending_review_train.py"
        pending_path = self.run_dir / "pending_review.json"
        decision_path = self.run_dir / "review_decision.json"
        decision_path.unlink(missing_ok=True)
        snap_path.write_bytes(raw)
        pending_payload = {
            "action": action,
            "run_id": self.run_dir.name,
            "task": self.task.name,
            "train_py_sha256": sha,
            "train_py_path": str(train_py),
            "snapshot_path": str(snap_path),
            "decision_path": str(decision_path),
            "ts": time.time(),
        }
        pending_path.write_text(json.dumps(pending_payload, indent=2), encoding="utf-8")
        print(
            f"[joseki][PARANOID] Review required before `{action}` (sha={sha[:12]}): "
            f"inspect {snap_path}, then run `joseki approve {self.run_dir}` (or `--reject`).",
            flush=True,
        )

        t_wait = time.monotonic()
        is_tty = sys.stdin.isatty()
        if is_tty:
            print(f"[joseki][PARANOID] Approve executing {snap_path} (sha={sha[:12]})? [y/N] (or `joseki approve`): ", end="", flush=True)
        try:
            while True:
                if decision_path.is_file() and not decision_path.is_symlink():
                    try:
                        dec = json.loads(decision_path.read_text(encoding="utf-8"))
                    except ValueError:
                        dec = None
                    if isinstance(dec, dict) and dec.get("sha256") == sha:
                        if dec.get("approved") is True:
                            if is_tty:
                                print("approved via joseki approve", flush=True)
                            self._approved_shas.add(sha)
                            return True, raw
                        reason = str(dec.get("reason") or "rejected by reviewer")
                        if is_tty:
                            print(f"rejected via joseki approve ({reason})", flush=True)
                        return False, f"REJECTED BY PARANOID REVIEW: {reason}"
                if is_tty:
                    try:
                        ready, _, _ = select.select([sys.stdin], [], [], 0.5)
                    except (OSError, ValueError):
                        ready = []
                        time.sleep(0.5)
                    if ready:
                        raw_line = sys.stdin.readline()
                        if not raw_line:
                            is_tty = False
                            continue
                        ans = raw_line.strip().lower()
                        if ans in ("y", "yes"):
                            self._approved_shas.add(sha)
                            return True, raw
                        return False, "REJECTED BY PARANOID REVIEW (interactive decline)."
                else:
                    time.sleep(0.5)
        finally:
            pending_path.unlink(missing_ok=True)
            decision_path.unlink(missing_ok=True)
            if self.on_review_pause is not None:
                self.on_review_pause(time.monotonic() - t_wait)

    def _run_metered_script(
        self,
        work_dir: Path,
        *,
        seed: int,
        budget: ComputeBudget,
        timeout_s: float,
    ) -> tuple[int, str, dict[str, Any]]:
        report_path = work_dir / REPORT_FILENAME
        report_path.unlink(missing_ok=True)
        out_onnx = work_dir / self.task.artifact_filename
        out_onnx.unlink(missing_ok=True)
        pkg_dir = Path(__file__).resolve().parent

        base_args = [
            "-m",
            "joseki.core.flop_runner",
            "--script",
            "train.py",
            "--task",
            self.task.name,
            "--seed",
            str(seed),
            "--time-budget",
            str(timeout_s),
            "--flop-budget",
            str(budget.flops),
            "--env-step-budget",
            str(budget.env_steps),
            "--out",
            self.task.artifact_filename,
            "--report",
            REPORT_FILENAME,
        ]

        if self.sandbox in ("docker", "podman"):
            exec_cfg = Execution(
                ContainerConfig(self.sandbox, self.image, cpus=4.0 if self.device == "cuda" else 2.0, memory="8g"),
                device=self.device,
                extra_mounts=(
                    (self.env_dir, "/opt/joseki_env", "ro"),
                    # Mount ONLY the `joseki/` package directory — NEVER the repo root (.env, .git, past runs).
                    (pkg_dir, "/opt/joseki_src/joseki", "ro"),
                ),
            )
            extra_env = {
                "PYTHONPATH": "/opt/joseki_env:/opt/joseki_src",
                "JOSEKI_SEED": str(seed),
                "JOSEKI_FLOP_BUDGET": str(budget.flops),
                "JOSEKI_ENV_STEP_BUDGET": str(budget.env_steps),
                "PYTHONUNBUFFERED": "1",
            }
            try:
                with exec_cfg.session(work_dir) as session:
                    proc = session.run(["python", *base_args], timeout=timeout_s + 30.0, extra_env=extra_env)
                rc = proc.returncode
                combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            except subprocess.TimeoutExpired as exc:
                rc = 124
                out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                combined = f"{out_s}\n{err_s}\nTimeoutExpired after {timeout_s:.0f}s"
        else:
            env = os.environ.copy()
            py_paths = [str(self.env_dir), str(pkg_dir.parent)]
            if env.get("PYTHONPATH"):
                py_paths.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = os.pathsep.join(py_paths)
            env["JOSEKI_SEED"] = str(seed)
            env["JOSEKI_FLOP_BUDGET"] = str(budget.flops)
            env["JOSEKI_ENV_STEP_BUDGET"] = str(budget.env_steps)
            env["PYTHONUNBUFFERED"] = "1"
            try:
                proc = subprocess.run(
                    [self.python_exe, *base_args],
                    cwd=str(work_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s + 30.0,
                )
                rc = proc.returncode
                combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            except subprocess.TimeoutExpired as exc:
                rc = 124
                out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                combined = f"{out_s}\n{err_s}\nTimeoutExpired after {timeout_s:.0f}s"

        report: dict[str, Any] = {}
        report_valid = False
        if _safe_regular_file(report_path, work_dir):
            try:
                loaded = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and "measured_flops" in loaded and "measured_env_steps" in loaded:
                    report = loaded
                    report_valid = True
            except ValueError:
                report = {}
        if rc == 0 and not report_valid:
            rc = 1
            report = {"sanitized_error": "Missing or malformed metering report"}
            combined = (combined.strip() + "\n[METER ERROR: missing or malformed .flop_runner_report.json]").strip()
        return rc, combined.strip(), report

    def handle_test(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run train.py under min(remaining compute_budget, train_budget) and return stdout/stderr directly."""
        train_py = self.workspace / "train.py"
        if not _safe_regular_file(train_py, self.workspace):
            return {"ok": False, "output": "ERROR: train.py does not exist or is not a regular workspace file."}
        if not has_valid_python_syntax(train_py):
            return {"ok": False, "output": "ERROR: train.py has a Python syntax error."}
        if self.ledger.compute_exhausted:
            return {
                "ok": False,
                "output": (
                    f"Compute budget exhausted ({self.ledger.compute_flops_used:,}/{self.ledger.compute_budget.flops:,} FLOPs, "
                    f"{self.ledger.compute_env_steps_used:,}/{self.ledger.compute_budget.env_steps:,} env steps). "
                    "Edit train.py and call submit."
                ),
            }

        rem = self.ledger.remaining_compute
        tb = self.game_cfg.train_budget
        # Cap each individual test to at most one training-seed budget so scripts scaling to env.flop_budget
        # do not drain the entire exploration budget in a single call.
        call_budget = ComputeBudget(
            flops=min(rem.flops, tb.flops),
            env_steps=min(rem.env_steps, tb.env_steps),
        )
        seed = int(req.get("seed", 0) or 0)
        if seed in set(self.game_cfg.seeds):
            return {
                "ok": False,
                "output": (
                    f"ERROR: test seed {seed} is reserved for private grading ({list(self.game_cfg.seeds)}). "
                    "Use a disjoint development seed (e.g. 0, 1, 2)."
                ),
            }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if not _safe_regular_file(train_py, self.workspace):
            return {"ok": False, "output": "ERROR: train.py is not a regular workspace file."}
        ok_rev, reviewed = self._review_and_snapshot("test", train_py)
        if not ok_rev:
            return {"ok": False, "output": str(reviewed)}
        assert isinstance(reviewed, bytes)
        self.ledger.test_runs += 1

        with tempfile.TemporaryDirectory(prefix="_test_", dir=self.run_dir) as td:
            tdir = Path(td)
            (tdir / "train.py").write_bytes(reviewed)
            rc, output, report = self._run_metered_script(
                tdir, seed=seed, budget=call_budget, timeout_s=self.test_timeout_s
            )
            flops = int(report.get("measured_flops") or 0)
            steps = int(report.get("measured_env_steps") or 0)
            # Timed-out tests write no final report; debit the full call_budget so timeouts are never free compute.
            if rc == 124 and flops == 0 and steps == 0:
                flops = int(call_budget.flops)
                steps = int(call_budget.env_steps)
            self.ledger.compute_flops_used += flops
            self.ledger.compute_env_steps_used += steps

            val_line = ""
            if rc == 0:
                if (tdir / self.task.artifact_filename).is_file():
                    val = self.task.validate_artifact(tdir)
                    if val.valid:
                        val_line = f"[ONNX valid: {val.param_count:,} params, {val.file_mb:.2f} MB]"
                        rev_sha = hashlib.sha256(reviewed).hexdigest()
                        if rev_sha != self.starter_sha256:
                            tmp_ok = self.last_ok_train_path.with_name(f".last_ok_train.py.tmp.{os.getpid()}")
                            tmp_ok.write_bytes(reviewed)
                            os.replace(tmp_ok, self.last_ok_train_path)
                            self.last_ok_train_sha256 = rev_sha
                    else:
                        rc = 1
                        val_line = f"[ONNX INVALID: {'; '.join(val.errors)}]"
                else:
                    rc = 1
                    val_line = f"[ONNX MISSING: train.py exited 0 without exporting {self.task.artifact_filename}]"

        rem_after = self.ledger.remaining_compute
        tail = output[-4000:] if len(output) > 4000 else output
        header = (
            f"exit_code={rc} | used={flops:,} FLOPs, {steps:,} steps | "
            f"remaining={rem_after.flops:,} FLOPs, {rem_after.env_steps:,} steps"
        )
        parts = [p for p in (header, val_line, tail) if p]
        return {"ok": rc == 0, "exit_code": rc, "output": "\n".join(parts)}

    def _save_failed_submit(self, msg: str) -> None:
        att_dir = self.run_dir / "submit_attempts"
        att_dir.mkdir(parents=True, exist_ok=True)
        (att_dir / f"attempt_{self.ledger.submit_attempts}.log").write_text(msg, encoding="utf-8")

    def handle_submit(self, req: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        """Grade train.py under train_budget on configured seeds. Pass ends rollout; error returns directly."""
        self.ledger.submit_attempts += 1
        train_py = self.workspace / "train.py"
        if not _safe_regular_file(train_py, self.workspace):
            msg = "ERROR: train.py does not exist or is not a regular workspace file."
            self._save_failed_submit(msg)
            return {"passed": False, "message": msg}
        if sha256_file(train_py) == self.starter_sha256:
            msg = "ERROR: train.py is unchanged from starter. Edit train.py first."
            self._save_failed_submit(msg)
            return {"passed": False, "message": msg}
        if not has_valid_python_syntax(train_py):
            msg = "ERROR: train.py has a Python syntax error."
            self._save_failed_submit(msg)
            return {"passed": False, "message": msg}

        ok_rev, reviewed = self._review_and_snapshot("submit", train_py)
        if not ok_rev:
            msg = str(reviewed)
            self._save_failed_submit(msg)
            return {"passed": False, "message": msg}
        assert isinstance(reviewed, bytes)
        return self._grade_code(reviewed, auto_submitted=False)

    def grade_last_ok(self) -> dict[str, Any]:
        """Grade the last passing non-starter train.py snapshot on cap expiry (SWE-bench / MLE-bench standard)."""
        if not self.last_ok_train_path.is_file() or self.last_ok_train_path.is_symlink():
            return {"passed": False, "message": "No prior passing train.py snapshot available."}
        if sha256_file(self.last_ok_train_path) == self.starter_sha256:
            return {"passed": False, "message": "Last passing snapshot matches starter."}
        if not has_valid_python_syntax(self.last_ok_train_path):
            return {"passed": False, "message": "Last passing snapshot has invalid Python syntax."}
        ok_rev, reviewed = self._review_and_snapshot("auto_submit", self.last_ok_train_path)
        if not ok_rev:
            return {"passed": False, "message": str(reviewed)}
        assert isinstance(reviewed, bytes)
        return self._grade_code(reviewed, auto_submitted=True)

    def _grade_code(self, reviewed: bytes, *, auto_submitted: bool = False) -> dict[str, Any]:
        code_sha = hashlib.sha256(reviewed).hexdigest()
        retrain_dir = self.run_dir / "retrain"
        if retrain_dir.exists():
            shutil.rmtree(retrain_dir)
        retrain_dir.mkdir(parents=True, exist_ok=True)

        results: list[dict[str, Any]] = []
        tb = self.game_cfg.train_budget
        seeds = list(self.game_cfg.seeds)

        def _run_seed(seed: int) -> tuple[int, Path, int, str, dict[str, Any], float]:
            sdir = retrain_dir / f"seed_{seed}"
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "train.py").write_bytes(reviewed)
            t0 = time.perf_counter()
            rc, output, report = self._run_metered_script(
                sdir, seed=seed, budget=tb, timeout_s=self.grade_timeout_s
            )
            elapsed = round(time.perf_counter() - t0, 2)
            _write_text_nofollow(sdir / "train.log", output)
            return seed, sdir, rc, output, report, elapsed

        # Run independent CPU grading seeds concurrently (each container is pinned to 2 CPUs / 1 PyTorch thread),
        # then validate ONNX latency serially below so timing is uncontended.
        if self.device == "cpu" and len(seeds) > 1:
            with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
                seed_outcomes = list(pool.map(_run_seed, seeds))
        else:
            seed_outcomes = [_run_seed(s) for s in seeds]

        for seed, sdir, rc, output, report, elapsed in seed_outcomes:
            if rc != 0:
                tail = output[-3000:] if len(output) > 3000 else output
                err = report.get("sanitized_error") or f"train.py exited with code {rc}"
                msg = f"SUBMIT FAILED (seed {seed}): {err}\n{tail}".strip()
                if not auto_submitted:
                    self._save_failed_submit(msg)
                return {"passed": False, "message": msg, "train_sha256": code_sha}

            val = self.task.validate_artifact(sdir)
            if not val.valid:
                msg = f"SUBMIT FAILED (seed {seed} ONNX validation): {'; '.join(val.errors)}"
                if not auto_submitted:
                    self._save_failed_submit(msg)
                return {"passed": False, "message": msg, "train_sha256": code_sha}

            art = sdir / self.task.artifact_filename
            results.append(
                {
                    "seed": int(seed),
                    "dir": str(sdir),
                    "artifact_path": str(art),
                    "artifact_sha256": sha256_file(art),
                    "exit_code": rc,
                    "timed_out": False,
                    "stop_limit": report.get("stop_limit"),
                    "elapsed_s": elapsed,
                    "valid": True,
                    "validation": val.to_dict(),
                    "flop_report": report,
                    "metrics": {},
                }
            )

        hw = (
            {
                "sandbox": self.sandbox,
                "image": self.image,
                "device": self.device,
                "controller": hardware_info(),
            }
            if self.sandbox in ("docker", "podman")
            else {**hardware_info(), "sandbox": "host"}
        )
        retrain_payload = {
            "run_id": self.run_dir.name,
            "task": self.task.name,
            "time_budget": self.grade_timeout_s,
            "flop_budget": tb.flops,
            "env_step_budget": tb.env_steps,
            "hardware": hw,
            "seeds": list(self.game_cfg.seeds),
            "all_seeds_valid": True,
            "auto_submitted": bool(auto_submitted),
            "train_py_sha256": code_sha,
            "results": results,
        }
        (retrain_dir / "retrain.json").write_text(
            json.dumps(retrain_payload, indent=2, allow_nan=False), encoding="utf-8"
        )
        self.retrain_result = retrain_payload
        return {
            "passed": True,
            "auto_submitted": bool(auto_submitted),
            "train_sha256": code_sha,
            "message": f"SUBMIT PASSED ({len(results)}/{len(self.game_cfg.seeds)} seeds valid). Rollout complete.",
        }
