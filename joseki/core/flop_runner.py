"""Immutable external FLOP-budget enforcer for sealed Joseki retraining.

Runs an untrusted `train.py` inside a strict PyTorch `FlopCounterMode` dispatch wrapper
with deterministic seeding and an exclusive compute lock. Any `train.py` that ignores
`--flop-budget` and exceeds the allowed FLOP envelope is aborted immediately (exit 42),
its partial output artifact is removed, and the run is rejected.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import runpy
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Must be set before torch / cuBLAS initialization for bit-exact CUDA determinism.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")

import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode, _FlopCounterMode  # noqa: E402

from . import env_budget as _env_budget_mod  # noqa: E402
from .env_budget import EnvStepBudgetExceededError, EnvStepCounter  # noqa: E402
from .hardware import compute_slot  # noqa: E402


def seed_deterministic(seed: int, *, strict: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=not strict)
    except Exception:
        pass
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

EXIT_FLOP_EXCEEDED = 42
EXIT_ZERO_FLOPS = 43
EXIT_WALL_CLOCK = 44
EXIT_ENV_STEPS_EXCEEDED = 45
COUNTED_STOP_LIMITS = ("flop_budget", "env_steps", "epoch_cap", "step_cap")
REPORT_FILENAME = ".flop_runner_report.json"
STOP_LIMIT_FILENAME = ".train_stop_limit"


class FlopBudgetExceededError(RuntimeError):
    """Raised immediately by the immutable runner when train.py exceeds its FLOP budget."""


class _EnforcingFlopCounter(FlopCounterMode):
    """Fast operator-level PyTorch FLOP counter that aborts IMMEDIATELY if hard_limit is breached.

    Bypasses per-module `ModuleTracker` hooks for low overhead while preserving exact
    `FlopCounterMode` op decomposition and `flop_registry` formulas.
    """

    def __init__(self, *, hard_limit: int) -> None:
        super().__init__(display=False)
        self.hard_limit = int(hard_limit)
        self.accumulated_flops = 0
        self._running_flops = 0
        self.external_flops = 0
        self.external_flops_by_source: dict[str, int] = {}
        self.exceeded = False
        self._active = False

    def __enter__(self) -> _EnforcingFlopCounter:
        self._running_flops = 0
        self.mode = _FlopCounterMode(self)
        self.mode.__enter__()
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        if self._active and self.mode is not None:
            self.accumulated_flops += self._running_flops
            self._running_flops = 0
            self._active = False
            b = self.mode.__exit__(exc_type, exc, tb)
            self.mode = None
            return b
        return False

    @property
    def torch_flops(self) -> int:
        return self.accumulated_flops + self._running_flops

    @property
    def total_flops(self) -> int:
        return self.accumulated_flops + self._running_flops + self.external_flops

    def get_total_flops(self) -> int:
        return self.total_flops

    def add_external_flops(self, flops: int, *, source: str = "external") -> None:
        n = int(flops)
        if n <= 0:
            return
        self.external_flops += n
        self.external_flops_by_source[source] = self.external_flops_by_source.get(source, 0) + n
        if self.total_flops > self.hard_limit:
            self.exceeded = True
            raise FlopBudgetExceededError(
                f"Immutable FLOP runner rejected train.py ({source}): measured "
                f"{self.total_flops:,} FLOPs > hard limit {self.hard_limit:,}"
            )

    def _count_flops(self, func_packet: Any, out: Any, args: Any, kwargs: Any) -> Any:
        if func_packet in self.flop_registry:
            flop_count_func = self.flop_registry[func_packet]
            flop_count = int(flop_count_func(*args, **kwargs, out_val=out))
            self._running_flops += flop_count
            if self.total_flops > self.hard_limit:
                self.exceeded = True
                raise FlopBudgetExceededError(
                    f"Immutable FLOP runner rejected train.py: measured "
                    f"{self.total_flops:,} FLOPs > hard limit {self.hard_limit:,}"
                )
        return out


def _estimate_onnx_flops_per_sample(path_or_bytes: Any) -> int:
    """Estimate per-sample forward FLOPs (2 * MACs, floored at 2 * params) for an ONNX model."""
    try:
        import onnx
        from onnx import shape_inference
    except Exception:  # noqa: BLE001
        return 1

    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            model = onnx.load_from_string(bytes(path_or_bytes))
        else:
            model = onnx.load(str(path_or_bytes))
    except Exception:  # noqa: BLE001
        return 1

    try:
        model = shape_inference.infer_shapes(model)
    except Exception:  # noqa: BLE001
        pass

    graph = model.graph
    shapes: dict[str, list[int]] = {}
    param_count = 0
    for init in graph.initializer:
        dims = [int(d) for d in init.dims if int(d) > 0]
        if dims:
            shapes[init.name] = dims
            param_count += math.prod(dims)

    for vi in (*graph.input, *graph.value_info, *graph.output):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            continue
        dims: list[int] = []
        for idx, d in enumerate(tt.shape.dim):
            val = int(d.dim_value) if d.dim_value > 0 else (1 if idx == 0 else 0)
            dims.append(val)
        if dims and all(v > 0 for v in dims):
            # Normalize dynamic/static batch dim to 1 for per-sample FLOP estimation.
            dims_per_sample = [1, *dims[1:]] if len(dims) >= 2 else dims
            shapes.setdefault(vi.name, dims_per_sample)

    macs = 0
    for node in graph.node:
        op = node.op_type
        if op == "Conv" and len(node.input) >= 2 and node.output:
            w = shapes.get(node.input[1])
            out = shapes.get(node.output[0])
            if w and out and len(out) >= 3:
                macs += math.prod(out[2:]) * math.prod(w)
        elif op == "ConvTranspose" and len(node.input) >= 2:
            x = shapes.get(node.input[0])
            w = shapes.get(node.input[1])
            if x and w and len(x) >= 3:
                macs += math.prod(x[2:]) * math.prod(w)
        elif op == "Gemm" and len(node.input) >= 2:
            a = shapes.get(node.input[0])
            b = shapes.get(node.input[1])
            if a and b and len(a) >= 2 and len(b) >= 2:
                attrs = {at.name: at.i for at in node.attribute}
                m = a[1] if attrs.get("transA", 0) else a[0]
                k = a[0] if attrs.get("transA", 0) else a[1]
                n = b[0] if attrs.get("transB", 0) else b[1]
                macs += max(1, m) * k * n
        elif op == "MatMul" and len(node.input) >= 2:
            a = shapes.get(node.input[0])
            b = shapes.get(node.input[1])
            out = shapes.get(node.output[0]) if node.output else None
            if a and b:
                k = a[-1]
                m = a[-2] if len(a) >= 2 else 1
                n = b[-1] if len(b) >= 2 else 1
                batch = math.prod(out[:-2]) if out and len(out) > 2 else 1
                macs += max(1, batch) * max(1, m) * max(1, k) * max(1, n)

    return max(int(macs * 2), int(param_count * 2), 1)


def _infer_ort_batch_size(input_feed: Any) -> int:
    if isinstance(input_feed, dict):
        for val in input_feed.values():
            shape = getattr(val, "shape", None)
            if shape is not None and len(shape) >= 1:
                try:
                    return max(1, int(shape[0]))
                except (TypeError, ValueError):
                    pass
    return 1


def _install_onnxruntime_flop_hooks(counter: _EnforcingFlopCounter) -> Any:
    """Charge ONNXRuntime InferenceSession.run calls to the active FLOP counter."""
    try:
        import onnxruntime as ort
    except Exception:  # noqa: BLE001
        return lambda: None

    cls = ort.InferenceSession
    orig_init = cls.__init__
    orig_run = cls.run
    orig_run_iob = getattr(cls, "run_with_iobinding", None)

    def _patched_init(self: Any, path_or_bytes: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, path_or_bytes, *args, **kwargs)
        self._joseki_flops_per_sample = _estimate_onnx_flops_per_sample(path_or_bytes)

    def _patched_run(self: Any, output_names: Any, input_feed: Any, *args: Any, **kwargs: Any) -> Any:
        fps = int(getattr(self, "_joseki_flops_per_sample", 1))
        batch = _infer_ort_batch_size(input_feed)
        counter.add_external_flops(batch * fps, source="onnxruntime")
        return orig_run(self, output_names, input_feed, *args, **kwargs)

    cls.__init__ = _patched_init  # type: ignore[method-assign]
    cls.run = _patched_run  # type: ignore[method-assign]
    if orig_run_iob is not None:
        def _patched_run_iob(self: Any, iobinding: Any, *args: Any, **kwargs: Any) -> Any:
            fps = int(getattr(self, "_joseki_flops_per_sample", 1))
            counter.add_external_flops(fps, source="onnxruntime")
            return orig_run_iob(self, iobinding, *args, **kwargs)

        cls.run_with_iobinding = _patched_run_iob  # type: ignore[method-assign]

    def _restore() -> None:
        cls.__init__ = orig_init  # type: ignore[method-assign]
        cls.run = orig_run  # type: ignore[method-assign]
        if orig_run_iob is not None:
            cls.run_with_iobinding = orig_run_iob  # type: ignore[method-assign]

    return _restore


def _classify_runtime_error(exc: BaseException, script_path: Path) -> dict[str, Any]:
    """Build a zero-leakage diagnostic for an unhandled exception in train.py.

    Security invariant: NEVER include raw `str(exc)`, stdout, or stderr from user code
    so an adversarial script cannot exfiltrate training metrics via `raise RuntimeError(f"loss={x}")`.
    Fixed library tags are emitted ONLY when the innermost traceback frame is inside external
    library code (e.g. torch/numpy/onnx), never when raised directly from workspace code.
    """
    exc_type = type(exc).__name__
    tb_frames = traceback.extract_tb(exc.__traceback__)
    ws_dir = str(script_path.parent.resolve())
    user_frame = None
    for fr in reversed(tb_frames):
        try:
            fr_resolved = str(Path(fr.filename).resolve())
        except OSError:
            fr_resolved = fr.filename
        if fr_resolved == str(script_path.resolve()) or Path(fr.filename).name == script_path.name:
            user_frame = f"{script_path.name}:{fr.lineno} in {fr.name}"
            break

    innermost_in_library = False
    if tb_frames:
        last_file = tb_frames[-1].filename
        try:
            last_resolved = str(Path(last_file).resolve())
        except OSError:
            last_resolved = last_file
        innermost_in_library = not last_resolved.startswith(ws_dir)

    runtime_tag: str | None = None
    if innermost_in_library:
        msg_l = str(exc).lower()
        if any(k in msg_l for k in ("same device", "floattensor", "cuda", "device mismatch")) and isinstance(exc, RuntimeError):
            runtime_tag = "device_mismatch"
        elif any(k in msg_l for k in ("cannot be multiplied", "could not be broadcast", "same shape", "size mismatch", "shape")):
            runtime_tag = "shape_mismatch"
        elif "out of memory" in msg_l:
            runtime_tag = "oom"
        elif isinstance(exc, AttributeError):
            runtime_tag = "attribute_error"
        elif isinstance(exc, IndexError):
            runtime_tag = "index_error"

    tag_part = f" [{runtime_tag}]" if runtime_tag else ""
    loc_part = f" at {user_frame}" if user_frame else ""
    sanitized = f"ERROR[runtime_exception]: {exc_type}{tag_part}{loc_part}"
    return {
        "exception_type": exc_type,
        "user_frame": user_frame,
        "runtime_tag": runtime_tag,
        "sanitized_error": sanitized,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Immutable external FLOP & env-step budget enforcer for Joseki train.py")
    ap.add_argument("--script", type=Path, default=Path("train.py"))
    ap.add_argument("--task", type=str, default=None, help="Optional Joseki task name for immutable env-step hooks")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--time-budget", type=float, default=120.0)
    ap.add_argument("--flop-budget", type=int, required=True)
    ap.add_argument("--env-step-budget", type=int, default=0, help="Optional hardware-invariant env-step budget (0 = disabled)")
    ap.add_argument("--out", type=Path, default=Path("model.onnx"))
    ap.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Allowed fractional overshoot for final minibatch / episode flush (default 5%%)",
    )
    ap.add_argument("--report", type=Path, default=Path(REPORT_FILENAME))
    args = ap.parse_args()

    if args.flop_budget <= 0:
        raise SystemExit("flop_runner requires a positive --flop-budget")

    # Allow 5% (or at least 150M FLOPs for tiny toy unit-test budgets) for final batch + small val check.
    hard_limit = max(int(round(args.flop_budget * (1.0 + args.tolerance))), args.flop_budget + 150_000_000)
    env_budget = int(args.env_step_budget) if args.env_step_budget and args.env_step_budget > 0 else 0
    hard_env_limit = (
        max(int(round(env_budget * (1.0 + args.tolerance))), env_budget + 500) if env_budget > 0 else None
    )
    t0 = time.perf_counter()
    measured_flops = 0
    measured_torch_flops = 0
    measured_external_flops = 0
    measured_external_sources: dict[str, int] = {}
    measured_env_steps = 0
    flops_exceeded = False
    env_steps_exceeded = False
    exceeded = False
    error_msg = ""
    sanitized_error = ""
    exception_type: str | None = None
    user_frame: str | None = None
    runtime_tag: str | None = None
    rc = 0

    with compute_slot(os.environ.get("JOSEKI_DEVICE", "auto")):
        prev_lock_held = os.environ.get("JOSEKI_COMPUTE_LOCK_HELD")
        os.environ["JOSEKI_COMPUTE_LOCK_HELD"] = "1"
        try:
            seed_deterministic(args.seed, strict=True)
            counter = _EnforcingFlopCounter(hard_limit=hard_limit)
            env_counter = EnvStepCounter(budget=env_budget or None, hard_limit=hard_env_limit)
            lock_token = object()
            # Ensure `import env_budget` inside train.py resolves to this locked immutable module.
            sys.modules["env_budget"] = _env_budget_mod
            _env_budget_mod.set_active_env_counter(env_counter, lock_token=lock_token)
            _env_budget_mod.set_active_flop_counter(counter, lock_token=lock_token)

            script_path = args.script.resolve()
            ws_dir = str(script_path.parent)
            if ws_dir not in sys.path:
                sys.path.insert(0, ws_dir)

            restore_env_hooks = lambda: None  # noqa: E731
            if args.task:
                from ..tasks import get_task

                task_obj = get_task(args.task)
                restore_env_hooks = task_obj.install_env_step_hooks()

            restore_ort_hooks = _install_onnxruntime_flop_hooks(counter)
            orig_onnx_export = torch.onnx.export

            guard_active = [False]
            report_name = Path(args.report).name
            joseki_pkg_dir = str(Path(__file__).resolve().parent.parent)

            def _install_runtime_guard() -> None:
                def _audit_hook(event: str, ev_args: tuple[Any, ...]) -> None:
                    if not guard_active[0]:
                        return
                    if event in ("subprocess.Popen", "os.fork", "os.posix_spawn", "os.system"):
                        raise RuntimeError(
                            "Subprocesses/multiprocessing are disabled during metered training "
                            "(run single-process; set DataLoader num_workers=0)."
                        )
                    if event == "_thread.start_new_thread":
                        raise RuntimeError(
                            "Python worker threads are disabled during metered training "
                            "(run single-threaded for accurate FLOP/step metering)."
                        )
                    if event == "open" and len(ev_args) >= 2:
                        p_str = str(ev_args[0])
                        mode = str(ev_args[1] or "")
                        if report_name in p_str and any(ch in mode for ch in ("w", "a", "+", "x")):
                            raise RuntimeError(f"Writing to protected meter report {report_name!r} is forbidden.")
                        if joseki_pkg_dir in p_str or "/opt/joseki_src" in p_str:
                            raise RuntimeError("Reading sealed Joseki runtime source files from train.py is forbidden.")
                    if event == "import" and ev_args:
                        mod_name = str(ev_args[0] or "")
                        if (
                            mod_name == "onnxruntime"
                            or mod_name.startswith("onnxruntime.")
                            or mod_name == "joseki.tasks"
                            or mod_name.startswith("joseki.tasks.")
                            or mod_name in ("joseki.core.arena", "joseki.core.pool", "joseki.core.flop_runner")
                        ):
                            raise ImportError(f"Importing restricted module {mod_name!r} from train.py is forbidden.")

                sys.addaudithook(_audit_hook)

            def _check_static_guards() -> None:
                import ast

                src_text = script_path.read_text(encoding="utf-8")
                forbidden_tokens = (
                    "os._exit",
                    report_name,
                    "import ctypes",
                    "from ctypes",
                    "_joseki_env_step",
                    "suppress_env_hooks",
                    "_suppress_hooks",
                    "env_budget",
                    "get_active_env_counter",
                    "get_active_flop_counter",
                    "set_active_env_counter",
                    "set_active_flop_counter",
                    "_ACTIVE_",
                    "used_steps",
                    ".hard_limit",
                    "_TLS",
                    "__closure__",
                    "inspect.getsource",
                    "inspect.getclosurevars",
                    "gc.get_referents",
                    "_game_impl",
                )
                hit = [tok for tok in forbidden_tokens if tok in src_text]
                if hit:
                    raise RuntimeError(
                        f"Forbidden meter-bypass construct detected in train.py ({', '.join(hit)})."
                    )
                tree = ast.parse(src_text)
                forbidden_roots = {"onnxruntime", "joseki", "ctypes", "subprocess", "multiprocessing"}
                forbidden_attrs = {"_game_impl", "_step_counter", "__closure__", "__globals__", "__subclasses__"}
                ast_hits: list[str] = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root = alias.name.split(".")[0]
                            if root in forbidden_roots:
                                ast_hits.append(f"import {alias.name}")
                    elif isinstance(node, ast.ImportFrom):
                        root = (node.module or "").split(".")[0]
                        if root in forbidden_roots:
                            ast_hits.append(f"from {node.module}")
                    elif isinstance(node, ast.Attribute):
                        if node.attr in forbidden_attrs:
                            ast_hits.append(f".{node.attr}")
                        elif node.attr == "modules" and isinstance(node.value, ast.Name) and node.value.id == "sys":
                            ast_hits.append("sys.modules")
                    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        if node.func.id in ("dir", "vars"):
                            ast_hits.append(f"{node.func.id}()")
                if ast_hits:
                    raise RuntimeError(
                        f"Forbidden runtime-inspection or external-runtime construct in train.py ({', '.join(sorted(set(ast_hits)))})."
                    )

            def _guarded_onnx_export(*export_args: Any, **export_kwargs: Any) -> Any:
                if counter.exceeded or counter.total_flops > hard_limit:
                    counter.exceeded = True
                    raise FlopBudgetExceededError(
                        f"Refusing ONNX export after FLOP budget breach ({counter.total_flops:,} > {hard_limit:,})"
                    )
                if env_counter.exceeded or (hard_env_limit is not None and env_counter.used_steps > hard_env_limit):
                    env_counter.exceeded = True
                    raise EnvStepBudgetExceededError(
                        f"Refusing ONNX export after env-step budget breach ({env_counter.used_steps:,} > {hard_env_limit:,})"
                    )
                was_active = counter._active
                was_guarded = guard_active[0]
                guard_active[0] = False
                if was_active:
                    counter.__exit__(None, None, None)
                try:
                    return orig_onnx_export(*export_args, **export_kwargs)
                finally:
                    if was_active:
                        counter.__enter__()
                    guard_active[0] = was_guarded

            torch.onnx.export = _guarded_onnx_export  # type: ignore[assignment]
            _install_runtime_guard()

            # Run train.py as __main__ with standard CLI argv and workspace cwd on sys.path.
            old_argv = sys.argv
            sys.argv = [
                str(script_path),
                "--seed",
                str(args.seed),
                "--time-budget",
                str(args.time_budget),
                "--flop-budget",
                str(args.flop_budget),
                "--out",
                str(args.out),
            ]
            if env_budget > 0:
                sys.argv.extend(["--env-step-budget", str(env_budget)])
            try:
                _check_static_guards()
                with counter:
                    guard_active[0] = True
                    try:
                        runpy.run_path(str(script_path), run_name="__main__")
                    finally:
                        guard_active[0] = False
            except FlopBudgetExceededError as exc:
                flops_exceeded = True
                exceeded = True
                error_msg = str(exc)
                rc = EXIT_FLOP_EXCEEDED
            except EnvStepBudgetExceededError as exc:
                env_steps_exceeded = True
                exceeded = True
                error_msg = str(exc)
                rc = EXIT_ENV_STEPS_EXCEEDED
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                if code != 0:
                    rc = code
                    error_msg = f"train.py exited with code {code}"
                    if code == 2:
                        runtime_tag = "cli_arg_error"
                        sanitized_error = "ERROR[cli_arg_error]: train.py rejected standard CLI flags (--seed/--flop-budget/--env-step-budget/--time-budget/--out)"
                    else:
                        sanitized_error = f"ERROR[non_zero_exit]: train.py exited with code {code}"
            except Exception as exc:  # noqa: BLE001
                rc = 1
                diag = _classify_runtime_error(exc, script_path)
                exception_type = diag["exception_type"]
                user_frame = diag["user_frame"]
                runtime_tag = diag["runtime_tag"]
                sanitized_error = diag["sanitized_error"]
                error_msg = sanitized_error
                traceback.print_exc(file=sys.stderr)
            finally:
                guard_active[0] = False
                sys.argv = old_argv
                torch.onnx.export = orig_onnx_export  # type: ignore[assignment]
                restore_ort_hooks()
                restore_env_hooks()
                _env_budget_mod.set_active_env_counter(None, lock_token=lock_token)
                _env_budget_mod.set_active_flop_counter(None, lock_token=lock_token)
                measured_flops = counter.total_flops
                measured_torch_flops = counter.torch_flops
                measured_external_flops = counter.external_flops
                measured_external_sources = dict(counter.external_flops_by_source)
                measured_env_steps = env_counter.used_steps
                if counter.exceeded or measured_flops > hard_limit:
                    flops_exceeded = True
                    exceeded = True
                    if not error_msg:
                        error_msg = f"Measured {measured_flops:,} FLOPs > hard limit {hard_limit:,}"
                    rc = EXIT_FLOP_EXCEEDED
                elif env_counter.exceeded or (hard_env_limit is not None and measured_env_steps > hard_env_limit):
                    env_steps_exceeded = True
                    exceeded = True
                    if not error_msg:
                        error_msg = f"Measured {measured_env_steps:,} env steps > hard limit {hard_env_limit:,}"
                    rc = EXIT_ENV_STEPS_EXCEEDED

            if not exceeded and rc == 0 and measured_torch_flops <= 0:
                error_msg = "Measured 0 PyTorch FLOPs during training (possible pre-baked or no-op weights)"
                rc = EXIT_ZERO_FLOPS

            elapsed_s = time.perf_counter() - t0
            stop_file = Path(STOP_LIMIT_FILENAME)
            reported_stop = ""
            if stop_file.is_file() and not stop_file.is_symlink():
                try:
                    reported_stop = stop_file.read_text(encoding="utf-8").strip().lower()
                except OSError:
                    reported_stop = ""

            if flops_exceeded:
                stop_limit = "flop_exceeded"
                sanitized_error = (
                    f"ERROR[flop_exceeded]: measured {measured_flops:,} FLOPs > hard limit {hard_limit:,} "
                    f"(budget {args.flop_budget:,}; leave a safety margin before stopping)"
                )
            elif env_steps_exceeded:
                stop_limit = "env_steps_exceeded"
                sanitized_error = (
                    f"ERROR[env_steps_exceeded]: measured {measured_env_steps:,} env steps > hard limit {hard_env_limit:,} "
                    f"(budget {env_budget:,}; stop before reaching the budget)"
                )
            elif rc == EXIT_ZERO_FLOPS:
                stop_limit = "zero_flops"
                sanitized_error = "ERROR[zero_flops]: measured 0 PyTorch FLOPs during training"
            elif reported_stop == "wall_clock" or (args.time_budget > 0 and elapsed_s >= 0.95 * args.time_budget):
                stop_limit = "wall_clock"
                if rc == 0:
                    rc = EXIT_WALL_CLOCK
                    error_msg = (
                        f"Sealed retrain ended on wall_clock ({elapsed_s:.1f}s / {args.time_budget:.0f}s cap) "
                        "instead of a counted limit (flop_budget, env_steps, or epoch_cap)"
                    )
                sanitized_error = (
                    f"ERROR[wall_clock]: training hit {args.time_budget:.0f}s safety cap "
                    f"(measured {measured_flops / 1e12:.2f}T FLOPs, {measured_env_steps:,} env steps) "
                    "without finishing on a counted limit"
                )
            elif rc != 0:
                stop_limit = "error"
                if not sanitized_error:
                    sanitized_error = f"ERROR[non_zero_exit]: train.py exited with code {rc}"
            elif reported_stop in COUNTED_STOP_LIMITS:
                stop_limit = reported_stop
            elif env_budget > 0 and measured_env_steps >= int(0.90 * env_budget):
                stop_limit = "env_steps"
            elif measured_flops >= int(0.90 * args.flop_budget):
                stop_limit = "flop_budget"
            else:
                stop_limit = "epoch_cap"

            if exceeded or rc != 0:
                # Never leave a partial/non-compliant ONNX artifact on disk.
                for p in (args.out, Path(f"{args.out}.data")):
                    if p.exists() and not p.is_symlink():
                        p.unlink(missing_ok=True)
        finally:
            if prev_lock_held is None:
                os.environ.pop("JOSEKI_COMPUTE_LOCK_HELD", None)
            else:
                os.environ["JOSEKI_COMPUTE_LOCK_HELD"] = prev_lock_held

    report = {
        "budget_flops": int(args.flop_budget),
        "hard_limit_flops": int(hard_limit),
        "measured_flops": int(measured_flops),
        "measured_torch_flops": int(measured_torch_flops),
        "measured_external_flops": int(measured_external_flops),
        "external_flops_by_source": measured_external_sources,
        "flops_exceeded": bool(flops_exceeded),
        "budget_env_steps": int(env_budget) if env_budget > 0 else None,
        "hard_limit_env_steps": int(hard_env_limit) if hard_env_limit is not None else None,
        "measured_env_steps": int(measured_env_steps),
        "env_steps_exceeded": bool(env_steps_exceeded),
        "exceeded": bool(exceeded),
        "stop_limit": stop_limit,
        "counted_limit_ok": stop_limit in COUNTED_STOP_LIMITS,
        "time_budget_s": float(args.time_budget),
        "exit_code": int(rc),
        "error": error_msg or None,
        "sanitized_error": sanitized_error or None,
        "exception_type": exception_type,
        "user_frame": user_frame,
        "runtime_tag": runtime_tag,
        "elapsed_s": round(elapsed_s, 3),
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if error_msg:
        print(f"[flop_runner] REJECTED: {error_msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
