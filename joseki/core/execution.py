"""Workspace execution for training, retraining and external agent processes."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .hardware import compute_slot, cpu_name, gpu_gate_host, holds_compute_slot


@dataclass(frozen=True)
class ContainerConfig:
    engine: str = "docker"
    image: str = "joseki-runtime"
    cpus: float | None = None
    memory: str | None = None


def host_environment(home: str, device: str) -> dict[str, str]:
    paths = [str(Path(sys.executable).parent)]
    paths.extend(p for p in os.get_exec_path() if os.path.isabs(p))
    env = {
        "PATH": os.pathsep.join(paths),
        "HOME": home,
        "PYTHONUNBUFFERED": "1",
        "LANG": "C.UTF-8",
        "JOSEKI_DEVICE": device,
    }
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "SLURM_JOB_ID",
        "SLURM_STEP_ID",
        "JOSEKI_USE_SLURM",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "PRIME_AGENT_KERNEL_PYTHON",
        "TMUX_TMPDIR",
        "JOSEKI_EXCLUSIVE_GPU_LOCK",
        "JOSEKI_LOCK_WAIT_FILE",
        "CUBLAS_WORKSPACE_CONFIG",
    ):
        if key in os.environ:
            env[key] = os.environ[key]
    gate = gpu_gate_host(device)
    if gate:
        env["JOSEKI_GPU_GATE"] = gate
    if holds_compute_slot():
        env["JOSEKI_COMPUTE_LOCK_HELD"] = "1"
    return env


def format_slurm_time(seconds: float) -> str:
    """Format a stage duration in seconds as Slurm HH:MM:SS (minimum 5 minutes)."""
    total = max(300, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def should_use_slurm_gpu(device: str, *, container: ContainerConfig | None, env: dict[str, str] | None = None) -> bool:
    """Return True when a GPU stage should be launched via `srun --gres=gpu:1`.

    Never allocates a GPU for CPU-only stages, and never nests a second `srun`
    allocation if this process already owns one (`SLURM_JOB_ID` is set).
    """
    if container is not None or device != "cuda":
        return False
    check_env = env if env is not None else os.environ
    mode = str(check_env.get("JOSEKI_USE_SLURM", "auto")).strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if check_env.get("SLURM_JOB_ID") or check_env.get("JOSEKI_GPU_GATE") or gpu_gate_host(device):
        return False
    return shutil.which("srun") is not None


def wrap_slurm_gpu_argv(
    argv: list[str],
    *,
    time_limit_s: float = 7200.0,
    meta_file: Path | None = None,
) -> list[str]:
    """Wrap a command with `srun --gres=gpu:1 --time=HH:MM:SS` preserving exit status and start metadata."""
    srun_cmd = ["srun", "--gres=gpu:1", f"--time={format_slurm_time(time_limit_s)}"]
    if meta_file is None:
        return [*srun_cmd, *argv]
    # Write `<slurm_job_id> <workload_start_epoch>` once Slurm grants the allocation, then exec "$@" directly.
    shim = (
        'printf "%s %s\\n" "${SLURM_JOB_ID:-}" "$(date +%s.%N)" > "$JOSEKI_SLURM_META_FILE"; '
        'exec "$@"'
    )
    return [*srun_cmd, "/bin/sh", "-c", shim, "joseki-slurm", *argv]


def read_slurm_meta(meta_file: Path | None, *, submitted_epoch: float) -> tuple[str | None, float]:
    """Read `(slurm_job_id, queue_wait_seconds)` recorded by `wrap_slurm_gpu_argv`."""
    if meta_file is None or not meta_file.is_file():
        return (os.environ.get("SLURM_JOB_ID") or None), 0.0
    try:
        parts = meta_file.read_text(encoding="utf-8").strip().split()
        job_id = parts[0] if parts and parts[0] != "" else None
        started_epoch = float(parts[1]) if len(parts) >= 2 else submitted_epoch
        wait_s = max(0.0, started_epoch - submitted_epoch)
        return job_id, round(wait_s, 3)
    except (OSError, ValueError):
        return (os.environ.get("SLURM_JOB_ID") or None), 0.0


def stop_process(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


@dataclass
class Session:
    workspace: Path
    env: dict[str, str] | None
    engine: str | None = None
    name: str = ""
    device: str = "auto"

    def popen(
        self,
        argv: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        use_slurm: bool = False,
        slurm_time_limit_s: float = 7200.0,
        slurm_meta_file: Path | None = None,
        **kwargs,
    ) -> subprocess.Popen:
        env = self.env
        cmd = []
        run_argv = list(argv)
        if self.engine:
            cmd = [self.engine, "exec"]
            if kwargs.get("stdin") == subprocess.PIPE:
                cmd.append("-i")
            for key, value in (extra_env or {}).items():
                cmd.extend(["-e", f"{key}={value}"])
            cmd.append(self.name)
        else:
            env = {**(env or {}), **(extra_env or {})}
            if use_slurm and should_use_slurm_gpu(self.device, container=None, env=env):
                if slurm_meta_file is not None:
                    env["JOSEKI_SLURM_META_FILE"] = str(slurm_meta_file)
                run_argv = wrap_slurm_gpu_argv(
                    run_argv, time_limit_s=slurm_time_limit_s, meta_file=slurm_meta_file
                )
        cwd = None if self.engine else self.workspace
        return subprocess.Popen(cmd + run_argv, cwd=cwd, env=env, start_new_session=True, **kwargs)

    def run(
        self,
        argv: list[str],
        *,
        timeout: float,
        extra_env: dict[str, str] | None = None,
        use_slurm: bool = False,
        slurm_time_limit_s: float | None = None,
        slurm_meta_file: Path | None = None,
    ) -> subprocess.CompletedProcess:
        eff_slurm_time = slurm_time_limit_s if slurm_time_limit_s is not None else max(300.0, timeout + 120.0)
        proc = self.popen(
            argv,
            extra_env=extra_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            use_slurm=use_slurm,
            slurm_time_limit_s=eff_slurm_time,
            slurm_meta_file=slurm_meta_file,
        )
        try:
            # When waiting in a Slurm queue, enforce timeout only once workload starts if meta_file is tracked.
            if use_slurm and slurm_meta_file is not None and should_use_slurm_gpu(self.device, container=None, env=self.env):
                deadline: float | None = None
                while proc.poll() is None:
                    if deadline is None and slurm_meta_file.is_file():
                        deadline = time.monotonic() + max(0.0, timeout)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    time.sleep(0.1)
                out, err = proc.communicate()
            else:
                out, err = proc.communicate(timeout=timeout)
        except BaseException:
            stop_process(proc)
            raise
        return subprocess.CompletedProcess(argv, proc.returncode, out, err)

    def reap_background_procs(self) -> int:
        """Kill any lingering background processes spawned inside a persistent container session."""
        if not self.engine:
            return 0
        reaper = (
            "import os, pathlib, signal\n"
            "me = os.getpid()\n"
            "keep = {1, me}\n"
            "cur = me\n"
            "for _ in range(16):\n"
            "    try:\n"
            "        st = pathlib.Path(f'/proc/{cur}/stat').read_text()\n"
            "        ppid = int(st.rsplit(')', 1)[1].split()[1])\n"
            "        if ppid <= 1 or ppid in keep: break\n"
            "        keep.add(ppid); cur = ppid\n"
            "    except Exception:\n"
            "        break\n"
            "keepers = []\n"
            "procs = []\n"
            "for p in pathlib.Path('/proc').iterdir():\n"
            "    if not p.name.isdigit(): continue\n"
            "    pid = int(p.name)\n"
            "    if pid in keep: continue\n"
            "    try:\n"
            "        st = (p / 'stat').read_text()\n"
            "        ppid = int(st.rsplit(')', 1)[1].split()[1])\n"
            "        cmd = (p / 'cmdline').read_bytes().replace(b'\\x00', b' ').decode(errors='ignore').strip()\n"
            "        exe = os.path.realpath(str(p / 'exe'))\n"
            "        if ppid == 1 and cmd == 'sleep infinity' and exe.endswith('/sleep'):\n"
            "            keepers.append(pid)\n"
            "        procs.append(pid)\n"
            "    except Exception:\n"
            "        pass\n"
            "if keepers:\n"
            "    keep.add(min(keepers))\n"
            "killed = 0\n"
            "for pid in procs:\n"
            "    if pid in keep: continue\n"
            "    try:\n"
            "        os.kill(pid, signal.SIGKILL)\n"
            "        killed += 1\n"
            "    except Exception:\n"
            "        pass\n"
            "print(killed)\n"
        )
        try:
            res = subprocess.run(
                [self.engine, "exec", self.name, "python", "-I", "-c", reaper],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return int((res.stdout or "0").strip().splitlines()[-1]) if res.returncode == 0 else 0
        except Exception:
            return 0

    def pause(self) -> None:
        """Freeze container cgroup during LLM inference so background compute cannot advance."""
        if not self.engine:
            return
        try:
            subprocess.run([self.engine, "pause", self.name], capture_output=True, text=True, timeout=10)
        except Exception:
            pass

    def unpause(self) -> None:
        """Resume a paused container before running a tool command."""
        if not self.engine:
            return
        try:
            subprocess.run([self.engine, "unpause", self.name], capture_output=True, text=True, timeout=10)
        except Exception:
            pass


@dataclass(frozen=True)
class Execution:
    container: ContainerConfig | None = ContainerConfig()
    data_dir: Path | None = None
    device: str = "auto"
    extra_mounts: tuple[tuple[Path, str, str], ...] = ()

    def container_argv(self, workspace: Path, name: str) -> list[str]:
        config = self.container
        assert config is not None
        argv = [
            config.engine,
            "run",
            "--detach",
            "--rm",
            "--init",
            "--pull=never",
            "--name",
            name,
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-w",
            "/workspace",
            "-e",
            "HOME=/tmp/joseki-home",
            "-e",
            "PYTHONUNBUFFERED=1",
            "-e",
            f"JOSEKI_DEVICE={self.device}",
            "-v",
            f"{workspace.resolve()}:/workspace",
        ]
        if holds_compute_slot():
            argv.extend(["-e", "JOSEKI_COMPUTE_LOCK_HELD=1"])
        if config.engine == "podman":
            argv.append("--userns=keep-id")
        if config.cpus is not None:
            argv.extend(["--cpus", str(config.cpus)])
        if config.memory is not None:
            argv.extend(["--memory", str(config.memory)])
        if self.device == "cuda":
            argv.extend(["--device", "nvidia.com/gpu=all"] if config.engine == "podman" else ["--gpus", "all"])
        if self.data_dir is not None:
            data = self.data_dir.resolve(strict=True)
            if not data.is_dir() or (workspace / "data").is_symlink():
                raise ValueError("The sandbox requires a dataset directory and a plain /workspace/data mount point")
            argv.extend(["-v", f"{data}:/workspace/data:ro"])
        for src_p, dst_p, mode in self.extra_mounts:
            argv.extend(["-v", f"{src_p.resolve()}:{dst_p}:{mode}"])
        argv.extend(["--entrypoint", "/bin/sh", config.image, "-c", 'mkdir -p "$HOME" && exec sleep infinity'])
        return argv

    @contextmanager
    def session(self, workspace: Path) -> Iterator[Session]:
        if self.container is None:
            with tempfile.TemporaryDirectory(prefix="joseki-home-") as home:
                yield Session(workspace, host_environment(home, self.device), device=self.device)
            return
        name = "joseki-" + uuid.uuid4().hex
        command = self.container_argv(workspace, name)
        engine = self.container.engine
        if not shutil.which(engine):
            raise RuntimeError(f"{engine} is required for this sandbox. Install and start the engine first.")
        started = False
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise RuntimeError(f"Could not start {engine} image {self.container.image}: {result.stderr.strip()}")
            started = True
            yield Session(workspace, None, engine, name, device=self.device)
        finally:
            cleanup = subprocess.run([engine, "rm", "-f", name], capture_output=True, text=True, timeout=30)
            cleanup_err = cleanup.stderr.lower()
            if (
                started
                and cleanup.returncode
                and "no such container" not in cleanup_err
                and "already in progress" not in cleanup_err
            ):
                raise RuntimeError(f"Could not remove {engine} container {name}: {cleanup.stderr.strip()}")

    def verify_sealed_agent_session(self, session: Session) -> None:
        """Preflight check that an agent container is isolated and does NOT expose Joseki grading code."""
        if self.container is None or session.engine is None:
            raise RuntimeError("Agent execution requires an isolated container sandbox (Docker or Podman).")
        probe = (
            "import importlib.util, pathlib, sys; "
            "exposed = bool(importlib.util.find_spec('joseki')) or pathlib.Path('/opt/joseki/joseki').exists(); "
            "sys.exit(1 if exposed else 0)"
        )
        proc = session.run(["python", "-c", probe], timeout=15.0)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Security policy violation: container image {self.container.image!r} exposes the `joseki` "
                "grading package or `/opt/joseki/joseki`. Rebuild the agent image without copying `joseki/`."
            )

    def run_timed(
        self,
        workspace: Path,
        argv: list[str],
        *,
        timeout: float,
        use_slurm: bool = True,
        slurm_meta_file: Path | None = None,
    ) -> tuple[subprocess.CompletedProcess, float, float]:
        """Run argv in a fresh session and return (proc, compute_seconds, overhead_plus_queue_seconds)."""
        t_total = time.monotonic()
        submit_epoch = time.time()
        own_meta = slurm_meta_file is None and use_slurm and should_use_slurm_gpu(self.device, container=self.container)
        meta_path = slurm_meta_file
        if own_meta:
            meta_path = Path(tempfile.gettempdir()) / f"joseki-slurm-{uuid.uuid4().hex}.meta"
        try:
            with compute_slot(self.device, legacy=False), self.session(workspace) as session:
                t_cmd = time.monotonic()
                proc = session.run(
                    argv,
                    timeout=max(0.0, timeout),
                    use_slurm=use_slurm,
                    slurm_meta_file=meta_path,
                )
                wall_cmd = time.monotonic() - t_cmd
            _, queue_wait_s = read_slurm_meta(meta_path, submitted_epoch=submit_epoch)
            cmd_elapsed = max(0.0, wall_cmd - queue_wait_s)
            total_elapsed = time.monotonic() - t_total
            overhead = max(0.0, total_elapsed - cmd_elapsed)
            return proc, cmd_elapsed, overhead
        finally:
            if own_meta and meta_path is not None:
                meta_path.unlink(missing_ok=True)

    def run(
        self,
        workspace: Path,
        argv: list[str],
        *,
        timeout: float,
        use_slurm: bool = True,
        slurm_meta_file: Path | None = None,
    ) -> subprocess.CompletedProcess:
        # A fresh container per command also stops descendants before the next model turn.
        proc, _, _ = self.run_timed(
            workspace, argv, timeout=timeout, use_slurm=use_slurm, slurm_meta_file=slurm_meta_file
        )
        return proc

    @property
    def python(self) -> str:
        return "python" if self.container else sys.executable

    def describe(self, workspace: Path) -> dict:
        source = Path(__file__).with_name("hardware.py").read_text()
        with compute_slot(self.device, legacy=False), self.session(workspace) as session:
            proc = session.run([self.python, "-I", "-c", source], timeout=60)
            if proc.returncode:
                raise RuntimeError(f"Training hardware check failed: {proc.stderr.strip()}")
            info = json.loads(proc.stdout)
            if self.container:
                image_id = subprocess.check_output(
                    [self.container.engine, "inspect", "--format", "{{.Image}}", session.name], text=True
                ).strip()
                info.update(
                    sandbox=self.container.engine,
                    image=self.container.image,
                    image_id=image_id,
                    cpus_limit=self.container.cpus,
                    memory_limit=self.container.memory,
                )
            else:
                info["sandbox"] = "none"
            info["controller_cpu"] = cpu_name()
            info["requested_device"] = self.device
        return info
