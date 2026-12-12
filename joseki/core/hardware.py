"""Device selection shared by the runner and the generated training recipes."""

from __future__ import annotations

import atexit
import fcntl
import http.client
import json
import os
import platform
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_SLOT = ContextVar("joseki_compute_slot", default=False)
_PROCESS_SLOT = None


def gpu_gate_host(device: str) -> str | None:
    if device not in ("auto", "cuda") or os.environ.get("SLURM_JOB_ID"):
        return None
    if "JOSEKI_GPU_GATE" in os.environ:
        return os.environ["JOSEKI_GPU_GATE"] or None
    if (Path.home() / ".config/gpu-timeshare/standalone").is_file():
        return "127.0.0.1:8089"
    return None


def holds_compute_slot() -> bool:
    return _SLOT.get() or os.environ.get("JOSEKI_COMPUTE_LOCK_HELD") == "1" or (
        bool(os.environ.get("GPU_LEASE_ID")) and
        os.environ.get("GPU_GATE_COMPUTE_LOCK") == str(Path(tempfile.gettempdir()) / "joseki-compute.lock")
    )


@contextmanager
def compute_slot(device: str, *, legacy: bool = True):
    """Join the host FIFO and retain the original flock across broker restarts."""
    host = gpu_gate_host(device)
    cpu_on_shared_host = device in ("cpu", "mps") and gpu_gate_host("cuda")
    if holds_compute_slot() or (not host and not legacy) or cpu_on_shared_host:
        yield
        return
    lock = Path(tempfile.gettempdir()) / "joseki-compute.lock"
    with ExitStack() as stack:
        if host:
            conn = http.client.HTTPConnection(host, timeout=None)
            stack.callback(conn.close)
            body = json.dumps({"pid": os.getpid(), "label": "joseki", "caller_locks": True,
                               "compute_lock": str(lock), "request_key": os.urandom(16).hex()})
            while True:
                try:
                    conn.request("POST", "/lease", body, {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    if response.status != 200:
                        raise RuntimeError(f"GPU gate refused the Joseki lease (HTTP {response.status})")
                    grant = json.loads(response.read())
                    break
                except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError,
                        http.client.RemoteDisconnected, http.client.IncompleteRead):
                    conn.close()
                    time.sleep(1)

            def release():
                # Always contact the current gate. A restarted gate discards old IDs.
                client = http.client.HTTPConnection(host, timeout=3)
                try:
                    client.request("POST", f"/lease/{grant['id']}/release", b"")
                    client.getresponse().read()
                except (OSError, http.client.HTTPException):
                    # The local flock protects surviving work if the gate restarted.
                    pass
                finally:
                    client.close()

            stack.callback(release)
            if grant.get("compute_lock") != str(lock):
                raise RuntimeError("GPU gate did not confirm the standalone compute lock")
        fh = stack.enter_context(lock.open("a"))
        fcntl.flock(fh, fcntl.LOCK_EX)
        token = _SLOT.set(True)
        stack.callback(_SLOT.reset, token)
        yield


def acquire_exclusive_compute_lock() -> float:
    """Keep this worker's slot until exit and report queue time separately."""
    global _PROCESS_SLOT
    if _PROCESS_SLOT is not None or holds_compute_slot():
        return 0.0
    t0 = time.perf_counter()
    slot = compute_slot(os.environ.get("JOSEKI_DEVICE", "auto"))
    slot.__enter__()
    waited = max(0.0, time.perf_counter() - t0)
    _PROCESS_SLOT = slot
    os.environ["JOSEKI_COMPUTE_LOCK_HELD"] = "1"
    atexit.register(slot.__exit__, None, None, None)
    wait_file = os.environ.get("JOSEKI_LOCK_WAIT_FILE")
    if wait_file and waited > 0.0:
        try:
            with Path(wait_file).open("a", encoding="utf-8") as wf:
                wf.write(f"{waited:.6f}\n")
        except OSError:
            pass
    return waited


def training_device() -> torch.device:
    import torch

    if os.environ.get("JOSEKI_EXCLUSIVE_GPU_LOCK") == "1":
        acquire_exclusive_compute_lock()

    requested = os.environ.get("JOSEKI_DEVICE", "auto")
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if requested == "auto":
        return torch.device(next(name for name, present in available.items() if present))
    if not available.get(requested):
        raise ValueError(f"Requested device {requested!r} is unavailable in this training environment")
    return torch.device(requested)


def cpu_name() -> str:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        brand = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        cpu = brand.stdout.strip() or cpu
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() in ("model name", "Hardware"):
                cpu = value.strip()
                break
    return cpu


def hardware_info() -> dict:
    import torch

    device = training_device()
    cpu = cpu_name()
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else cpu,
        "cpu": cpu,
        "architecture": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
    }


if __name__ == "__main__":
    print(json.dumps(hardware_info()))
