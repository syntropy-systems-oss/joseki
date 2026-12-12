"""Per-process LRU cache for ONNX Runtime InferenceSessions in tournament workers."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

import onnxruntime as ort


@lru_cache(maxsize=512)
def _load_session(path_str: str, mtime_ns: int, size_bytes: int, intra_op_threads: int) -> ort.InferenceSession:
    del mtime_ns, size_bytes  # part of cache key to invalidate automatically if checkpoint changes
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.log_severity_level = 3
    return ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])


def get_cached_onnx_session(model_path: Path, *, intra_op_threads: int = 2) -> ort.InferenceSession:
    env_threads = os.environ.get("JOSEKI_ONNX_THREADS")
    if env_threads:
        try:
            intra_op_threads = max(1, int(env_threads))
        except ValueError:
            pass
    resolved = model_path.resolve()
    st = resolved.stat()
    return _load_session(str(resolved), st.st_mtime_ns, st.st_size, intra_op_threads)
