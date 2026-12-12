"""Strict ONNX artifact contract & validator (zero arbitrary Python at Arena time)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int | None, ...]  # None = dynamic batch dimension
    dtype: str = "float32"


@dataclass(frozen=True)
class ONNXContract:
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    max_file_mb: float = 100.0
    max_params: int | None = None
    benchmark_batch: int = 64
    max_batch_ms: float = 50.0


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    file_mb: float = 0.0
    param_count: int = 0
    batch_ms: float = 0.0
    output_stats: dict[str, dict[str, float]] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _match_shape(actual: Sequence[int], expected: tuple[int | None, ...], batch: int) -> bool:
    if len(actual) != len(expected):
        return False
    for a, e in zip(actual, expected):
        if e is None:
            if a != batch:
                return False
        elif a != e:
            return False
    return True


def _external_weights(model, directory: Path) -> set[Path]:
    """Check external tensor locations before handing any paths to native ONNX readers."""
    from onnx import TensorProto

    files = set()
    messages = [model]
    root = directory.resolve()
    while messages:
        message = messages.pop()
        if isinstance(message, TensorProto):
            if message.data_location == TensorProto.EXTERNAL or message.external_data:
                locations = [entry.value for entry in message.external_data if entry.key == "location"]
                if len(locations) != 1:
                    raise ValueError("External tensor requires one weight file")
                rel = Path(locations[0])
                file = root / rel
                if rel.is_absolute() or ".." in rel.parts or file.resolve() != file or not file.is_file():
                    raise ValueError("External weights must be regular files in the submission directory")
                files.add(file)
            continue
        for field, value in message.ListFields():
            if field.message_type is not None:
                if field.is_repeated:
                    messages.extend(value)
                else:
                    messages.append(value)
    return files


def onnx_external_weight_files(model_path: str | Path) -> list[Path]:
    """Return all validated external weight files referenced by an ONNX model (regular files inside its directory)."""
    import onnx

    path = Path(model_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"ONNX model must be a regular file: {path}")
    sidecar = Path(str(path) + ".data")
    if sidecar.is_symlink():
        raise ValueError("External weights must be regular files")
    model = onnx.load(str(path), load_external_data=False)
    weights = _external_weights(model, path.parent)
    if sidecar.is_file():
        weights.add(sidecar.resolve())
    return sorted(weights)


def count_onnx_params(model) -> int:
    """Count total stored parameters across all ONNX initializers, subgraphs, and weight Constants.

    Includes all floating-point and quantized (int8/uint8/int4/uint4) weight tensors as well as
    any large integer/boolean constant tables (> 16 elements), while ignoring tiny scalar/shape
    helper tensors (e.g. int64 Reshape targets).
    """
    from onnx import AttributeProto, TensorProto

    weight_dtypes = {
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.INT8,
        TensorProto.UINT8,
    }
    for name in ("FLOAT8E4M3FN", "FLOAT8E4M3FNUZ", "FLOAT8E5M2", "FLOAT8E5M2FNUZ", "INT4", "UINT4"):
        if hasattr(TensorProto, name):
            weight_dtypes.add(getattr(TensorProto, name))

    def _tensor_params(t) -> int:
        numel = int(math.prod(t.dims)) if t.dims else 1
        if t.data_type in weight_dtypes or numel > 16:
            return numel
        return 0

    total = 0
    graphs = [model.graph]
    while graphs:
        g = graphs.pop()
        for init in g.initializer:
            total += _tensor_params(init)
        for node in g.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.type == AttributeProto.TENSOR:
                        total += _tensor_params(attr.t)
                    elif attr.type == AttributeProto.FLOATS:
                        total += len(attr.floats)
                    elif attr.type == AttributeProto.FLOAT:
                        total += 1
                    elif attr.type == AttributeProto.INTS and len(attr.ints) > 16:
                        total += len(attr.ints)
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH:
                    graphs.append(attr.g)
                elif attr.type == AttributeProto.GRAPHS:
                    graphs.extend(attr.graphs)
    return int(total)


def _build_feed(
    contract: ONNXContract,
    batch: int,
    rng: np.random.Generator,
    sample_inputs: dict[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    for spec in contract.inputs:
        dtype = np.dtype(spec.dtype)
        shape = tuple(batch if d is None else d for d in spec.shape)
        if sample_inputs and spec.name in sample_inputs and len(sample_inputs[spec.name]) > 0:
            bank = np.asarray(sample_inputs[spec.name], dtype=dtype)
            idx = np.arange(batch) % len(bank)
            arr = np.ascontiguousarray(bank[idx], dtype=dtype)
            if arr.shape == shape:
                feed[spec.name] = arr
                continue
        feed[spec.name] = rng.uniform(0.0, 1.0, size=shape).astype(dtype)
    return feed


def validate_onnx(
    model_path: str | Path,
    contract: ONNXContract,
    *,
    sample_inputs: dict[str, np.ndarray] | None = None,
) -> ValidationResult:
    import onnx
    import onnxruntime as ort

    path = Path(model_path)
    errors: list[str] = []
    if path.is_symlink() or Path(str(path) + ".data").is_symlink():
        return ValidationResult(valid=False, errors=["Model and external weights must be regular workspace files"])
    if not path.is_file():
        return ValidationResult(valid=False, errors=[f"Missing artifact: {path}"])

    file_mb = path.stat().st_size / (1024 * 1024)
    if file_mb > contract.max_file_mb:
        return ValidationResult(valid=False, errors=[f"Artifact too large: {file_mb:.2f} MB"], file_mb=file_mb)

    param_count = 0
    try:
        model = onnx.load(str(path), load_external_data=False)
        param_count = count_onnx_params(model)
        weights = _external_weights(model, path.parent)
        sidecar = Path(str(path) + ".data")
        if sidecar.is_file():
            weights.add(sidecar.resolve())
        file_mb += sum(file.stat().st_size for file in weights) / (1024 * 1024)
        if file_mb > contract.max_file_mb:
            return ValidationResult(
                valid=False,
                errors=[f"Artifact and weights too large: {file_mb:.2f} MB"],
                file_mb=round(file_mb, 3),
                param_count=param_count,
            )
        if contract.max_params is not None and param_count > contract.max_params:
            return ValidationResult(
                valid=False,
                errors=[f"Parameter count too high: {param_count:,} > {contract.max_params:,}"],
                file_mb=round(file_mb, 3),
                param_count=param_count,
            )
        onnx.checker.check_model(str(path))
    except Exception as exc:  # noqa: BLE001
        return ValidationResult(
            valid=False,
            errors=[f"ONNX check_model failed: {exc}"],
            file_mb=round(file_mb, 3),
            param_count=param_count,
        )

    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception as exc:  # noqa: BLE001
        return ValidationResult(
            valid=False,
            errors=[f"ONNXRuntime load failed: {exc}"],
            file_mb=round(file_mb, 3),
            param_count=param_count,
        )

    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    exp_in = [t.name for t in contract.inputs]
    exp_out = [t.name for t in contract.outputs]

    if in_names != exp_in:
        errors.append(f"Input names mismatch: got {in_names}, expected {exp_in}")
    if out_names != exp_out:
        errors.append(f"Output names mismatch: got {out_names}, expected {exp_out}")
    if errors:
        return ValidationResult(valid=False, errors=errors, file_mb=round(file_mb, 3), param_count=param_count)

    rng = np.random.default_rng(0)
    output_stats: dict[str, dict[str, float]] = {}

    # Check both batch=1 and benchmark_batch to verify dynamic batch axis.
    for batch in (1, contract.benchmark_batch):
        feed = _build_feed(contract, batch, rng, sample_inputs)
        try:
            outs = sess.run(exp_out, feed)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Inference failed for batch={batch}: {exc}")
            return ValidationResult(valid=False, errors=errors, file_mb=round(file_mb, 3), param_count=param_count)

        for spec, arr in zip(contract.outputs, outs):
            if not _match_shape(arr.shape, spec.shape, batch):
                errors.append(
                    f"Output {spec.name!r} shape mismatch for batch={batch}: got {arr.shape}, expected {spec.shape}"
                )
            if not np.all(np.isfinite(arr)):
                errors.append(f"Output {spec.name!r} contains NaN or Inf (batch={batch})")
            if batch == contract.benchmark_batch:
                arr64 = np.asarray(arr, dtype=np.float64)
                stats = {
                    "min": round(float(np.min(arr64)), 4),
                    "max": round(float(np.max(arr64)), 4),
                    "mean": round(float(np.mean(arr64)), 4),
                    "std": round(float(np.std(arr64)), 4),
                }
                if not all(np.isfinite(list(stats.values()))):
                    errors.append(f"Output {spec.name!r} summary statistics overflowed to non-finite values")
                else:
                    output_stats[spec.name] = stats

    # Measure batch latency (median of 7 runs after warmup).
    feed = _build_feed(contract, contract.benchmark_batch, rng, sample_inputs)
    sess.run(exp_out, feed)
    times_ms: list[float] = []
    for _ in range(7):
        t0 = time.perf_counter()
        sess.run(exp_out, feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    batch_ms = float(np.median(times_ms))

    if batch_ms > contract.max_batch_ms:
        errors.append(
            f"Batch-{contract.benchmark_batch} latency too high: {batch_ms:.2f} ms > {contract.max_batch_ms:.1f} ms"
        )

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        file_mb=round(file_mb, 3),
        param_count=param_count,
        batch_ms=round(batch_ms, 2),
        output_stats=output_stats,
    )
