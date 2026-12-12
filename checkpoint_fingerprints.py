"""Reconstruct the tournament fingerprints for checkpoints packed into a single ONNX file."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from verify_sources import PROVENANCE, check

LAYOUTS = json.loads((PROVENANCE / "onnx-layouts.json").read_text(encoding="utf-8"))


def sha256(data: bytes | bytearray) -> str:
    return hashlib.sha256(data).hexdigest()


def recover_hashes(packed: bytes, layout: dict) -> tuple[str, str]:
    """Recover the original graph and external weight hashes without opening any paths from the ONNX model."""
    import onnx

    check(sha256(packed) == layout["packed_sha256"], "Unexpected packed model hash")
    model = onnx.load_model_from_string(packed)
    size = layout["bytes"]
    check(0 < size <= len(packed), "Invalid external weight length")
    weights = bytearray(size)
    for index, offset, length in layout["segments"]:
        check(0 <= index < len(model.graph.initializer), "Invalid initializer index")
        tensor = model.graph.initializer[index]
        check(not tensor.external_data and tensor.data_location == onnx.TensorProto.DEFAULT, "Expected inline tensor")
        check(0 <= offset < offset + length <= size and len(tensor.raw_data) == length, "Invalid tensor extent")
        weights[offset : offset + length] = tensor.raw_data
        tensor.ClearField("raw_data")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        for key, value in (("location", "model.onnx.data"), ("offset", offset), ("length", length)):
            entry = tensor.external_data.add()
            entry.key = key
            entry.value = str(value)
    return sha256(model.SerializeToString()), sha256(weights)


def tournament_fingerprint(entrant: str, seed: dict, checkpoint: Path | None = None) -> str:
    """Apply the content fingerprint in joseki.core.arena to the original tournament representation."""
    packed = seed["sha256"]
    graded = seed["original_graded_sha256"]
    layout = LAYOUTS.get(entrant)
    if layout is None:
        check(graded == packed, f"Missing original checkpoint layout for {entrant}")
        return "sha256:" + packed[:16]

    check(packed == layout["packed_sha256"] and graded == layout["graph_sha256"], f"Layout mismatch for {entrant}")
    weights = layout["weights_sha256"]
    if checkpoint is not None:
        calculated = recover_hashes(checkpoint.read_bytes(), layout)
        check(calculated == (graded, weights), f"Original graph or external weights differ for {entrant}")

    # The referee hashes this exact JSON object before truncating the digest to 16 hex digits.
    payload = {"graph": graded, "external_weights": [["model.onnx.data", weights]]}
    return "sha256:" + sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))[:16]
