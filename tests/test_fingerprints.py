"""Offline checks for the conversion from tournament files to browser checkpoints."""

import io

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

import checkpoint_fingerprints as fp
from joseki.core.arena import entrant_fingerprint
from joseki.core.task import Entrant


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    name = "example#s201"
    graph = tmp_path / "model.onnx"
    init = numpy_helper.from_array(np.arange(4, dtype=np.float32), name="w")
    model = helper.make_model(helper.make_graph([], "test", [], [], initializer=[init]))
    onnx.save_model(model, str(graph), save_as_external_data=True, location="model.onnx.data", size_threshold=0)
    weights = (tmp_path / "model.onnx.data").read_bytes()
    buf = io.BytesIO()
    onnx.save_model(onnx.load(str(graph)), buf, save_as_external_data=False)
    packed = tmp_path / "packed.onnx"
    packed.write_bytes(buf.getvalue())
    layout = {
        "bytes": len(weights),
        "segments": [[0, 0, len(weights)]],
        "graph_sha256": fp.sha256(graph.read_bytes()),
        "weights_sha256": fp.sha256(weights),
        "packed_sha256": fp.sha256(packed.read_bytes()),
    }
    seed = {"sha256": layout["packed_sha256"], "original_graded_sha256": layout["graph_sha256"]}
    monkeypatch.setitem(fp.LAYOUTS, name, layout)
    return name, graph, packed, layout, seed


def test_packed_checkpoint_recovers_the_original_referee_fingerprint(checkpoint):
    name, graph, packed, _, seed = checkpoint
    original = entrant_fingerprint(Entrant(name, name, graph))
    assert original != entrant_fingerprint(Entrant(name, name, packed))
    assert fp.tournament_fingerprint(name, seed) == original
    assert fp.tournament_fingerprint(name, seed, packed) == original


def test_ordinary_graph_uses_its_own_hash():
    digest = "ab" * 32
    assert fp.tournament_fingerprint("plain", {"sha256": digest, "original_graded_sha256": digest}) == (
        "sha256:" + digest[:16]
    )


def test_missing_layout_is_rejected(checkpoint):
    _, _, _, _, seed = checkpoint
    with pytest.raises(ValueError, match="Missing original checkpoint layout"):
        fp.tournament_fingerprint("unindexed", seed)


def test_changed_weights_do_not_validate(checkpoint):
    name, _, packed, layout, seed = checkpoint
    layout["weights_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="external weights differ"):
        fp.tournament_fingerprint(name, seed, packed)


def test_invalid_segments_and_changed_file_are_rejected(checkpoint):
    name, _, packed, layout, seed = checkpoint
    layout["segments"][0][1] = -1
    with pytest.raises(ValueError, match="Invalid tensor extent"):
        fp.tournament_fingerprint(name, seed, packed)
    packed.write_bytes(b"not the checkpoint")
    with pytest.raises(ValueError, match="Unexpected packed model hash"):
        fp.tournament_fingerprint(name, seed, packed)
