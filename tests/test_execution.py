"""Device selection with mocked hardware."""

import pytest

from joseki.core.hardware import training_device


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_training_device(monkeypatch, cuda, mps, expected):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setenv("JOSEKI_DEVICE", "auto")
    assert training_device().type == expected
    monkeypatch.setenv("JOSEKI_DEVICE", "cpu")
    assert training_device().type == "cpu"
    if not cuda:
        monkeypatch.setenv("JOSEKI_DEVICE", "cuda")
        with pytest.raises(ValueError, match="unavailable"):
            training_device()
