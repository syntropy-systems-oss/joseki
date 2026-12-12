"""Orthogonal harness registry — add a harness folder -> register here."""

from __future__ import annotations

from .base import HarnessAdapter, HarnessLaunchSpec
from .pi.adapter import PiHarness
from .prime.adapter import PrimeHarness
from .terminus2.adapter import Terminus2Harness

_HARNESSES: dict[str, type[HarnessAdapter]] = {
    "pi": PiHarness,
    "prime-agent": PrimeHarness,
    "terminus-2": Terminus2Harness,
}


def list_harnesses() -> tuple[str, ...]:
    return tuple(_HARNESSES.keys())


def get_harness(name: str) -> HarnessAdapter:
    cls = _HARNESSES.get(name)
    if cls is None:
        raise KeyError(f"Unknown harness {name!r}. Available: {list(_HARNESSES)}")
    return cls()


__all__ = ["HarnessAdapter", "HarnessLaunchSpec", "get_harness", "list_harnesses"]
