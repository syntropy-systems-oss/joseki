"""Orthogonal game registry for Joseki v0.3.0 (add a game folder -> register here)."""

from __future__ import annotations

from collections.abc import Callable

from ..core.task import TaskSpec


def _chess() -> TaskSpec:
    from .chess.task import ChessTask

    return ChessTask()


def _go() -> TaskSpec:
    from .go.task import Go9Task

    return Go9Task()


def _poker() -> TaskSpec:
    from .poker.task import PokerTask

    return PokerTask()


_GAMES: dict[str, Callable[[], TaskSpec]] = {
    "chess": _chess,
    "go": _go,
    "poker": _poker,
}

TASKS = tuple(_GAMES.keys())


def list_tasks() -> tuple[str, ...]:
    return tuple(_GAMES.keys())


def get_task(name: str) -> TaskSpec:
    key = "go" if name == "go9" else name
    if key not in _GAMES:
        raise KeyError(f"Unknown game {name!r}. Available: {list(_GAMES)}")
    return _GAMES[key]()
