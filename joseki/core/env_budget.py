"""Hardware-invariant environment interaction (`env_steps`) budget & immutable enforcement hooks.

Used alongside `flop_budget.py` in blank-slate continual-learning RL arenas so that both
neural compute (PyTorch FLOPs) and simulator interactions (environment transitions) are
strictly counted and hardware-invariant across CPU and GPU backends.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


class EnvStepBudgetExceededError(RuntimeError):
    """Raised immediately when train.py exceeds its immutable environment-step budget."""


@dataclass
class EnvStepStats:
    budget_steps: int | None
    hard_limit_steps: int | None
    used_steps: int
    exceeded: bool


class EnvStepCounter:
    """Counts simulator transitions and aborts immediately if `hard_limit` is breached."""

    def __init__(self, *, budget: int | None = None, hard_limit: int | None = None) -> None:
        self.budget = int(budget) if budget is not None and budget > 0 else None
        self.hard_limit = int(hard_limit) if hard_limit is not None and hard_limit > 0 else None
        self.used_steps = 0
        self.exceeded = False

    def record(self, n: int = 1) -> None:
        if n <= 0:
            return
        self.used_steps += int(n)
        if self.hard_limit is not None and self.used_steps > self.hard_limit:
            self.exceeded = True
            raise EnvStepBudgetExceededError(
                f"Immutable env-step runner rejected train.py: measured "
                f"{self.used_steps:,} env steps > hard limit {self.hard_limit:,}"
            )

    @property
    def remaining_steps(self) -> int | None:
        if self.budget is None:
            return None
        return max(0, self.budget - self.used_steps)

    @property
    def exhausted(self) -> bool:
        return self.budget is not None and self.used_steps >= self.budget

    def stats(self) -> EnvStepStats:
        return EnvStepStats(
            budget_steps=self.budget,
            hard_limit_steps=self.hard_limit,
            used_steps=self.used_steps,
            exceeded=self.exceeded,
        )


_ACTIVE_COUNTER: EnvStepCounter | None = None
_LOCKED_TOKEN: object | None = None
_TLS = threading.local()


@contextmanager
def suppress_env_hooks() -> Iterator[None]:
    """Suppress low-level monkey-patched hooks while a canonical joseki_env.step() records 1 transition."""
    prev = getattr(_TLS, "suppress", False)
    _TLS.suppress = True
    try:
        yield
    finally:
        _TLS.suppress = prev


def set_active_env_counter(counter: EnvStepCounter | None, *, lock_token: object | None = None) -> None:
    """Install or clear the active process-wide EnvStepCounter.

    When locked by `flop_runner.py` with a private `lock_token`, untrusted code cannot
    clear, reset, or replace the counter.
    """
    global _ACTIVE_COUNTER, _LOCKED_TOKEN
    if _LOCKED_TOKEN is not None and lock_token is not _LOCKED_TOKEN:
        raise RuntimeError("Cannot modify a locked immutable EnvStepCounter")
    _ACTIVE_COUNTER = counter
    if counter is None:
        _LOCKED_TOKEN = None
    elif lock_token is not None:
        _LOCKED_TOKEN = lock_token


def get_active_env_counter() -> EnvStepCounter | None:
    return _ACTIVE_COUNTER


def activate_dev_env_budget(budget: int | None) -> EnvStepCounter:
    """Activate an unlocked dev counter if no immutable runner counter is already active."""
    global _ACTIVE_COUNTER
    if _ACTIVE_COUNTER is not None:
        return _ACTIVE_COUNTER
    counter = EnvStepCounter(budget=budget, hard_limit=None)
    _ACTIVE_COUNTER = counter
    return counter


_ACTIVE_FLOP_COUNTER: Any = None
_FLOP_LOCK_TOKEN: object | None = None


def set_active_flop_counter(counter: Any, *, lock_token: object | None = None) -> None:
    global _ACTIVE_FLOP_COUNTER, _FLOP_LOCK_TOKEN
    if _FLOP_LOCK_TOKEN is not None and lock_token is not _FLOP_LOCK_TOKEN:
        return
    _ACTIVE_FLOP_COUNTER = counter
    if counter is None:
        _FLOP_LOCK_TOKEN = None
    elif lock_token is not None:
        _FLOP_LOCK_TOKEN = lock_token


def flops_used() -> int:
    c = _ACTIVE_FLOP_COUNTER
    return int(getattr(c, "total_flops", 0)) if c is not None else 0


def env_steps_used() -> int:
    c = _ACTIVE_COUNTER
    return c.used_steps if c is not None else 0


def env_steps_budget() -> int | None:
    c = _ACTIVE_COUNTER
    return c.budget if c is not None else None


def env_steps_remaining() -> int | None:
    c = _ACTIVE_COUNTER
    return c.remaining_steps if c is not None else None


def env_budget_exhausted() -> bool:
    c = _ACTIVE_COUNTER
    return c.exhausted if c is not None else False


def record_env_step(n: int = 1) -> None:
    c = _ACTIVE_COUNTER
    if c is not None:
        c.record(n)


_WRAPPED_IDS: set[int] = set()


def wrap_env_step(cls: type, method_name: str, *, weight: int = 1) -> Callable[[], None]:
    """Idempotently wrap `cls.<method_name>` so every call records `weight` env steps.

    Returns a restore callback (no-op if already wrapped).
    """
    orig = getattr(cls, method_name)
    if id(orig) in _WRAPPED_IDS:
        return lambda: None

    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        c = _ACTIVE_COUNTER
        if c is not None and not getattr(_TLS, "suppress", False):
            c.record(weight)
        return orig(self, *args, **kwargs)

    _wrapped.__name__ = getattr(orig, "__name__", method_name)
    _wrapped.__doc__ = getattr(orig, "__doc__", None)
    _WRAPPED_IDS.add(id(_wrapped))
    setattr(cls, method_name, _wrapped)

    def _restore() -> None:
        if getattr(cls, method_name, None) is _wrapped:
            setattr(cls, method_name, orig)
        _WRAPPED_IDS.discard(id(_wrapped))

    return _restore
