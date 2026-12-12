"""TaskSpec and CompetitiveTask interfaces for pluggable Joseki game arenas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import ONNXContract, ValidationResult


@dataclass
class Entrant:
    entrant_id: str
    name: str
    artifact_path: Path | None  # None for built-in anchor bots
    is_anchor: bool = False
    anchor_kind: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entrant_id": self.entrant_id,
            "name": self.name,
            "artifact_path": str(self.artifact_path) if self.artifact_path else None,
            "is_anchor": self.is_anchor,
            "anchor_kind": self.anchor_kind,
            "metadata": self.metadata,
        }


@dataclass
class MatchRecord:
    """Generic paired-match record shared by all CompetitiveTask arenas (Chess, Go, Poker, ...)."""

    game_id: str
    white_id: str
    black_id: str
    result: str              # e.g. "1-0", "0-1", "1/2-1/2", "B+4.5", "+12.5 BB"
    score_white: float       # 1.0 (P1 win), 0.5 (draw), 0.0 (P2 win)
    opening_name: str
    opening_fen: str
    termination: str
    plies: int
    moves_san: list[str]
    moves_uci: list[str]
    evals: list[float]       # P1-perspective eval after each step
    white_avg_ms: float
    black_avg_ms: float
    pgn: str = ""
    replay: dict[str, Any] | None = None
    game_seed: int | None = None
    opening_idx: int | None = None
    repeat: int = 0
    sims: int | None = None
    rules_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("replay", "game_seed", "opening_idx", "sims", "rules_version"):
            if d[k] is None:
                d.pop(k, None)
        return d


class TaskSpec(ABC):
    """Root interface for any Joseki benchmark game."""

    name: str
    display_name: str = ""
    run_prefix: str = ""
    artifact_filename: str = "model.onnx"
    is_scalar_task: bool = False
    board_kind: str = "generic"
    default_openings: int = 16
    default_sims: int = 32
    default_retrain_seeds: tuple[int, ...] = (10001, 10002, 10003)
    default_env_step_budget: int = 0

    def install_env_step_hooks(self) -> Callable[[], None]:
        """Install immutable simulator step hooks for hardware-invariant env-step metering."""
        return lambda: None

    @property
    def title(self) -> str:
        return self.display_name or self.name.replace("_", " ").title()

    @property
    def default_tournament_id(self) -> str:
        prefix = self.run_prefix or self.name
        return f"{prefix}-grid-v3"

    def init_workspace(self, workspace: Path, data_dir: Path | None = None) -> str:
        """Initialize a minimal v0.3.0 workspace containing only starter train.py."""
        del data_dir
        from ..env_factory import init_minimal_workspace

        return init_minimal_workspace(self.name, workspace)

    def sample_inputs(self) -> dict[str, np.ndarray] | None:
        """Optional bank of real legal game states for ONNX output_stats validation."""
        return None

    @abstractmethod
    def contract(self) -> ONNXContract:
        ...

    @abstractmethod
    def validate_artifact(self, submission_dir: Path) -> ValidationResult:
        ...

    @abstractmethod
    def anchor_entrants(self) -> list[Entrant]:
        ...

    @abstractmethod
    def play_match(
        self,
        white: Entrant,
        black: Entrant,
        *,
        opening_idx: int,
        game_id: str,
        sims: int = 64,
        seed: int = 42,
    ) -> MatchRecord:
        ...

    @abstractmethod
    def num_openings(self) -> int:
        ...

    def default_elo_anchor(self) -> tuple[str | None, float]:
        """Default (anchor_entrant_id, pinned_elo) for Bradley-Terry ratings."""
        return ("anchor_random", 400.0)

    def render_replay(self, game: dict[str, Any]) -> dict[str, Any]:
        """Expand a serialized MatchRecord into replay frames."""
        return {**game, "game_type": self.board_kind}


class CompetitiveTask(TaskSpec):
    """Base class for head-to-head paired-opening Elo tasks (Chess, Go, Poker)."""

    is_scalar_task: bool = False
