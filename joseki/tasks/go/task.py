"""GoTask — orthogonal 9x9 / 19x19 Go arena (contract, legal-state probe, anchors, MCTS matches)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ...core.contracts import ONNXContract, TensorSpec, ValidationResult, validate_onnx
from ...core.env_budget import wrap_env_step
from ...core.retrain import verify_immutable_files
from ...core.task import CompetitiveTask, Entrant, MatchRecord
from .board import NUM_PLANES, GoBoard, gtp_to_action
from .mcts import GoEvaluator, make_go_evaluator, play_go_game
from .openings import openings_for_size

GO_MAX_PARAMS = 2_000_000


class GoTask(CompetitiveTask):
    board_kind = "go"

    def __init__(self, board_size: int = 9, name: str | None = None) -> None:
        self.board_size = board_size
        self.komi = 7.5 if board_size >= 19 else 6.5
        self.policy_size = board_size * board_size + 1
        self.max_batch_ms = 350.0 if board_size >= 19 else 140.0
        self.default_env_step_budget = 80_000 if board_size >= 19 else 200_000
        self.name = name or (f"go{board_size}" if board_size != 9 else "go")
        self.display_name = f"Go {board_size}x{board_size}"
        self.run_prefix = f"go{board_size}"
        self.default_openings = 16
        self.default_sims = 16 if board_size >= 19 else 32
        self.default_retrain_seeds = (62001, 62002, 62003) if board_size >= 19 else (42001, 42002, 42003)
        self._sealed_openings, _ = openings_for_size(board_size)
        self._eval_cache: dict[str, GoEvaluator] = {}
        self._sample_bank: dict[str, np.ndarray] | None = None

    def contract(self) -> ONNXContract:
        return ONNXContract(
            inputs=(TensorSpec("board", (None, NUM_PLANES, self.board_size, self.board_size), "float32"),),
            outputs=(
                TensorSpec("policy_logits", (None, self.policy_size), "float32"),
                TensorSpec("value", (None, 1), "float32"),
            ),
            max_file_mb=50.0,
            max_params=GO_MAX_PARAMS,
            benchmark_batch=64,
            max_batch_ms=self.max_batch_ms,
        )

    def sample_inputs(self) -> dict[str, np.ndarray]:
        if self._sample_bank is None:
            boards: list[np.ndarray] = []
            for _name, moves in self._sealed_openings:
                b = GoBoard(size=self.board_size, komi=self.komi)
                for m in moves:
                    b.play(gtp_to_action(m, self.board_size))
                boards.append(b.encode())
            self._sample_bank = {"board": np.stack(boards, axis=0).astype(np.float32)}
        return self._sample_bank

    def install_env_step_hooks(self) -> Callable[[], None]:
        restorers = [wrap_env_step(GoBoard, "play", weight=1)]
        try:
            import _game_impl.board as impl_board  # type: ignore[import-not-found]

            if hasattr(impl_board, "GoBoard") and impl_board.GoBoard is not GoBoard:
                restorers.append(wrap_env_step(impl_board.GoBoard, "play", weight=1))
        except ImportError:
            pass

        def _restore() -> None:
            for fn in restorers:
                fn()

        return _restore

    def validate_artifact(self, submission_dir: Path) -> ValidationResult:
        ok_imm, imm_errs = verify_immutable_files(submission_dir)
        res = validate_onnx(
            submission_dir / self.artifact_filename,
            self.contract(),
            sample_inputs=self.sample_inputs(),
        )
        if not ok_imm:
            res.valid = False
            res.errors = imm_errs + res.errors
        return res

    def anchor_entrants(self) -> list[Entrant]:
        return [
            Entrant(
                entrant_id="anchor_random",
                name="Anchor: Random",
                artifact_path=None,
                is_anchor=True,
                anchor_kind="random",
                metadata={"description": f"Uniform random legal non-eye move on {self.board_size}x{self.board_size} (400 Elo floor)"},
            ),
            Entrant(
                entrant_id="anchor_tactical",
                name="Anchor: Tactical+MCTS",
                artifact_path=None,
                is_anchor=True,
                anchor_kind="tactical",
                metadata={"description": f"Fixed-node MCTS with classical {self.board_size}x{self.board_size} Go atari/capture/influence heuristic"},
            ),
        ]

    def num_openings(self) -> int:
        return len(self._sealed_openings)

    def play_match(
        self,
        white: Entrant,
        black: Entrant,
        *,
        opening_idx: int,
        game_id: str,
        sims: int = 32,
        seed: int = 42,
    ) -> MatchRecord:
        for e in (white, black):
            if e.entrant_id not in self._eval_cache:
                self._eval_cache[e.entrant_id] = make_go_evaluator(e)
        op_name, op_moves = self._sealed_openings[opening_idx % len(self._sealed_openings)]
        return play_go_game(
            black=white,
            white=black,
            opening_name=op_name,
            opening_moves=op_moves,
            game_id=game_id,
            board_size=self.board_size,
            komi=self.komi,
            sims=sims,
            seed=seed,
            evaluators=self._eval_cache,
        )

    def render_replay(self, game: dict[str, Any]) -> dict[str, Any]:
        raw = str(game.get("opening_fen", ""))
        size = self.board_size
        op_moves: list[str] = []
        if raw.startswith("go") and ":" in raw:
            prefix, rest = raw.split(":", 1)
            if prefix[2:].isdigit():
                size = int(prefix[2:])
            header = rest.split("|", 1)[0]
            op_moves = [m for m in header.split(",") if m]
        b = GoBoard(size=size)
        for m in op_moves:
            b.play(gtp_to_action(m, size))
        states = [b.to_state_string()]
        captures = [[b.captures_b, b.captures_w]]
        for m in game.get("moves_uci", []):
            b.play(gtp_to_action(m, size))
            states.append(b.to_state_string())
            captures.append([b.captures_b, b.captures_w])
        return {
            **game,
            "game_type": "go",
            "board_size": size,
            "go_states": states,
            "go_captures": captures,
        }


class Go9Task(GoTask):
    def __init__(self) -> None:
        super().__init__(board_size=9, name="go")


class Go19Task(GoTask):
    def __init__(self) -> None:
        super().__init__(board_size=19, name="go19")
