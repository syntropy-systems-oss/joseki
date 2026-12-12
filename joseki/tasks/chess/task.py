"""ChessTask — orthogonal Chess game arena (contract, legal-state probe, anchors, MCTS matches)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import numpy as np

from ...core.contracts import ONNXContract, TensorSpec, ValidationResult, validate_onnx
from ...core.env_budget import wrap_env_step
from ...core.retrain import verify_immutable_files
from ...core.task import CompetitiveTask, Entrant, MatchRecord
from .encoding import NUM_PLANES, POLICY_SIZE, encode_board
from .mcts import Evaluator, make_evaluator, play_chess_game
from .openings import SEALED_OPENINGS

CHESS_MAX_PARAMS = 2_000_000
CHESS_DEFAULT_ENV_STEPS = 120_000


class ChessTask(CompetitiveTask):
    name = "chess"
    display_name = "Chess"
    run_prefix = "chess"
    board_kind = "chess"
    default_openings = 16
    default_sims = 48
    default_retrain_seeds = (32001, 32002, 32003)
    default_env_step_budget = CHESS_DEFAULT_ENV_STEPS

    def __init__(self) -> None:
        self._eval_cache: dict[str, Evaluator] = {}
        self._sample_bank: dict[str, np.ndarray] | None = None

    def contract(self) -> ONNXContract:
        return ONNXContract(
            inputs=(TensorSpec("board", (None, NUM_PLANES, 8, 8), "float32"),),
            outputs=(
                TensorSpec("policy_logits", (None, POLICY_SIZE), "float32"),
                TensorSpec("value", (None, 1), "float32"),
            ),
            max_file_mb=50.0,
            max_params=CHESS_MAX_PARAMS,
            benchmark_batch=64,
            max_batch_ms=240.0,
        )

    def sample_inputs(self) -> dict[str, np.ndarray]:
        if self._sample_bank is None:
            arr = np.stack([encode_board(chess.Board(fen)) for _, fen in SEALED_OPENINGS], axis=0).astype(np.float32)
            self._sample_bank = {"board": arr}
        return self._sample_bank

    def install_env_step_hooks(self) -> Callable[[], None]:
        return wrap_env_step(chess.Board, "push", weight=1)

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
                metadata={"description": "Uniform random legal move (400 Elo floor)"},
            ),
            Entrant(
                entrant_id="anchor_material",
                name="Anchor: Material+MCTS",
                artifact_path=None,
                is_anchor=True,
                anchor_kind="material",
                metadata={"description": "Fixed-node MCTS with classical piece-value heuristic"},
            ),
        ]

    def num_openings(self) -> int:
        return len(SEALED_OPENINGS)

    def default_elo_anchor(self) -> tuple[str | None, float]:
        return ("anchor_material", 1200.0)

    def play_match(
        self,
        white: Entrant,
        black: Entrant,
        *,
        opening_idx: int,
        game_id: str,
        sims: int = 48,
        seed: int = 42,
    ) -> MatchRecord:
        for e in (white, black):
            if e.entrant_id not in self._eval_cache:
                self._eval_cache[e.entrant_id] = make_evaluator(e)
        op_name, op_fen = SEALED_OPENINGS[opening_idx % len(SEALED_OPENINGS)]
        return play_chess_game(
            white,
            black,
            opening_name=op_name,
            opening_fen=op_fen,
            game_id=game_id,
            sims=sims,
            seed=seed,
            evaluators=self._eval_cache,
        )

    def render_replay(self, game: dict[str, Any]) -> dict[str, Any]:
        board = chess.Board(game["opening_fen"])
        fens = [board.fen()]
        for uci in game.get("moves_uci", []):
            board.push(chess.Move.from_uci(uci))
            fens.append(board.fen())
        return {**game, "game_type": "chess", "fens": fens}
