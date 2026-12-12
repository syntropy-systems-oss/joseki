"""PokerTask — orthogonal Heads-Up No-Limit Hold'em arena (contract, legal-state probe, anchors, duplicate matches)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ...core.contracts import ONNXContract, TensorSpec, ValidationResult, validate_onnx
from ...core.env_budget import wrap_env_step
from ...core.retrain import verify_immutable_files
from ...core.task import CompetitiveTask, Entrant, MatchRecord
from .engine import ACTION_CALL, NUM_ACTIONS, NUM_FEATURES, PokerHandState, deal_hand
from .match import PokerPolicy, make_poker_policy, play_poker_match

POKER_MAX_PARAMS = 500_000
POKER_DEFAULT_ENV_STEPS = 320_000

# Fresh v0.3.0 sealed duplicate-deal packs (16 packs x 12 deals x 2 legs = 384 hands/match; disjoint from v0.2.0).
SEALED_DEAL_PACKS: list[tuple[str, int]] = [
    (f"Duplicate Pack #{i + 1}", 30_000 + i * 7919) for i in range(16)
]


class PokerTask(CompetitiveTask):
    name = "poker"
    display_name = "Heads-Up Hold'em"
    run_prefix = "poker"
    board_kind = "poker"
    default_openings = 16
    default_sims = 1
    default_retrain_seeds = (52001, 52002, 52003)
    default_env_step_budget = POKER_DEFAULT_ENV_STEPS

    def __init__(self) -> None:
        self._policy_cache: dict[str, PokerPolicy] = {}
        self._sample_bank: dict[str, np.ndarray] | None = None

    def contract(self) -> ONNXContract:
        return ONNXContract(
            inputs=(TensorSpec("state", (None, NUM_FEATURES), "float32"),),
            outputs=(
                TensorSpec("action_logits", (None, NUM_ACTIONS), "float32"),
                TensorSpec("value", (None, 1), "float32"),
            ),
            max_file_mb=25.0,
            max_params=POKER_MAX_PARAMS,
            benchmark_batch=64,
            max_batch_ms=50.0,
        )

    def sample_inputs(self) -> dict[str, np.ndarray]:
        if self._sample_bank is None:
            rng = np.random.default_rng(202603)
            states: list[np.ndarray] = []
            for street_steps in (0, 2, 4, 6):
                for _ in range(4):
                    h = deal_hand(rng)
                    for _ in range(street_steps):
                        if h.done:
                            break
                        h.step(ACTION_CALL)
                    states.append(h.encode())
            self._sample_bank = {"state": np.stack(states, axis=0).astype(np.float32)}
        return self._sample_bank

    def install_env_step_hooks(self) -> Callable[[], None]:
        restorers = [wrap_env_step(PokerHandState, "step", weight=1)]
        try:
            import _game_impl.engine as impl_eng  # type: ignore[import-not-found]

            if hasattr(impl_eng, "PokerHandState") and impl_eng.PokerHandState is not PokerHandState:
                restorers.append(wrap_env_step(impl_eng.PokerHandState, "step", weight=1))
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
                metadata={"description": "Uniform random legal poker action (400 Elo floor)"},
            ),
            Entrant(
                entrant_id="anchor_tag",
                name="Anchor: TAG Heuristic",
                artifact_path=None,
                is_anchor=True,
                anchor_kind="tag",
                metadata={"description": "Tight-Aggressive Monte-Carlo equity vs pot-odds poker bot"},
            ),
        ]

    def num_openings(self) -> int:
        return len(SEALED_DEAL_PACKS)

    def play_match(
        self,
        white: Entrant,
        black: Entrant,
        *,
        opening_idx: int,
        game_id: str,
        sims: int = 1,  # noqa: ARG002
        seed: int = 42,
    ) -> MatchRecord:
        for e in (white, black):
            if e.entrant_id not in self._policy_cache:
                self._policy_cache[e.entrant_id] = make_poker_policy(e)
        op_name, deal_seed = SEALED_DEAL_PACKS[opening_idx % len(SEALED_DEAL_PACKS)]
        return play_poker_match(
            player1=white,
            player2=black,
            opening_name=op_name,
            deal_seed=deal_seed,
            game_id=game_id,
            duplicate_deals=12,
            seed=seed,
            policies=self._policy_cache,
        )

    def render_replay(self, game: dict[str, Any]) -> dict[str, Any]:
        return {**game, "game_type": "poker"}
