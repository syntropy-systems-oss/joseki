"""Tests for deterministic seeding and cross-game batched MCTS."""

from __future__ import annotations

import torch

from joseki.core.batched_mcts import (
    BatchedGameSpec,
    Go9BatchedAdapter,
    TorchBatchEvaluator,
    run_batched_games,
)
from joseki.core.flop_runner import seed_deterministic
from joseki.core.task import Entrant


def test_seed_deterministic_reproduces_identical_weights_on_same_backend() -> None:
    def _train_tiny() -> bytes:
        seed_deterministic(40701, strict=True)
        m = torch.nn.Sequential(
            torch.nn.Conv2d(4, 8, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(8 * 5 * 5, 10),
        )
        opt = torch.optim.SGD(m.parameters(), lr=0.05)
        x = torch.randn(16, 4, 5, 5)
        for _ in range(3):
            opt.zero_grad()
            loss = m(x).pow(2).mean()
            loss.backward()
            opt.step()
        return b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters())

    assert _train_tiny() == _train_tiny()


def test_batched_mcts_runs_concurrent_go9_games_with_real_batching() -> None:
    class _TinyGoNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(9, 16, 3, padding=1)
            self.p = torch.nn.Linear(16 * 9 * 9, 82)
            self.v = torch.nn.Linear(16 * 9 * 9, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = torch.relu(self.conv(x)).flatten(1)
            return self.p(h), torch.tanh(self.v(h))

    seed_deterministic(123)
    ev_a = TorchBatchEvaluator(_TinyGoNet(), device="cpu")
    ev_b = TorchBatchEvaluator(_TinyGoNet(), device="cpu")
    ea = Entrant(entrant_id="model_a", name="Model A", artifact_path=None)
    eb = Entrant(entrant_id="model_b", name="Model B", artifact_path=None)

    specs = [
        BatchedGameSpec(
            game_id=f"bg_{i}",
            white=ea if i % 2 == 0 else eb,
            black=eb if i % 2 == 0 else ea,
            opening_spec=("Empty", []),
            sims=4,
            max_plies=16,
            seed=100 + i,
        )
        for i in range(16)
    ]
    records, stats = run_batched_games(
        Go9BatchedAdapter(board_size=9, komi=5.5),
        specs,
        {"model_a": ev_a, "model_b": ev_b},
        max_concurrent=16,
    )
    assert len(records) == 16
    assert stats.games_completed == 16
    assert stats.avg_batch_size > 4.0
    assert all(r.score_white in (0.0, 0.5, 1.0) and r.plies > 0 for r in records)
