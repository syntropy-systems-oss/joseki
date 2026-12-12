"""Cross-game lockstep batched MCTS engine for GPU-accelerated Joseki tournaments.

Instead of running `batch_size=1` ONNX CPU inference per Python worker, `BatchedTournamentRunner`
steps `K` games (e.g. 64–128) in lockstep, groups all pending MCTS leaves by model ID, and fires
a single batched `(B, C, H, W)` forward pass per model on CUDA / MPS / ONNX Runtime while preserving
exact per-move simulation counts (`sims=32`, `sims=48`, etc.).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .task import Entrant, MatchRecord


class BatchEvaluator(Protocol):
    """Batched neural or heuristic evaluator returning `(policy_logits[B, P], values[B])`."""

    def evaluate_batch(self, boards: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


class ONNXBatchEvaluator:
    """Batched ONNX Runtime evaluator supporting CUDA, CoreML, and CPU providers."""

    def __init__(self, onnx_path: Path, *, device: str = "auto"):
        import onnxruntime as ort

        from .onnx_cache import get_cached_onnx_session

        avail = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.sess = ort.InferenceSession(str(onnx_path), providers=providers)
        elif device == "auto" and "CUDAExecutionProvider" in avail:
            self.sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        else:
            self.sess = get_cached_onnx_session(onnx_path, intra_op_threads=4)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]

    def evaluate_batch(self, boards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(boards, dtype=np.float32)
        outs = self.sess.run(self.out_names, {self.in_name: x})
        logits = np.asarray(outs[0], dtype=np.float32)
        vals = np.asarray(outs[1], dtype=np.float32).reshape(-1)
        return logits, np.clip(vals, -1.0, 1.0)


class TorchBatchEvaluator:
    """Batched PyTorch GPU/CPU evaluator (`cuda` / `mps` / `cpu`) with `torch.inference_mode`."""

    def __init__(self, model: Any, *, device: str = "auto", use_amp: bool = False):
        import torch

        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self._torch = torch
        self.model = model.to(self.device).eval()
        self.use_amp = bool(use_amp and self.device.type == "cuda")

    def evaluate_batch(self, boards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(boards, dtype=np.float32)).to(self.device, non_blocking=True)
        with torch.inference_mode():
            if self.use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    pl, val = self.model(x)
            else:
                pl, val = self.model(x)
        logits = pl.float().cpu().numpy()
        vals = np.clip(val.float().cpu().numpy().reshape(-1), -1.0, 1.0)
        return logits, vals


class GameAdapter(Protocol):
    """Minimal game interface plugged into `BatchedTournamentRunner`."""

    def create_board(self, opening_spec: Any) -> Any: ...
    def clone_board(self, board: Any) -> Any: ...
    def current_player(self, board: Any) -> int: ...  # 0 = white/first, 1 = black/second
    def legal_moves(self, board: Any) -> list[int]: ...
    def apply_move(self, board: Any, move: int) -> None: ...
    def is_terminal(self, board: Any, plies: int) -> bool: ...
    def terminal_value_for_stm(self, board: Any) -> float: ...
    def encode_board(self, board: Any) -> np.ndarray: ...
    def finalize_record(
        self,
        *,
        game_id: str,
        white: Entrant,
        black: Entrant,
        opening_spec: Any,
        board: Any,
        moves: list[int],
        evals: list[float],
        white_ms: float,
        black_ms: float,
    ) -> MatchRecord: ...


class _MCTSNode:
    __slots__ = ("prior", "visits", "value_sum", "expanded", "children")

    def __init__(self, prior: float = 0.0):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.expanded = False
        self.children: dict[int, _MCTSNode] = {}

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass
class BatchedGameSpec:
    game_id: str
    white: Entrant
    black: Entrant
    opening_spec: Any
    sims: int = 32
    max_plies: int = 120
    seed: int = 42


@dataclass
class _ActiveGame:
    spec: BatchedGameSpec
    board: Any
    rng_w: np.random.Generator
    rng_b: np.random.Generator
    moves: list[int] = field(default_factory=list)
    evals: list[float] = field(default_factory=list)
    root: _MCTSNode | None = None
    root_val: float = 0.0
    sims_done: int = 0
    done: bool = False


@dataclass
class BatchedRunStats:
    games_completed: int
    total_wall_s: float
    games_per_sec: float
    total_eval_batches: int
    total_leaf_evals: int
    avg_batch_size: float
    eval_wall_s: float
    tree_wall_s: float


def _softmax_legal(logits_1d: np.ndarray, legal: list[int]) -> dict[int, float]:
    if not legal:
        return {}
    vals = np.array([float(logits_1d[m]) for m in legal], dtype=np.float64)
    vals -= np.max(vals)
    exps = np.exp(vals)
    tot = float(np.sum(exps))
    if tot <= 0.0 or not math.isfinite(tot):
        u = 1.0 / len(legal)
        return {m: u for m in legal}
    return {m: float(e / tot) for m, e in zip(legal, exps)}


def run_batched_games(
    adapter: GameAdapter,
    game_specs: list[BatchedGameSpec],
    evaluators: dict[str, BatchEvaluator],
    *,
    c_puct: float = 1.4,
    max_concurrent: int = 64,
) -> tuple[list[MatchRecord], BatchedRunStats]:
    """Play `game_specs` using lockstep cross-game batched MCTS inference."""
    t_start = time.perf_counter()
    eval_wall_s = 0.0
    total_batches = 0
    total_leaves = 0

    records: list[MatchRecord] = []
    queue = list(game_specs)
    active: list[_ActiveGame] = []

    def _refill() -> None:
        while len(active) < max_concurrent and queue:
            sp = queue.pop(0)
            active.append(
                _ActiveGame(
                    spec=sp,
                    board=adapter.create_board(sp.opening_spec),
                    rng_w=np.random.default_rng(sp.seed * 2 + 1),
                    rng_b=np.random.default_rng(sp.seed * 2 + 2),
                )
            )

    _refill()

    while active:
        # Pending leaves grouped by entrant_id: list of (game, path, leaf_node, legal_moves, encoded_board, is_root)
        pending_by_model: dict[str, list[tuple[_ActiveGame, list[_MCTSNode], _MCTSNode, list[int], np.ndarray, bool]]] = {}

        still_active: list[_ActiveGame] = []
        for g in active:
            if adapter.is_terminal(g.board, len(g.moves)) or len(g.moves) >= g.spec.max_plies:
                g.done = True
                records.append(
                    adapter.finalize_record(
                        game_id=g.spec.game_id,
                        white=g.spec.white,
                        black=g.spec.black,
                        opening_spec=g.spec.opening_spec,
                        board=g.board,
                        moves=g.moves,
                        evals=g.evals,
                        white_ms=0.0,
                        black_ms=0.0,
                    )
                )
                continue

            still_active.append(g)
            player = adapter.current_player(g.board)
            entrant = g.spec.white if player == 0 else g.spec.black
            rng = g.rng_w if player == 0 else g.rng_b
            eid = entrant.entrant_id

            if g.root is None:
                legal = adapter.legal_moves(g.board)
                if not legal:
                    continue
                if len(legal) == 1:
                    # Forced move — zero MCTS eval needed.
                    adapter.apply_move(g.board, legal[0])
                    g.moves.append(legal[0])
                    g.evals.append(0.0)
                    continue
                g.root = _MCTSNode(1.0)
                g.sims_done = 0
                enc = adapter.encode_board(g.board)
                pending_by_model.setdefault(eid, []).append((g, [g.root], g.root, legal, enc, True))
                continue

            # Walk one PUCT simulation from root to a leaf
            sim = adapter.clone_board(g.board)
            node = g.root
            path = [node]
            sim_plies = len(g.moves)
            while node.expanded and node.children:
                sqrt_n = math.sqrt(max(1, node.visits))
                best_mv = -1
                best_child: _MCTSNode | None = None
                best_score = -1e18
                for mv, ch in node.children.items():
                    score = (-ch.q) + c_puct * ch.prior * sqrt_n / (1 + ch.visits)
                    if score > best_score:
                        best_score = score
                        best_mv = mv
                        best_child = ch
                assert best_child is not None
                adapter.apply_move(sim, best_mv)
                sim_plies += 1
                node = best_child
                path.append(node)

            if adapter.is_terminal(sim, sim_plies):
                v = adapter.terminal_value_for_stm(sim)
                cur = v
                for pn in reversed(path):
                    pn.visits += 1
                    pn.value_sum += cur
                    cur = -cur
                g.sims_done += 1
            else:
                legal = adapter.legal_moves(sim)
                if not legal:
                    cur = adapter.terminal_value_for_stm(sim)
                    for pn in reversed(path):
                        pn.visits += 1
                        pn.value_sum += cur
                        cur = -cur
                    g.sims_done += 1
                else:
                    enc = adapter.encode_board(sim)
                    pending_by_model.setdefault(eid, []).append((g, path, node, legal, enc, False))

        # Batched evaluation phase — ONE forward pass per active model!
        if pending_by_model:
            t_ev0 = time.perf_counter()
            for eid, batch_items in pending_by_model.items():
                ev = evaluators[eid]
                boards_arr = np.stack([item[4] for item in batch_items], axis=0)
                logits_b, vals_b = ev.evaluate_batch(boards_arr)
                total_batches += 1
                total_leaves += len(batch_items)

                for idx, (g, path, node, legal, _enc, is_root) in enumerate(batch_items):
                    priors = _softmax_legal(logits_b[idx], legal)
                    v = float(vals_b[idx])
                    node.expanded = True
                    node.children = {m: _MCTSNode(priors.get(m, 1e-6)) for m in legal}
                    if is_root:
                        g.root_val = v
                        node.visits += 1
                        node.value_sum += v
                    else:
                        cur = v
                        for pn in reversed(path):
                            pn.visits += 1
                            pn.value_sum += cur
                            cur = -cur
                        g.sims_done += 1
            eval_wall_s += time.perf_counter() - t_ev0

        # Commit moves for any game that reached its target `sims`
        for g in still_active:
            if g.root is not None and g.root.expanded and g.sims_done >= g.spec.sims:
                player = adapter.current_player(g.board)
                rng = g.rng_w if player == 0 else g.rng_b
                if g.root.children:
                    best_mv, best_ch = max(
                        g.root.children.items(),
                        key=lambda kv: (kv[1].visits, -kv[1].q, kv[1].prior + float(rng.uniform(0.0, 1e-6))),
                    )
                    root_est = -best_ch.q if best_ch.visits else g.root_val
                    white_est = root_est if player == 0 else -root_est
                    adapter.apply_move(g.board, best_mv)
                    g.moves.append(best_mv)
                    g.evals.append(round(float(np.clip(white_est, -1.0, 1.0)), 3))
                g.root = None
                g.sims_done = 0

        active = still_active
        _refill()

    total_wall = time.perf_counter() - t_start
    stats = BatchedRunStats(
        games_completed=len(records),
        total_wall_s=round(total_wall, 3),
        games_per_sec=round(len(records) / max(total_wall, 1e-6), 2),
        total_eval_batches=total_batches,
        total_leaf_evals=total_leaves,
        avg_batch_size=round(total_leaves / max(total_batches, 1), 2),
        eval_wall_s=round(eval_wall_s, 3),
        tree_wall_s=round(max(0.0, total_wall - eval_wall_s), 3),
    )
    return records, stats


# --- Built-in Go 9x9 Adapter (exact parity with joseki/tasks/go/mcts.py) ---


class Go9BatchedAdapter:
    """Adapter connecting `joseki.tasks.go.board.GoBoard` to `run_batched_games`."""

    def __init__(self, board_size: int = 9, komi: float = 5.5):
        from ..tasks.go.board import GoBoard, action_to_gtp

        self._GoBoard = GoBoard
        self._action_to_gtp = action_to_gtp
        self.board_size = board_size
        self.komi = komi

    def create_board(self, opening_spec: tuple[str, list[int]]) -> Any:
        _name, opening_moves = opening_spec
        b = self._GoBoard(self.board_size, komi=self.komi)
        for mv in opening_moves:
            b.play(mv)
        return b

    def clone_board(self, board: Any) -> Any:
        return board.clone()

    def current_player(self, board: Any) -> int:
        # In Go, BLACK (1) moves first ("white_id" in MatchRecord = Black / first seat!).
        return 0 if board.turn == 1 else 1

    def legal_moves(self, board: Any) -> list[int]:
        return board.legal_actions()

    def apply_move(self, board: Any, move: int) -> None:
        board.play(move)

    def is_terminal(self, board: Any, plies: int) -> bool:
        return bool(board.is_game_over())

    def terminal_value_for_stm(self, board: Any) -> float:
        margin = board.score_black(self.komi)  # positive = Black wins
        if margin == 0:
            return 0.0
        black_wins = margin > 0
        return 1.0 if ((board.turn == 1) == black_wins) else -1.0

    def encode_board(self, board: Any) -> np.ndarray:
        return board.encode()

    def finalize_record(
        self,
        *,
        game_id: str,
        white: Entrant,
        black: Entrant,
        opening_spec: tuple[str, list[int]],
        board: Any,
        moves: list[int],
        evals: list[float],
        white_ms: float,
        black_ms: float,
    ) -> MatchRecord:
        op_name, op_moves = opening_spec
        margin = board.score_black(self.komi)
        if margin > 0:
            res, sc = f"B+{margin:.1f}", 1.0
        elif margin < 0:
            res, sc = f"W+{abs(margin):.1f}", 0.0
        else:
            res, sc = "Draw", 0.5
        term = "two_passes" if board.is_game_over() else "max_plies"
        all_moves = list(op_moves) + list(moves)
        gtp = [self._action_to_gtp(m, self.board_size) for m in all_moves]
        return MatchRecord(
            game_id=game_id,
            white_id=white.entrant_id,
            black_id=black.entrant_id,
            result=res,
            score_white=sc,
            opening_name=op_name,
            opening_fen=f"go{self.board_size}",
            termination=term,
            plies=len(all_moves),
            moves_san=gtp,
            moves_uci=gtp,
            evals=evals,
            white_avg_ms=white_ms,
            black_avg_ms=black_ms,
        )
