"""Fixed-node PUCT MCTS for N x N Go (9x9 and 19x19) + ONNX & Anchor evaluators."""

from __future__ import annotations

import math
import time
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from ...core.task import Entrant, MatchRecord
from .board import (
    BLACK,
    BOARD_SIZE,
    WHITE,
    GoBoard,
    action_to_gtp,
    default_komi,
    gtp_to_action,
)


class GoEvaluator(Protocol):
    def evaluate(self, board: GoBoard) -> tuple[dict[int, float], float]:
        """Return (prior_probs_over_legal_actions, stm_value_in_[-1, 1])."""
        ...


class RandomGoEvaluator:
    def evaluate(self, board: GoBoard) -> tuple[dict[int, float], float]:
        pass_act = board.pass_action
        legal = board.legal_actions()
        non_eye = [a for a in legal if a != pass_act and not board.is_true_eye(a, board.turn)]
        if non_eye:
            p = 1.0 / len(non_eye)
            priors = {a: (p if a in non_eye else 1e-4) for a in legal}
            s = sum(priors.values())
            return {a: v / s for a, v in priors.items()}, 0.0
        return {pass_act: 1.0}, 0.0


@lru_cache(maxsize=8)
def _pos_bonus(board_size: int) -> np.ndarray:
    """3rd/4th-line opening & influence positional prior for any N x N Go board."""
    out = np.zeros(board_size * board_size, dtype=np.float64)
    center = (board_size - 1) / 2.0
    for r in range(board_size):
        for c in range(board_size):
            edge_r = min(r, board_size - 1 - r)
            edge_c = min(c, board_size - 1 - c)
            edge = min(edge_r, edge_c)
            if edge == 0:
                w = 0.2
            elif edge == 1:
                w = 0.6
            elif edge in (2, 3):
                w = 1.55  # 3rd / 4th line sweet spot
            else:
                dist = math.hypot(r - center, c - center) / max(1.0, center)
                w = 1.35 - 0.2 * dist
            # Slight star-point bonus on 19x19
            if board_size == 19 and r in (3, 9, 15) and c in (3, 9, 15):
                w += 0.25
            out[r * board_size + c] = w
    return out


class TacticalGoEvaluator:
    """Classical N x N Go heuristic anchor: captures, atari rescue, 3rd/4th-line shape + area score."""

    def evaluate(self, board: GoBoard) -> tuple[dict[int, float], float]:
        atari = board.atari_mask()
        legal = board.legal_actions(atari=atari)
        us = board.turn
        them = WHITE if us == BLACK else BLACK
        grid = board.grid
        neighbors = board.neighbors
        pass_act = board.pass_action
        pos = _pos_bonus(board.size)

        weights: dict[int, float] = {}
        non_eye_count = 0
        for a in legal:
            if a == pass_act:
                continue
            if board.is_true_eye(a, us):
                weights[a] = 0.02
                continue
            non_eye_count += 1
            w = float(pos[a])
            for nb in neighbors[a]:
                v = grid[nb]
                if v == them and atari[nb]:
                    w += 10.0  # immediate capture
                elif v == us and atari[nb]:
                    w += 7.0   # save our atari group
                elif v == them:
                    w += 0.8   # contact / pressure
                elif v == us:
                    w += 0.4   # connection
            weights[a] = w

        late_ply = 190 if board.size >= 19 else 55
        max_w = max(weights.values()) if weights else 0.0
        filled_ratio = 1.0 - (non_eye_count / float(board.size * board.size))
        if (
            non_eye_count == 0
            or (board.ply >= late_ply and board.passes >= 1)
            or (board.ply >= late_ply and max_w < 3.0 and filled_ratio >= 0.72)
        ):
            weights[pass_act] = 8.0
        else:
            weights[pass_act] = 0.05

        tot = sum(weights.values()) or 1.0
        priors = {a: w / tot for a, w in weights.items()}

        sb = board.score_black()
        stm_score = sb if us == BLACK else -sb
        scale = 24.0 if board.size >= 19 else 12.0
        val = math.tanh(stm_score / scale)
        return priors, val


class ONNXGoEvaluator:
    def __init__(self, model_path: Path):
        from ...core.onnx_cache import get_cached_onnx_session

        self.sess = get_cached_onnx_session(model_path, intra_op_threads=2)

    def evaluate(self, board: GoBoard) -> tuple[dict[int, float], float]:
        x = board.encode()[None, ...]
        logits, val_arr = self.sess.run(["policy_logits", "value"], {"board": x})
        logits_1d = logits[0]
        v = float(np.clip(val_arr.reshape(-1)[0], -1.0, 1.0))

        legal = board.legal_actions()
        raw = np.array([logits_1d[a] for a in legal], dtype=np.float64)
        raw -= np.max(raw)
        probs = np.exp(np.clip(raw, -40.0, 0.0))
        s = float(np.sum(probs))
        if s <= 0.0 or not math.isfinite(s):
            u = 1.0 / len(legal)
            return {a: u for a in legal}, v
        probs /= s
        return {a: float(p) for a, p in zip(legal, probs)}, v


class _GoNode:
    __slots__ = ("prior", "visits", "value_sum", "children", "expanded")

    def __init__(self, prior: float):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: dict[int, _GoNode] = {}
        self.expanded = False

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


class GoMCTSEngine:
    def __init__(
        self,
        evaluator: GoEvaluator,
        *,
        sims: int = 48,
        c_puct: float = 1.5,
        max_plies: int = 150,
        seed: int = 42,
    ):
        self.evaluator = evaluator
        self.sims = sims
        self.c_puct = c_puct
        self.max_plies = int(max_plies)
        self.rng = np.random.default_rng(seed)

    def choose_action(self, board: GoBoard) -> tuple[int, float, float]:
        t0 = time.perf_counter()
        priors, root_v = self.evaluator.evaluate(board)
        if self.sims <= 1:
            actions = list(priors.keys())
            probs = np.array([priors[a] for a in actions], dtype=np.float64)
            probs /= np.sum(probs)
            act = int(self.rng.choice(actions, p=probs))
            return act, root_v, (time.perf_counter() - t0) * 1000.0

        root = _GoNode(1.0)
        root.expanded = True
        root.children = {a: _GoNode(p) for a, p in priors.items()}
        pass_act = board.pass_action

        for _ in range(self.sims):
            node = root
            path: list[_GoNode] = [node]
            sim = board.clone()

            while node.expanded and node.children:
                sqrt_n = math.sqrt(node.visits + 1)
                best_score = -1e18
                best_act = pass_act
                best_child = None
                for act, ch in node.children.items():
                    u = -ch.q + self.c_puct * ch.prior * sqrt_n / (1 + ch.visits)
                    if u > best_score:
                        best_score = u
                        best_act = act
                        best_child = ch
                assert best_child is not None
                sim.play(best_act)
                node = best_child
                path.append(node)

            if sim.is_game_over(max_plies=self.max_plies):
                sb = sim.score_black()
                stm_sb = sb if sim.turn == BLACK else -sb
                v = 1.0 if stm_sb > 0 else -1.0
            else:
                ch_priors, v = self.evaluator.evaluate(sim)
                node.expanded = True
                node.children = {a: _GoNode(p) for a, p in ch_priors.items()}

            cur_v = v
            for n in reversed(path):
                n.visits += 1
                n.value_sum += cur_v
                cur_v = -cur_v

        best_act, best_child = max(
            root.children.items(),
            key=lambda kv: (kv[1].visits, -kv[1].q, kv[1].prior + self.rng.uniform(0, 1e-6)),
        )
        root_est = -best_child.q if best_child.visits else root_v
        return best_act, float(np.clip(root_est, -1.0, 1.0)), (time.perf_counter() - t0) * 1000.0


def make_go_evaluator(entrant: Entrant) -> GoEvaluator:
    if entrant.is_anchor:
        if entrant.anchor_kind == "random":
            return RandomGoEvaluator()
        if entrant.anchor_kind == "tactical":
            return TacticalGoEvaluator()
        raise ValueError(f"Unknown Go anchor: {entrant.anchor_kind}")
    assert entrant.artifact_path is not None
    return ONNXGoEvaluator(entrant.artifact_path)


def play_go_game(
    black: Entrant,
    white: Entrant,
    *,
    opening_name: str,
    opening_moves: list[str],
    game_id: str,
    board_size: int = BOARD_SIZE,
    komi: float | None = None,
    sims: int = 48,
    max_plies: int | None = None,
    seed: int = 42,
    evaluators: dict[str, GoEvaluator] | None = None,
) -> MatchRecord:
    """In MatchRecord, `white_id` holds Player 1 (Black) and `black_id` holds Player 2 (White)."""
    k = default_komi(board_size) if komi is None else komi
    ply_cap = max_plies if max_plies is not None else (400 if board_size >= 19 else 150)

    ev_b = (evaluators or {}).get(black.entrant_id) or make_go_evaluator(black)
    ev_w = (evaluators or {}).get(white.entrant_id) or make_go_evaluator(white)

    sims_b = 1 if (black.is_anchor and black.anchor_kind == "random") else sims
    sims_w = 1 if (white.is_anchor and white.anchor_kind == "random") else sims

    eng_b = GoMCTSEngine(ev_b, sims=sims_b, max_plies=ply_cap, seed=seed * 2 + 1)
    eng_w = GoMCTSEngine(ev_w, sims=sims_w, max_plies=ply_cap, seed=seed * 2 + 2)

    board = GoBoard(size=board_size, komi=k)
    for m in opening_moves:
        board.play(gtp_to_action(m, board_size))

    start_state = board.to_state_string()
    moves_gtp: list[str] = []
    evals: list[float] = []
    b_times: list[float] = []
    w_times: list[float] = []

    min_resign_ply = 100 if board_size >= 19 else 36
    resign_area_margin = 28.0 if board_size >= 19 else 14.0
    resign_streak = {BLACK: 0, WHITE: 0}
    resigned_side: int | None = None

    while not board.is_game_over(max_plies=ply_cap):
        is_black = board.turn == BLACK
        eng = eng_b if is_black else eng_w
        act, stm_val, ms = eng.choose_action(board)
        if is_black:
            b_times.append(ms)
        else:
            w_times.append(ms)
        moves_gtp.append(action_to_gtp(act, board_size))
        evals.append(round(stm_val if is_black else -stm_val, 3))
        board.play(act)

        # Deterministic resignation when side-to-move's own search AND board area are hopelessly lost.
        side = BLACK if is_black else WHITE
        if board.ply >= min_resign_ply:
            sb_now = board.score_black()
            stm_area = sb_now if is_black else -sb_now
            if stm_val <= -0.90 and stm_area <= -resign_area_margin:
                resign_streak[side] += 1
                if resign_streak[side] >= 3:
                    resigned_side = side
                    break
            else:
                resign_streak[side] = 0

    if resigned_side is not None:
        if resigned_side == BLACK:
            result = "W+R"
            score_p1 = 0.0
        else:
            result = "B+R"
            score_p1 = 1.0
        term = "resignation"
    else:
        sb = board.score_black()
        if sb > 0:
            result = f"B+{sb:.1f}"
            score_p1 = 1.0
        else:
            result = f"W+{-sb:.1f}"
            score_p1 = 0.0
        term = "two_passes" if board.passes >= 2 else "max_plies"
    opening_meta = f"go{board_size}:{','.join(opening_moves)}|{start_state}"

    return MatchRecord(
        game_id=game_id,
        white_id=black.entrant_id,   # P1 = Black (first mover)
        black_id=white.entrant_id,   # P2 = White (second mover)
        result=result,
        score_white=score_p1,
        opening_name=opening_name,
        opening_fen=opening_meta,
        termination=term,
        plies=len(moves_gtp),
        moves_san=moves_gtp,
        moves_uci=moves_gtp,
        evals=evals,
        white_avg_ms=round(sum(b_times) / len(b_times), 2) if b_times else 0.0,
        black_avg_ms=round(sum(w_times) / len(w_times), 2) if w_times else 0.0,
        pgn="",
    )
