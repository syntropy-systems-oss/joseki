"""Fixed-node PUCT MCTS chess engine + ONNX & Anchor evaluators."""

from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Protocol

import chess
import chess.pgn
import numpy as np

from ...core.task import Entrant, MatchRecord
from .encoding import encode_board, legal_move_map


class Evaluator(Protocol):
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        """Return (prior_probs_over_legal_moves, stm_value_in_[-1, 1])."""
        ...


class RandomEvaluator:
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        moves = list(board.legal_moves)
        if not moves:
            return {}, 0.0
        p = 1.0 / len(moves)
        return {m: p for m in moves}, 0.0


_PIECE_VALS = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.1,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

# Standard material adjudication weights shared identically between training env and arena
_ADJUDICATION_VALS = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


class MaterialEvaluator:
    """Deterministic classical material + center-control anchor evaluator."""

    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        moves = list(board.legal_moves)
        if not moves:
            return {}, 0.0
        us = board.turn
        them = not us
        score = 0.0
        for pt, w in _PIECE_VALS.items():
            if w == 0.0:
                continue
            score += w * (len(board.pieces(pt, us)) - len(board.pieces(pt, them)))
        # Mild capture-first prior for MCTS move ordering.
        weights = []
        for m in moves:
            w = 3.0 if board.is_capture(m) else 1.0
            if m.promotion == chess.QUEEN:
                w += 4.0
            if board.gives_check(m):
                w += 1.5
            weights.append(w)
        tot = sum(weights)
        priors = {m: w / tot for m, w in zip(moves, weights)}
        val = math.tanh(score / 4.5)
        return priors, val


class ONNXEvaluator:
    """Strict ONNXRuntime evaluator (zero custom Python code from entrants)."""

    def __init__(self, model_path: Path):
        from ...core.onnx_cache import get_cached_onnx_session

        self.sess = get_cached_onnx_session(model_path, intra_op_threads=2)

    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        x = encode_board(board)[None, ...]
        logits, val_arr = self.sess.run(["policy_logits", "value"], {"board": x})
        logits_1d = logits[0]
        v = float(np.clip(val_arr.reshape(-1)[0], -1.0, 1.0))

        pairs = legal_move_map(board)
        if not pairs:
            return {}, v
        raw = np.array([logits_1d[idx] for _, idx in pairs], dtype=np.float64)
        raw -= np.max(raw)
        probs = np.exp(np.clip(raw, -40.0, 0.0))
        s = float(np.sum(probs))
        if s <= 0.0 or not math.isfinite(s):
            u = 1.0 / len(pairs)
            return {mv: u for mv, _ in pairs}, v
        probs /= s
        return {mv: float(p) for (mv, _), p in zip(pairs, probs)}, v


class _Node:
    __slots__ = ("prior", "visits", "value_sum", "children", "expanded")

    def __init__(self, prior: float):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: dict[chess.Move, _Node] = {}
        self.expanded = False

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


def _terminal_value(board: chess.Board) -> float | None:
    if board.is_checkmate():
        return -1.0  # side to move is checkmated
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_fifty_moves()
        or board.is_repetition(3)
    ):
        return 0.0
    return None


class MCTSEngine:
    """Fixed-node PUCT MCTS using any Evaluator with dynamic repetition contempt."""

    def __init__(
        self,
        evaluator: Evaluator,
        *,
        sims: int = 64,
        c_puct: float = 1.5,
        seed: int = 42,
        repetition_contempt: float = 0.30,
    ):
        self.evaluator = evaluator
        self.sims = sims
        self.c_puct = c_puct
        self.rng = np.random.default_rng(seed)
        self.repetition_contempt = repetition_contempt

    def choose_move(self, board: chess.Board) -> tuple[chess.Move, float, float]:
        """Returns (best_move, stm_root_value, elapsed_ms)."""
        t0 = time.perf_counter()
        legal = list(board.legal_moves)
        if len(legal) == 1:
            return legal[0], 0.0, (time.perf_counter() - t0) * 1000.0

        priors, root_v = self.evaluator.evaluate(board)
        root_turn = board.turn
        avoid_repeats = root_v > -0.25
        adj_priors: dict[chess.Move, float] = {}
        rep_moves: set[chess.Move] = set()
        if avoid_repeats and len(board.move_stack) >= 4:
            for m in legal:
                p = priors.get(m, 1e-6)
                board.push(m)
                is_rep3 = board.is_repetition(3)
                is_rep2 = (not is_rep3) and board.is_repetition(2)
                board.pop()
                if is_rep3:
                    rep_moves.add(m)
                    p *= 0.01
                elif is_rep2:
                    rep_moves.add(m)
                    p *= 0.12
                adj_priors[m] = p
            s_p = sum(adj_priors.values())
            adj_priors = {m: p / s_p for m, p in adj_priors.items()} if s_p > 0.0 else priors
        else:
            adj_priors = priors

        root = _Node(1.0)
        root.expanded = True
        root.children = {m: _Node(adj_priors.get(m, 1e-6)) for m in legal}
        if self.sims <= 1:
            non_rep_1 = [(m, ch) for m, ch in root.children.items() if m not in rep_moves]
            cands_1 = non_rep_1 if (avoid_repeats and non_rep_1) else list(root.children.items())
            best_mv = max(cands_1, key=lambda kv: kv[1].prior + self.rng.uniform(0, 1e-6))[0]
            return best_mv, root_v, (time.perf_counter() - t0) * 1000.0

        for _ in range(self.sims):
            node = root
            path: list[_Node] = [node]
            sim_board = board.copy(stack=True)

            while node.expanded and node.children:
                sqrt_n = math.sqrt(node.visits + 1)
                best_score = -1e18
                best_mv = None
                best_child = None
                for mv, ch in node.children.items():
                    # Child Q is from opponent's perspective, so negate it.
                    u = -ch.q + self.c_puct * ch.prior * sqrt_n / (1 + ch.visits)
                    if u > best_score:
                        best_score = u
                        best_mv = mv
                        best_child = ch
                assert best_mv is not None and best_child is not None
                sim_board.push(best_mv)
                node = best_child
                path.append(node)

            if len(path) > 1 and sim_board.is_repetition(2):
                if avoid_repeats:
                    v = -self.repetition_contempt if sim_board.turn == root_turn else self.repetition_contempt
                else:
                    v = 0.0
            else:
                tv = _terminal_value(sim_board)
                if tv is not None:
                    v = tv
                else:
                    ch_priors, v = self.evaluator.evaluate(sim_board)
                    node.expanded = True
                    node.children = {m: _Node(p) for m, p in ch_priors.items()}

            # Backpropagate alternating sign
            cur_v = v
            for n in reversed(path):
                n.visits += 1
                n.value_sum += cur_v
                cur_v = -cur_v

        non_rep = [(m, ch) for m, ch in root.children.items() if m not in rep_moves and ch.visits > 0]
        candidates = non_rep if (avoid_repeats and non_rep) else list(root.children.items())
        best_mv, best_child = max(
            candidates,
            key=lambda kv: (kv[1].visits, -kv[1].q, kv[1].prior + self.rng.uniform(0, 1e-6)),
        )
        root_est = -best_child.q if best_child.visits else root_v
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_mv, float(np.clip(root_est, -1.0, 1.0)), elapsed_ms


def make_evaluator(entrant: Entrant) -> Evaluator:
    if entrant.is_anchor:
        if entrant.anchor_kind == "random":
            return RandomEvaluator()
        if entrant.anchor_kind == "material":
            return MaterialEvaluator()
        raise ValueError(f"Unknown anchor kind: {entrant.anchor_kind}")
    assert entrant.artifact_path is not None
    return ONNXEvaluator(entrant.artifact_path)


def score_chess_board(
    board: chess.Board,
    *,
    plies_played: int,
    max_plies: int = 160,
) -> tuple[str, float, str]:
    """Classify terminal or ply-capped chess position cleanly.

    Aligns with `board.is_game_over(claim_draw=True)` so claimable threefold
    repetitions and 50-move draws always score 1/2-1/2 instead of falling
    through to ply-cap material adjudication.
    """
    if board.is_checkmate():
        if board.turn == chess.BLACK:
            return "1-0", 1.0, "checkmate"
        return "0-1", 0.0, "checkmate"
    if board.is_stalemate():
        return "1/2-1/2", 0.5, "stalemate"
    if board.is_insufficient_material():
        return "1/2-1/2", 0.5, "insufficient_material"
    if board.is_repetition(3) or board.can_claim_threefold_repetition():
        return "1/2-1/2", 0.5, "threefold_repetition"
    if board.is_fifty_moves() or board.can_claim_fifty_moves():
        return "1/2-1/2", 0.5, "fifty_moves"
    if board.ply() >= max_plies or plies_played >= max_plies:
        # Adjudicate decisive material edges (>= 5.0 points, e.g. a full rook or more) at ply cap.
        mat_w = sum(_ADJUDICATION_VALS[pt] * len(board.pieces(pt, chess.WHITE)) for pt in _ADJUDICATION_VALS)
        mat_b = sum(_ADJUDICATION_VALS[pt] * len(board.pieces(pt, chess.BLACK)) for pt in _ADJUDICATION_VALS)
        diff = mat_w - mat_b
        if diff >= 5.0:
            return "1-0", 1.0, "adjudicated_material"
        if diff <= -5.0:
            return "0-1", 0.0, "adjudicated_material"
        return "1/2-1/2", 0.5, "max_plies"
    return "1/2-1/2", 0.5, "draw"


def play_chess_game(
    white: Entrant,
    black: Entrant,
    *,
    opening_name: str,
    opening_fen: str,
    game_id: str,
    sims: int = 64,
    max_plies: int = 160,
    seed: int = 42,
    evaluators: dict[str, Evaluator] | None = None,
) -> MatchRecord:
    ev_w = (evaluators or {}).get(white.entrant_id) or make_evaluator(white)
    ev_b = (evaluators or {}).get(black.entrant_id) or make_evaluator(black)

    # Random anchor runs 1 sim so it is pure uniform random (fast & clean 400 Elo floor).
    sims_w = 1 if (white.is_anchor and white.anchor_kind == "random") else sims
    sims_b = 1 if (black.is_anchor and black.anchor_kind == "random") else sims

    eng_w = MCTSEngine(ev_w, sims=sims_w, seed=seed * 2 + 1)
    eng_b = MCTSEngine(ev_b, sims=sims_b, seed=seed * 2 + 2)

    board = chess.Board(opening_fen)
    moves_san: list[str] = []
    moves_uci: list[str] = []
    evals: list[float] = []
    w_times: list[float] = []
    b_times: list[float] = []

    pgn_game = chess.pgn.Game()
    pgn_game.setup(board)
    pgn_game.headers["Event"] = "Joseki Chess Tournament"
    pgn_game.headers["White"] = white.name
    pgn_game.headers["Black"] = black.name
    pgn_game.headers["Opening"] = opening_name
    pgn_node = pgn_game

    termination = "max_plies"
    result = "1/2-1/2"
    score_white = 0.5

    while board.ply() < max_plies and len(moves_uci) < max_plies:
        if board.is_game_over(claim_draw=True):
            break
        is_white = board.turn == chess.WHITE
        eng = eng_w if is_white else eng_b
        mv, stm_val, ms = eng.choose_move(board)
        if is_white:
            w_times.append(ms)
        else:
            b_times.append(ms)

        san = board.san(mv)
        moves_san.append(san)
        moves_uci.append(mv.uci())
        white_eval = stm_val if is_white else -stm_val
        evals.append(round(white_eval, 3))

        board.push(mv)
        pgn_node = pgn_node.add_variation(mv)

    result, score_white, termination = score_chess_board(
        board,
        plies_played=len(moves_uci),
        max_plies=max_plies,
    )

    pgn_game.headers["Result"] = result
    pgn_game.headers["Termination"] = termination
    buf = io.StringIO()
    print(pgn_game, file=buf, end="")

    return MatchRecord(
        game_id=game_id,
        white_id=white.entrant_id,
        black_id=black.entrant_id,
        result=result,
        score_white=score_white,
        opening_name=opening_name,
        opening_fen=opening_fen,
        termination=termination,
        plies=len(moves_uci),
        moves_san=moves_san,
        moves_uci=moves_uci,
        evals=evals,
        white_avg_ms=round(sum(w_times) / len(w_times), 2) if w_times else 0.0,
        black_avg_ms=round(sum(b_times) / len(b_times), 2) if b_times else 0.0,
        pgn=buf.getvalue(),
    )
