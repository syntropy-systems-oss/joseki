"""Duplicate-deal Heads-Up No-Limit Hold'em match runner + ONNX & Anchor policies."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from ...core.task import Entrant, MatchRecord
from .cards import estimate_equity
from .engine import (
    ACTION_ALLIN,
    ACTION_BET_33,
    ACTION_BET_67,
    ACTION_BET_100,
    ACTION_CALL,
    ACTION_FOLD,
    BIG_BLIND,
    STARTING_STACK,
    PokerHandState,
)


class PokerPolicy(Protocol):
    def act(self, state: PokerHandState, rng: np.random.Generator) -> tuple[int, float, float]:
        """Return (chosen_action, est_value_in_[-1, 1], elapsed_ms)."""
        ...


class RandomPokerPolicy:
    """Uniform random legal action anchor (400 Elo floor)."""

    def act(self, state: PokerHandState, rng: np.random.Generator) -> tuple[int, float, float]:
        t0 = time.perf_counter()
        legal = state.legal_actions()
        act = int(rng.choice(legal))
        return act, 0.0, (time.perf_counter() - t0) * 1000.0


class TAGPokerPolicy:
    """Tight-Aggressive (TAG) heuristic anchor using exact Monte-Carlo equity vs pot odds."""

    def __init__(self, *, eq_samples: int = 28):
        self.eq_samples = eq_samples

    def act(self, state: PokerHandState, rng: np.random.Generator) -> tuple[int, float, float]:
        t0 = time.perf_counter()
        legal = state.legal_actions()
        me = state.turn
        eq = estimate_equity(state.holes[me], state.visible_board, rng, samples=self.eq_samples)
        to_call = state.to_call
        pot_odds = to_call / float(max(1, state.pot + to_call))
        val_est = float(np.clip((eq - 0.5) * 2.0, -1.0, 1.0))

        # Strong value hands -> bet/raise proportionally
        if eq >= 0.80:
            for pref in (ACTION_BET_100, ACTION_BET_67, ACTION_ALLIN, ACTION_CALL):
                if pref in legal:
                    return pref, val_est, (time.perf_counter() - t0) * 1000.0
        if eq >= 0.64:
            if rng.random() < 0.72:
                for pref in (ACTION_BET_67, ACTION_BET_33, ACTION_CALL):
                    if pref in legal:
                        return pref, val_est, (time.perf_counter() - t0) * 1000.0
            return ACTION_CALL, val_est, (time.perf_counter() - t0) * 1000.0

        # Medium hands -> call if beating pot odds, or occasional small bet when checked to
        if to_call == 0:
            if eq >= 0.53 and ACTION_BET_33 in legal and rng.random() < 0.45:
                return ACTION_BET_33, val_est, (time.perf_counter() - t0) * 1000.0
            # Occasional balanced bluff with weak hands when checked to
            if eq < 0.30 and ACTION_BET_67 in legal and rng.random() < 0.14:
                return ACTION_BET_67, val_est, (time.perf_counter() - t0) * 1000.0
            return ACTION_CALL, val_est, (time.perf_counter() - t0) * 1000.0

        if eq >= pot_odds + 0.04:
            return ACTION_CALL, val_est, (time.perf_counter() - t0) * 1000.0
        if ACTION_FOLD in legal:
            return ACTION_FOLD, val_est, (time.perf_counter() - t0) * 1000.0
        return ACTION_CALL, val_est, (time.perf_counter() - t0) * 1000.0


class ONNXPokerPolicy:
    """ONNX policy+value evaluator; samples from low-temp softmax over legal actions for GTO mixing."""

    def __init__(self, model_path: Path, *, temperature: float = 0.7):
        from ...core.onnx_cache import get_cached_onnx_session

        self.sess = get_cached_onnx_session(model_path, intra_op_threads=2)
        self.temperature = temperature

    def act(self, state: PokerHandState, rng: np.random.Generator) -> tuple[int, float, float]:
        t0 = time.perf_counter()
        x = state.encode()[None, ...]
        logits, val_arr = self.sess.run(["action_logits", "value"], {"state": x})
        logits_1d = logits[0]
        v = float(np.clip(val_arr.reshape(-1)[0], -1.0, 1.0))

        legal = state.legal_actions()
        raw = np.array([logits_1d[a] for a in legal], dtype=np.float64) / max(0.05, self.temperature)
        raw -= np.max(raw)
        probs = np.exp(np.clip(raw, -40.0, 0.0))
        s = float(np.sum(probs))
        if s <= 0.0 or not math.isfinite(s):
            act = int(rng.choice(legal))
        else:
            probs /= s
            act = int(rng.choice(legal, p=probs))
        return act, v, (time.perf_counter() - t0) * 1000.0


def make_poker_policy(entrant: Entrant) -> PokerPolicy:
    if entrant.is_anchor:
        if entrant.anchor_kind == "random":
            return RandomPokerPolicy()
        if entrant.anchor_kind == "tag":
            return TAGPokerPolicy()
        raise ValueError(f"Unknown Poker anchor: {entrant.anchor_kind}")
    assert entrant.artifact_path is not None
    return ONNXPokerPolicy(entrant.artifact_path)


def _play_single_hand(
    hand: PokerHandState,
    p0: PokerPolicy,
    p1: PokerPolicy,
    rng: np.random.Generator,
) -> tuple[float, list[float], list[float]]:
    t0s: list[float] = []
    t1s: list[float] = []
    while not hand.done:
        if hand.turn == 0:
            act, _v, ms = p0.act(hand, rng)
            t0s.append(ms)
        else:
            act, _v, ms = p1.act(hand, rng)
            t1s.append(ms)
        hand.step(act)
    return hand.payoff_seat0(), t0s, t1s


def play_poker_match(
    player1: Entrant,
    player2: Entrant,
    *,
    opening_name: str,
    deal_seed: int,
    game_id: str,
    duplicate_deals: int = 12,
    seed: int = 42,
    policies: dict[str, PokerPolicy] | None = None,
) -> MatchRecord:
    """Duplicate-deal Heads-Up match: each deal is played twice with seats & hole cards swapped.

    Total hands = 2 * duplicate_deals. Card luck cancels out across paired seats.
    """
    pol1 = (policies or {}).get(player1.entrant_id) or make_poker_policy(player1)
    pol2 = (policies or {}).get(player2.entrant_id) or make_poker_policy(player2)

    deal_rng = np.random.default_rng(deal_seed)
    act_rng = np.random.default_rng(seed * 31 + deal_seed)

    p1_net_chips = 0.0
    p1_times: list[float] = []
    p2_times: list[float] = []
    moves_san: list[str] = []
    evals: list[float] = []
    replay_hands: list[dict] = []

    for d_idx in range(duplicate_deals):
        cards = deal_rng.choice(52, size=9, replace=False)
        h_a = (int(cards[0]), int(cards[1]))
        h_b = (int(cards[2]), int(cards[3]))
        board = (int(cards[4]), int(cards[5]), int(cards[6]), int(cards[7]), int(cards[8]))

        # Leg A: player1 is BTN (seat 0) with h_a, player2 is BB (seat 1) with h_b
        hand_a = PokerHandState(holes=(h_a, h_b), full_board=board)
        pay_a, ta0, ta1 = _play_single_hand(hand_a, pol1, pol2, act_rng)
        p1_net_chips += pay_a
        p1_times.extend(ta0)
        p2_times.extend(ta1)
        cum_bb_a = p1_net_chips / BIG_BLIND
        moves_san.append(f"D{d_idx + 1}A:{pay_a / BIG_BLIND:+.1f}bb")
        evals.append(round(math.tanh(cum_bb_a / 25.0), 3))

        # Leg B (duplicate mirror): player2 is BTN (seat 0) with h_a, player1 is BB (seat 1) with h_b
        hand_b = PokerHandState(holes=(h_a, h_b), full_board=board)
        pay_b, tb0, tb1 = _play_single_hand(hand_b, pol2, pol1, act_rng)
        p1_net_chips -= pay_b
        p2_times.extend(tb0)
        p1_times.extend(tb1)
        cum_bb_b = p1_net_chips / BIG_BLIND
        moves_san.append(f"D{d_idx + 1}B:{-pay_b / BIG_BLIND:+.1f}bb")
        evals.append(round(math.tanh(cum_bb_b / 25.0), 3))

        replay_hands.append(hand_a.to_replay_dict(player1.entrant_id, player2.entrant_id))
        replay_hands.append(hand_b.to_replay_dict(player2.entrant_id, player1.entrant_id))

    net_bb = p1_net_chips / BIG_BLIND
    bb_per_100 = (net_bb / (2 * duplicate_deals)) * 100.0
    result = f"{net_bb:+.1f} BB" if abs(net_bb) > 1e-6 else "0.0 BB"
    if net_bb > 0.5:
        score_p1 = 1.0
    elif net_bb < -0.5:
        score_p1 = 0.0
    else:
        score_p1 = 0.5

    return MatchRecord(
        game_id=game_id,
        white_id=player1.entrant_id,
        black_id=player2.entrant_id,
        result=result,
        score_white=score_p1,
        opening_name=opening_name,
        opening_fen=f"poker:seed={deal_seed}|deals={duplicate_deals}|bb100={bb_per_100:+.1f}",
        termination=f"duplicate_{duplicate_deals * 2}h",
        plies=len(replay_hands),
        moves_san=moves_san,
        moves_uci=moves_san,
        evals=evals,
        white_avg_ms=round(sum(p1_times) / len(p1_times), 3) if p1_times else 0.0,
        black_avg_ms=round(sum(p2_times) / len(p2_times), 3) if p2_times else 0.0,
        pgn="",
        replay={
            "game_type": "poker",
            "p1_id": player1.entrant_id,
            "p2_id": player2.entrant_id,
            "net_bb": round(net_bb, 2),
            "bb_per_100": round(bb_per_100, 1),
            "starting_stack_bb": STARTING_STACK // BIG_BLIND,
            "hands": replay_hands,
        },
    )
