"""Heads-Up No-Limit Texas Hold'em state machine & lossless 117-dim imperfect-information encoder.

Action space (NUM_ACTIONS = 7):
  0 : FOLD
  1 : CHECK / CALL
  2 : BET / RAISE ~0.33x pot
  3 : BET / RAISE ~0.67x pot
  4 : BET / RAISE ~1.00x pot
  5 : BET / RAISE ~2.00x pot
  6 : ALL-IN
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cards import card_str, eval_cards

STARTING_STACK = 200  # 100 Big Blinds (SB=1, BB=2)
SMALL_BLIND = 1
BIG_BLIND = 2
NUM_ACTIONS = 7
NUM_FEATURES = 117
MAX_RAISES_PER_STREET = 4

ACTION_FOLD = 0
ACTION_CALL = 1
ACTION_BET_33 = 2
ACTION_BET_67 = 3
ACTION_BET_100 = 4
ACTION_BET_200 = 5
ACTION_ALLIN = 6

ACTION_NAMES = ("FOLD", "CHECK/CALL", "BET 33%", "BET 67%", "BET POT", "BET 2x", "ALL-IN")
STREET_NAMES = ("Preflop", "Flop", "Turn", "River")


@dataclass
class PokerHandState:
    """Single Heads-Up No-Limit Hold'em hand. Seat 0 = Button/SB, Seat 1 = Big Blind."""

    holes: tuple[tuple[int, int], tuple[int, int]]
    full_board: tuple[int, int, int, int, int]
    stacks: list[int] = field(default_factory=lambda: [STARTING_STACK - SMALL_BLIND, STARTING_STACK - BIG_BLIND])
    street_contrib: list[int] = field(default_factory=lambda: [SMALL_BLIND, BIG_BLIND])
    total_contrib: list[int] = field(default_factory=lambda: [SMALL_BLIND, BIG_BLIND])
    pot: int = SMALL_BLIND + BIG_BLIND
    street: int = 0          # 0=preflop, 1=flop, 2=turn, 3=river
    turn: int = 0            # seat 0 (SB/BTN) acts first preflop
    raises_this_street: int = 0
    actions_this_street: int = 0
    last_full_raise: int = BIG_BLIND
    done: bool = False
    winner: int | None = None  # 0, 1, or None (split)
    folded_seat: int | None = None
    history: list[dict] = field(default_factory=list)

    @property
    def visible_board(self) -> list[int]:
        if self.street == 0:
            return []
        if self.street == 1:
            return list(self.full_board[:3])
        if self.street == 2:
            return list(self.full_board[:4])
        return list(self.full_board[:5])

    @property
    def to_call(self) -> int:
        opp = 1 - self.turn
        return max(0, self.street_contrib[opp] - self.street_contrib[self.turn])

    def _raise_total_for_action(self, action: int) -> int:
        """Compute total street contribution for a bet/raise action."""
        me = self.turn
        opp = 1 - me
        to_call = self.to_call
        max_total = self.street_contrib[me] + self.stacks[me]
        if action == ACTION_ALLIN:
            return max_total
        mult = {ACTION_BET_33: 0.33, ACTION_BET_67: 0.67, ACTION_BET_100: 1.0, ACTION_BET_200: 2.0}[action]
        pot_after_call = self.pot + to_call
        min_raise = max(BIG_BLIND, self.last_full_raise)
        raise_amt = max(min_raise, int(round(pot_after_call * mult)))
        target = self.street_contrib[opp] + raise_amt
        return min(max_total, target)

    def legal_actions(self) -> list[int]:
        if self.done:
            return []
        me = self.turn
        opp = 1 - me
        to_call = self.to_call
        my_stack = self.stacks[me]
        opp_stack = self.stacks[opp]

        acts: list[int] = []
        if to_call > 0:
            acts.append(ACTION_FOLD)
        acts.append(ACTION_CALL)

        # Standard TDA no-limit raising: uncapped raises while both players have chips behind
        can_raise = my_stack > to_call and opp_stack > 0
        if can_raise:
            seen_targets: set[int] = set()
            max_total = self.street_contrib[me] + my_stack
            min_full_total = self.street_contrib[opp] + max(BIG_BLIND, self.last_full_raise)
            for a in (ACTION_BET_33, ACTION_BET_67, ACTION_BET_100, ACTION_BET_200):
                tgt = self._raise_total_for_action(a)
                if tgt < max_total and tgt >= min_full_total and tgt not in seen_targets:
                    seen_targets.add(tgt)
                    acts.append(a)
            acts.append(ACTION_ALLIN)
        return acts

    def step(self, action: int) -> None:
        if self.done:
            return
        legal = self.legal_actions()
        if action not in legal:
            action = ACTION_CALL if ACTION_CALL in legal else legal[0]

        me = self.turn
        opp = 1 - me
        to_call = self.to_call

        if action == ACTION_FOLD:
            self.history.append({"seat": me, "street": self.street, "action": "FOLD", "amount": 0, "pot": self.pot})
            self.done = True
            self.folded_seat = me
            self.winner = opp
            return

        if action == ACTION_CALL:
            paid = min(to_call, self.stacks[me])
            self.stacks[me] -= paid
            self.street_contrib[me] += paid
            self.total_contrib[me] += paid
            self.pot += paid
            label = "CHECK" if paid == 0 else f"CALL {paid}"
            self.history.append({"seat": me, "street": self.street, "action": label, "amount": paid, "pot": self.pot})
            self.actions_this_street += 1

            # Check if betting round closes
            round_closed = (
                self.actions_this_street >= 2 and self.street_contrib[0] == self.street_contrib[1]
            ) or (self.stacks[me] == 0 and to_call > 0)

            if round_closed:
                # Refund any uncalled overbet on all-in call
                if self.street_contrib[opp] > self.street_contrib[me]:
                    refund = self.street_contrib[opp] - self.street_contrib[me]
                    self.stacks[opp] += refund
                    self.street_contrib[opp] -= refund
                    self.total_contrib[opp] -= refund
                    self.pot -= refund
                self._advance_street()
            else:
                self.turn = opp
            return

        # Bet / Raise / All-in
        prev_opp_contrib = self.street_contrib[opp]
        target = self._raise_total_for_action(action)
        paid = max(0, min(self.stacks[me], target - self.street_contrib[me]))
        self.stacks[me] -= paid
        self.street_contrib[me] += paid
        self.total_contrib[me] += paid
        self.pot += paid
        raise_inc = self.street_contrib[me] - prev_opp_contrib
        if raise_inc >= self.last_full_raise:
            self.last_full_raise = raise_inc
        self.raises_this_street += 1
        self.actions_this_street += 1
        label = f"ALL-IN {paid}" if self.stacks[me] == 0 else (f"BET {paid}" if to_call == 0 else f"RAISE to {self.street_contrib[me]}")
        self.history.append({"seat": me, "street": self.street, "action": label, "amount": paid, "pot": self.pot})
        self.turn = opp

    def _advance_street(self) -> None:
        if self.street >= 3 or (self.stacks[0] == 0 or self.stacks[1] == 0):
            # Run out to river & showdown
            self.street = 3
            s0 = eval_cards([*self.holes[0], *self.full_board])
            s1 = eval_cards([*self.holes[1], *self.full_board])
            if s0 > s1:
                self.winner = 0
            elif s1 > s0:
                self.winner = 1
            else:
                self.winner = None
            self.done = True
            return

        self.street += 1
        self.street_contrib = [0, 0]
        self.raises_this_street = 0
        self.actions_this_street = 0
        self.last_full_raise = BIG_BLIND
        self.turn = 1  # Out-of-position (BB) acts first postflop

    def payoff_seat0(self) -> float:
        """Net chip profit for Seat 0 (BTN/SB). Seat 1 profit is -payoff_seat0()."""
        if not self.done:
            return 0.0
        if self.winner == 0:
            return float(self.pot - self.total_contrib[0])
        if self.winner == 1:
            return float(-self.total_contrib[0])
        return float(self.pot * 0.5 - self.total_contrib[0])

    def encode(self, seat: int | None = None) -> np.ndarray:
        """Encode strictly legal, lossless imperfect-information observation as float32[117].

        Layout:
          [0..51]   : Hero hole cards (exact 52-bit multi-hot; card_id = rank*4 + suit)
          [52..103] : Visible community board cards (exact 52-bit multi-hot)
          [104..116]: Scalar hand/betting features (suited, pair, gap, street, btn, pot, stacks, odds, raises, spr, flush)
        """
        me = self.turn if seat is None else seat
        opp = 1 - me
        c1, c2 = self.holes[me]
        if (c1 >> 2) < (c2 >> 2):
            c1, c2 = c2, c1

        x = np.zeros(NUM_FEATURES, dtype=np.float32)
        x[c1] = 1.0
        x[c2] = 1.0

        board = self.visible_board
        suit_cnt = [0, 0, 0, 0]
        for bc in board:
            x[52 + bc] = 1.0
            suit_cnt[bc & 3] += 1

        x[104] = 1.0 if (c1 & 3) == (c2 & 3) else 0.0
        x[105] = 1.0 if (c1 >> 2) == (c2 >> 2) else 0.0
        x[106] = float((c1 >> 2) - (c2 >> 2)) / 12.0
        x[107] = float(self.street) / 3.0
        x[108] = 1.0 if me == 0 else 0.0
        x[109] = float(self.pot) / float(STARTING_STACK)
        x[110] = float(self.stacks[me]) / float(STARTING_STACK)
        x[111] = float(self.stacks[opp]) / float(STARTING_STACK)
        to_call = max(0, self.street_contrib[opp] - self.street_contrib[me])
        x[112] = float(to_call) / float(STARTING_STACK)
        x[113] = float(to_call) / float(max(1, self.pot + to_call))
        x[114] = float(self.raises_this_street) / float(MAX_RAISES_PER_STREET)
        eff_stack = min(self.stacks[me], self.stacks[opp])
        x[115] = min(1.0, float(eff_stack) / float(max(BIG_BLIND, self.pot) * 10.0))
        x[116] = float(max(suit_cnt)) / 5.0
        return x

    def to_replay_dict(self, p0_id: str, p1_id: str) -> dict:
        return {
            "btn_id": p0_id,
            "bb_id": p1_id,
            "btn_hole": [card_str(c) for c in self.holes[0]],
            "bb_hole": [card_str(c) for c in self.holes[1]],
            "board": [card_str(c) for c in self.visible_board],
            "full_board": [card_str(c) for c in self.full_board],
            "pot": self.pot,
            "winner": p0_id if self.winner == 0 else (p1_id if self.winner == 1 else "SPLIT"),
            "btn_net_bb": round(self.payoff_seat0() / BIG_BLIND, 2),
            "actions": self.history,
        }


def deal_hand(rng: np.random.Generator) -> PokerHandState:
    cards = rng.choice(52, size=9, replace=False)
    h0 = (int(cards[0]), int(cards[1]))
    h1 = (int(cards[2]), int(cards[3]))
    board = (int(cards[4]), int(cards[5]), int(cards[6]), int(cards[7]), int(cards[8]))
    return PokerHandState(holes=(h0, h1), full_board=board)


def load_npz_dataset(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(str(path), allow_pickle=False)
    return (
        d["states"].astype(np.float32),
        d["actions"].astype(np.int64),
        d["values"].astype(np.float32),
    )
