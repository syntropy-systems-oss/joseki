"""Fast exact 7-card Texas Hold'em hand evaluator and Monte-Carlo equity helper (zero external deps)."""

from __future__ import annotations

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
FULL_DECK = tuple(range(52))


def card_rank(c: int) -> int:
    return c >> 2  # 0 (2) .. 12 (A)


def card_suit(c: int) -> int:
    return c & 3   # 0..3


def card_str(c: int) -> str:
    return f"{RANKS[c >> 2]}{SUITS[c & 3]}"


def parse_card(s: str) -> int:
    s = s.strip()
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


def _find_straight_high(mask: int) -> int:
    """Return high rank (3..12, where 3=5-high wheel, 12=A-high broadway) or -1 if no straight."""
    for hi in range(12, 3, -1):
        if (mask >> (hi - 4)) & 0x1F == 0x1F:
            return hi
    # Wheel straight: A-2-3-4-5 (bits 12, 0, 1, 2, 3)
    if (mask & 0x100F) == 0x100F:
        return 3
    return -1


def eval_cards(cards: list[int] | tuple[int, ...]) -> int:
    """Exact 5-to-7 card Texas Hold'em evaluator. Higher integer strictly beats lower integer.

    Encoding: (category << 20) | (k0 << 16) | (k1 << 12) | (k2 << 8) | (k3 << 4) | k4
    Categories:
      8 = Straight Flush
      7 = Four of a Kind
      6 = Full House
      5 = Flush
      4 = Straight
      3 = Three of a Kind
      2 = Two Pair
      1 = One Pair
      0 = High Card
    """
    rank_counts = [0] * 13
    suit_masks = [0, 0, 0, 0]
    suit_counts = [0, 0, 0, 0]
    all_mask = 0

    for c in cards:
        r = c >> 2
        s = c & 3
        rank_counts[r] += 1
        bit = 1 << r
        all_mask |= bit
        suit_masks[s] |= bit
        suit_counts[s] += 1

    # Check flush / straight flush
    flush_suit = -1
    for s in range(4):
        if suit_counts[s] >= 5:
            flush_suit = s
            break

    if flush_suit >= 0:
        sf_hi = _find_straight_high(suit_masks[flush_suit])
        if sf_hi >= 0:
            return (8 << 20) | (sf_hi << 16)

    # Group ranks by multiplicity (descending rank)
    quads: list[int] = []
    trips: list[int] = []
    pairs: list[int] = []
    singles: list[int] = []
    for r in range(12, -1, -1):
        cnt = rank_counts[r]
        if cnt == 4:
            quads.append(r)
        elif cnt == 3:
            trips.append(r)
        elif cnt == 2:
            pairs.append(r)
        elif cnt == 1:
            singles.append(r)

    if quads:
        q = quads[0]
        kicker = max((r for r in range(12, -1, -1) if rank_counts[r] > 0 and r != q), default=0)
        return (7 << 20) | (q << 16) | (kicker << 12)

    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        p = trips[1] if len(trips) >= 2 else pairs[0]
        return (6 << 20) | (t << 16) | (p << 12)

    if flush_suit >= 0:
        fmask = suit_masks[flush_suit]
        top5: list[int] = []
        for r in range(12, -1, -1):
            if (fmask >> r) & 1:
                top5.append(r)
                if len(top5) == 5:
                    break
        return (5 << 20) | (top5[0] << 16) | (top5[1] << 12) | (top5[2] << 8) | (top5[3] << 4) | top5[4]

    st_hi = _find_straight_high(all_mask)
    if st_hi >= 0:
        return (4 << 20) | (st_hi << 16)

    if trips:
        t = trips[0]
        ks = singles[:2]
        k0 = ks[0] if len(ks) > 0 else 0
        k1 = ks[1] if len(ks) > 1 else 0
        return (3 << 20) | (t << 16) | (k0 << 12) | (k1 << 8)

    if len(pairs) >= 2:
        p0, p1 = pairs[0], pairs[1]
        rem = [r for r in range(12, -1, -1) if rank_counts[r] > 0 and r != p0 and r != p1]
        k0 = rem[0] if rem else 0
        return (2 << 20) | (p0 << 16) | (p1 << 12) | (k0 << 8)

    if pairs:
        p0 = pairs[0]
        ks = singles[:3]
        k0 = ks[0] if len(ks) > 0 else 0
        k1 = ks[1] if len(ks) > 1 else 0
        k2 = ks[2] if len(ks) > 2 else 0
        return (1 << 20) | (p0 << 16) | (k0 << 12) | (k1 << 8) | (k2 << 4)

    top = singles[:5]
    while len(top) < 5:
        top.append(0)
    return (top[0] << 16) | (top[1] << 12) | (top[2] << 8) | (top[3] << 4) | top[4]


def preflop_strength(c1: int, c2: int) -> float:
    """Fast Chen-like normalized preflop hand strength in [0.0, 1.0]."""
    r1, r2 = c1 >> 2, c2 >> 2
    if r1 < r2:
        r1, r2 = r2, r1
    suited = (c1 & 3) == (c2 & 3)
    pair = r1 == r2
    gap = r1 - r2
    score = (r1 + 2) / 14.0 * 0.55 + (r2 + 2) / 14.0 * 0.25
    if pair:
        score += 0.28 + (r1 / 12.0) * 0.14
    if suited:
        score += 0.06
    if not pair and gap <= 2 and r2 >= 3:
        score += 0.04
    elif gap >= 5:
        score -= 0.06
    return float(max(0.05, min(0.99, score)))


def estimate_equity(
    hole: tuple[int, int],
    board: list[int],
    rng: np.random.Generator,
    *,
    samples: int = 32,
) -> float:
    """Fast Monte-Carlo win+tie equity vs random opponent range."""
    if not board:
        return preflop_strength(hole[0], hole[1])
    used = set(hole) | set(board)
    rem = np.array([c for c in FULL_DECK if c not in used], dtype=np.int32)
    need_board = 5 - len(board)
    draw_n = need_board + 2
    wins = 0.0
    for _ in range(samples):
        drawn = rng.choice(rem, size=draw_n, replace=False)
        full_board = board + [int(x) for x in drawn[:need_board]]
        opp_hole = (int(drawn[need_board]), int(drawn[need_board + 1]))
        my_s = eval_cards([hole[0], hole[1], *full_board])
        op_s = eval_cards([opp_hole[0], opp_hole[1], *full_board])
        if my_s > op_s:
            wins += 1.0
        elif my_s == op_s:
            wins += 0.5
    return wins / samples
