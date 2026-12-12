"""Fast, self-contained N x N Go engine (9x9 and 19x19, Tromp-Taylor area scoring, ko/superko).

Action space (POLICY_SIZE = N*N + 1):
  0 .. N*N - 1 : intersection (row * N + col), where row 0 is top (rank N) and col 0 is 'A'
  N*N          : PASS

Canonical input tensor `board`: float32 shape (9, N, N)
  Plane 0 : current player's stones
  Plane 1 : opponent's stones
  Plane 2 : empty intersections
  Plane 3 : legal move mask for current player
  Plane 4 : last move played (1-hot, all 0 if pass/start)
  Plane 5 : 2nd-to-last move played (1-hot)
  Plane 6 : stones currently in atari (exactly 1 liberty)
  Plane 7 : color to play (all 1.0 if Black, all 0.0 if White)
  Plane 8 : komi / 10.0 (e.g. 0.55 for 9x9, 0.75 for 19x19)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

# Default 9x9 constants kept for backward compatibility
BOARD_SIZE = 9
NUM_CELLS = BOARD_SIZE * BOARD_SIZE  # 81
PASS_ACTION = NUM_CELLS              # 81
POLICY_SIZE = NUM_CELLS + 1          # 82
NUM_PLANES = 9
KOMI = 5.5

EMPTY = 0
BLACK = 1
WHITE = 2

_COLS = "ABCDEFGHJKLMNOPQRST"  # standard Go coordinates skip 'I'


def default_komi(board_size: int) -> float:
    return 7.5 if board_size >= 13 else 5.5


@lru_cache(maxsize=8)
def neighbors_table(board_size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            nr * board_size + nc
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            if 0 <= nr < board_size and 0 <= nc < board_size
        )
        for r in range(board_size)
        for c in range(board_size)
    )


@lru_cache(maxsize=8)
def diagonals_table(board_size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            nr * board_size + nc
            for nr, nc in ((r - 1, c - 1), (r - 1, c + 1), (r + 1, c - 1), (r + 1, c + 1))
            if 0 <= nr < board_size and 0 <= nc < board_size
        )
        for r in range(board_size)
        for c in range(board_size)
    )


NEIGHBORS: tuple[tuple[int, ...], ...] = neighbors_table(BOARD_SIZE)


def action_to_gtp(action: int, board_size: int = BOARD_SIZE) -> str:
    if action == board_size * board_size:
        return "PASS"
    r, c = divmod(action, board_size)
    return f"{_COLS[c]}{board_size - r}"


def gtp_to_action(coord: str, board_size: int = BOARD_SIZE) -> int:
    s = coord.strip().upper()
    if s in ("PASS", ""):
        return board_size * board_size
    c = _COLS.index(s[0])
    r = board_size - int(s[1:])
    return r * board_size + c


class GoBoard:
    """Fast N x N Go state (9x9 or 19x19) with exact captures, ko, superko, and Tromp-Taylor scoring."""

    __slots__ = (
        "size",
        "num_cells",
        "pass_action",
        "policy_size",
        "komi",
        "neighbors",
        "diagonals",
        "grid",
        "turn",
        "ko_point",
        "passes",
        "last_move",
        "prev_move",
        "captures_b",
        "captures_w",
        "ply",
        "history",
    )

    def __init__(self, size: int = BOARD_SIZE, *, komi: float | None = None) -> None:
        if size < 5 or size > 19:
            raise ValueError(f"Unsupported Go board size {size}; expected 5..19.")
        self.size: int = size
        self.num_cells: int = size * size
        self.pass_action: int = self.num_cells
        self.policy_size: int = self.num_cells + 1
        self.komi: float = default_komi(size) if komi is None else float(komi)
        self.neighbors = neighbors_table(size)
        self.diagonals = diagonals_table(size)
        self.grid: list[int] = [EMPTY] * self.num_cells
        self.turn: int = BLACK
        self.ko_point: int | None = None
        self.passes: int = 0
        self.last_move: int | None = None
        self.prev_move: int | None = None
        self.captures_b: int = 0  # white stones captured by Black
        self.captures_w: int = 0  # black stones captured by White
        self.ply: int = 0
        self.history: set[bytes] = {bytes(self.grid)}

    def clone(self) -> GoBoard:
        b = GoBoard.__new__(GoBoard)
        b.size = self.size
        b.num_cells = self.num_cells
        b.pass_action = self.pass_action
        b.policy_size = self.policy_size
        b.komi = self.komi
        b.neighbors = self.neighbors
        b.diagonals = self.diagonals
        b.grid = self.grid.copy()
        b.turn = self.turn
        b.ko_point = self.ko_point
        b.passes = self.passes
        b.last_move = self.last_move
        b.prev_move = self.prev_move
        b.captures_b = self.captures_b
        b.captures_w = self.captures_w
        b.ply = self.ply
        b.history = self.history.copy()
        return b

    def _group_and_libs(self, start: int) -> tuple[list[int], set[int]]:
        color = self.grid[start]
        stack = [start]
        visited = {start}
        libs: set[int] = set()
        grid = self.grid
        neighbors = self.neighbors
        while stack:
            cur = stack.pop()
            for nb in neighbors[cur]:
                v = grid[nb]
                if v == EMPTY:
                    libs.add(nb)
                elif v == color and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        return list(visited), libs

    def is_legal(self, action: int, *, atari: list[int] | None = None) -> bool:
        if action == self.pass_action:
            return True
        if action < 0 or action >= self.num_cells:
            return False
        grid = self.grid
        if grid[action] != EMPTY or action == self.ko_point:
            return False

        us = self.turn
        them = WHITE if us == BLACK else BLACK
        nbs = self.neighbors[action]

        has_empty_nb = False
        has_enemy_atari = False
        for nb in nbs:
            v = grid[nb]
            if v == EMPTY:
                has_empty_nb = True
            elif v == them and (atari is None or atari[nb]):
                has_enemy_atari = True

        # O(1) fast path: empty neighbor + no adjacent enemy in atari => cannot be suicide and cannot capture
        # (non-capturing move strictly increases stone count so positional superko is impossible).
        if has_empty_nb and not has_enemy_atari:
            return True

        grid[action] = us
        captured: list[int] = []
        checked_enemy: set[int] = set()
        for nb in nbs:
            if grid[nb] == them and nb not in checked_enemy:
                grp, libs = self._group_and_libs(nb)
                checked_enemy.update(grp)
                if not libs:
                    captured.extend(grp)

        if not captured and not has_empty_nb:
            _, my_libs = self._group_and_libs(action)
            if not my_libs:
                grid[action] = EMPTY
                return False

        if captured:
            for s in captured:
                grid[s] = EMPTY
            state_key = bytes(grid)
            for s in captured:
                grid[s] = them
            grid[action] = EMPTY
            return state_key not in self.history

        grid[action] = EMPTY
        return True

    def legal_actions(self, *, atari: list[int] | None = None) -> list[int]:
        if atari is None:
            atari = self.atari_mask()
        res = [a for a in range(self.num_cells) if self.is_legal(a, atari=atari)]
        res.append(self.pass_action)
        return res

    def is_true_eye(self, pt: int, color: int) -> bool:
        """Simple heuristic for avoiding self-eye filling in random/tactical rollouts."""
        grid = self.grid
        if grid[pt] != EMPTY:
            return False
        for nb in self.neighbors[pt]:
            if grid[nb] != color:
                return False
        them = WHITE if color == BLACK else BLACK
        diags = self.diagonals[pt]
        enemy_diag = sum(1 for d in diags if grid[d] == them)
        if len(diags) < 4:
            return enemy_diag == 0
        return enemy_diag <= 1

    def play(self, action: int) -> int:
        """Apply a legal action. Returns number of opponent stones captured."""
        us = self.turn
        them = WHITE if us == BLACK else BLACK
        self.prev_move = self.last_move
        self.last_move = action
        self.ply += 1

        if action == self.pass_action:
            self.passes += 1
            self.ko_point = None
            self.turn = them
            return 0

        self.passes = 0
        grid = self.grid
        grid[action] = us

        captured: list[int] = []
        checked_enemy: set[int] = set()
        for nb in self.neighbors[action]:
            if grid[nb] == them and nb not in checked_enemy:
                grp, libs = self._group_and_libs(nb)
                checked_enemy.update(grp)
                if not libs:
                    captured.extend(grp)

        for s in captured:
            grid[s] = EMPTY

        if us == BLACK:
            self.captures_b += len(captured)
        else:
            self.captures_w += len(captured)

        # Simple ko: single stone captured by a single-stone group with 1 liberty
        self.ko_point = None
        if len(captured) == 1:
            my_grp, my_libs = self._group_and_libs(action)
            if len(my_grp) == 1 and len(my_libs) == 1:
                self.ko_point = captured[0]

        self.history.add(bytes(grid))
        self.turn = them
        return len(captured)

    def is_game_over(self, max_plies: int | None = None) -> bool:
        limit = max_plies if max_plies is not None else (400 if self.size >= 19 else 150)
        return self.passes >= 2 or self.ply >= limit

    def score_black(self, komi: float | None = None) -> float:
        """Tromp-Taylor Chinese area score: (black_stones + black_territory) - (white_stones + white_territory) - komi."""
        k = self.komi if komi is None else komi
        grid = self.grid
        neighbors = self.neighbors
        b_area = 0
        w_area = 0
        visited = [False] * self.num_cells

        for i in range(self.num_cells):
            v = grid[i]
            if v == BLACK:
                b_area += 1
            elif v == WHITE:
                w_area += 1
            elif not visited[i]:
                stack = [i]
                visited[i] = True
                region_len = 1
                touches_b = False
                touches_w = False
                while stack:
                    cur = stack.pop()
                    for nb in neighbors[cur]:
                        nv = grid[nb]
                        if nv == EMPTY and not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
                            region_len += 1
                        elif nv == BLACK:
                            touches_b = True
                        elif nv == WHITE:
                            touches_w = True
                if touches_b and not touches_w:
                    b_area += region_len
                elif touches_w and not touches_b:
                    w_area += region_len

        return float(b_area - w_area) - k

    def atari_mask(self) -> list[int]:
        """Binary N*N-len list marking every stone belonging to a group with exactly 1 liberty."""
        mask = [0] * self.num_cells
        seen = [False] * self.num_cells
        grid = self.grid
        for i in range(self.num_cells):
            if grid[i] != EMPTY and not seen[i]:
                grp, libs = self._group_and_libs(i)
                for s in grp:
                    seen[s] = True
                if len(libs) == 1:
                    for s in grp:
                        mask[s] = 1
        return mask

    def to_state_string(self) -> str:
        """Compact N*N-char string ('B','W','.') for replay serialization."""
        mp = (".", "B", "W")
        return "".join(mp[v] for v in self.grid)

    def encode_uint8(self) -> np.ndarray:
        """Compact uint8 (9, N, N) tensor; plane 8 stores round(komi*10)."""
        n = self.size
        arr = np.zeros((NUM_PLANES, n, n), dtype=np.uint8)
        us = self.turn
        them = WHITE if us == BLACK else BLACK
        g = np.asarray(self.grid, dtype=np.uint8).reshape(n, n)
        arr[0] = (g == us).astype(np.uint8)
        arr[1] = (g == them).astype(np.uint8)
        arr[2] = (g == EMPTY).astype(np.uint8)
        atari = self.atari_mask()
        for a in range(self.num_cells):
            if self.is_legal(a, atari=atari):
                arr[3, a // n, a % n] = 1
        if self.last_move is not None and self.last_move < self.num_cells:
            arr[4, self.last_move // n, self.last_move % n] = 1
        if self.prev_move is not None and self.prev_move < self.num_cells:
            arr[5, self.prev_move // n, self.prev_move % n] = 1
        arr[6] = np.asarray(atari, dtype=np.uint8).reshape(n, n)
        if us == BLACK:
            arr[7, :, :] = 1
        arr[8, :, :] = int(round(self.komi * 10))
        return arr

    def encode(self) -> np.ndarray:
        return uint8_to_float32(self.encode_uint8())


def uint8_to_float32(boards_u8: np.ndarray) -> np.ndarray:
    x = boards_u8.astype(np.float32)
    x[..., 8, :, :] *= 0.01  # 55 -> 0.55, 75 -> 0.75 (komi / 10)
    return x


def load_npz_dataset(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(str(path), allow_pickle=False)
    boards = uint8_to_float32(d["boards"])
    policy = d["policy"].astype(np.int64)
    value = d["value"].astype(np.float32)
    return boards, policy, value
