"""Canonical side-to-move-oriented Chess tensor & move encoding (shared by arena + workspaces).

Input tensor `board`: float32 shape (18, 8, 8)
  Planes 0..5   : Current side's P, N, B, R, Q, K
  Planes 6..11  : Opponent's     P, N, B, R, Q, K
  Planes 12..15 : Castling rights (us_K, us_Q, them_K, them_Q)
  Plane 16      : En-passant target square (1.0 if legal EP square, else 0.0)
  Plane 17      : Halfmove clock / 100.0 (clamped to [0, 1])

When Black is to move, ranks are flipped vertically (rank -> 7 - rank) so the side
to move ALWAYS plays from rank 0 toward rank 7. Move indices (0..4095) use the same
flipped coordinate frame: `idx = from_sq * 64 + to_sq`.
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

NUM_PLANES = 18
POLICY_SIZE = 4096

_PIECE_ORDER = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


def _flip_sq(sq: int) -> int:
    return sq ^ 56  # vertical rank mirror (rank -> 7 - rank, file unchanged)


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    f, t = move.from_square, move.to_square
    if turn == chess.BLACK:
        f, t = _flip_sq(f), _flip_sq(t)
    return f * 64 + t


def encode_board_uint8(board: chess.Board) -> np.ndarray:
    """Compact uint8 encoding (18, 8, 8). Plane 17 stores halfmove_clock in [0..100]."""
    arr = np.zeros((NUM_PLANES, 8, 8), dtype=np.uint8)
    us = board.turn
    them = not us
    flip = us == chess.BLACK

    for pi, ptype in enumerate(_PIECE_ORDER):
        for sq in board.pieces(ptype, us):
            s = _flip_sq(sq) if flip else sq
            arr[pi, s >> 3, s & 7] = 1
        for sq in board.pieces(ptype, them):
            s = _flip_sq(sq) if flip else sq
            arr[6 + pi, s >> 3, s & 7] = 1

    if board.has_kingside_castling_rights(us):
        arr[12, :, :] = 1
    if board.has_queenside_castling_rights(us):
        arr[13, :, :] = 1
    if board.has_kingside_castling_rights(them):
        arr[14, :, :] = 1
    if board.has_queenside_castling_rights(them):
        arr[15, :, :] = 1

    if board.ep_square is not None:
        s = _flip_sq(board.ep_square) if flip else board.ep_square
        arr[16, s >> 3, s & 7] = 1

    arr[17, :, :] = min(int(board.halfmove_clock), 100)
    return arr


def uint8_to_float32(boards_u8: np.ndarray) -> np.ndarray:
    """Convert (..., 18, 8, 8) uint8 planes to canonical float32 inputs."""
    x = boards_u8.astype(np.float32)
    x[..., 17, :, :] *= 0.01
    return x


def encode_board(board: chess.Board) -> np.ndarray:
    """Canonical float32 (18, 8, 8) tensor for ONNX inference."""
    return uint8_to_float32(encode_board_uint8(board))


def load_npz_dataset(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (boards_float32, policy_int64, value_float32) from train.npz / val.npz."""
    d = np.load(str(path), allow_pickle=False)
    boards = uint8_to_float32(d["boards"])
    policy = d["policy"].astype(np.int64)
    value = d["value"].astype(np.float32)
    return boards, policy, value


def legal_move_map(board: chess.Board) -> list[tuple[chess.Move, int]]:
    """Return legal moves paired with their canonical policy index (0..4095).

    If multiple promotion pieces share a (from, to) pair, queen promotion is kept
    as the canonical representative so each legal index maps cleanly to one move.
    """
    turn = board.turn
    seen: dict[int, chess.Move] = {}
    for mv in board.legal_moves:
        idx = move_to_index(mv, turn)
        if idx not in seen or mv.promotion == chess.QUEEN:
            seen[idx] = mv
    return [(mv, idx) for idx, mv in seen.items()]
