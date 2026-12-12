"""Curated 9x9 and 19x19 Go openings (balanced fuseki & joseki sequences played as paired B/W matches)."""

from __future__ import annotations

# 9x9 openings: (name, list of GTP moves played before engines take over)
SEALED_OPENINGS_9: list[tuple[str, list[str]]] = [
    ("Tengen vs 4-4", ["E5", "C3"]),
    ("Tengen vs 3-4", ["E5", "G4"]),
    ("Parallel 4-4", ["D4", "F6"]),
    ("Cross 4-4", ["D6", "F6"]),
    ("High-Low 4-4/3-3", ["F4", "C7"]),
    ("Komoku Mirror", ["C4", "G6"]),
    ("3-4 vs 5-5", ["D3", "E5"]),
    ("3-5 vs 5-5", ["C5", "E5"]),
    ("4-4 vs 5-4", ["D6", "F5"]),
    ("4-4 vs 4-5", ["F6", "D5"]),
    ("Double 3-4", ["D3", "F7"]),
    ("Opposite 3-3", ["C3", "G7"]),
    ("4-3 vs 6-5", ["D3", "F5"]),
    ("Center Fight", ["E5", "E4", "D5", "F5"]),
    ("Split Opening", ["C6", "G4"]),
    ("Balanced 4-Ply", ["D6", "F4", "F6", "D4"]),
]

DEV_OPENINGS_9: list[tuple[str, list[str]]] = [
    ("Empty Board", []),
    ("Tengen Start", ["E5", "D4"]),
    ("Low Corners", ["C3", "G3"]),
    ("Near Center", ["D5", "F5"]),
]

# 19x19 classic fuseki & joseki openings (16 neutral balanced openings, disjoint from DEV_OPENINGS_19)
SEALED_OPENINGS_19: list[tuple[str, list[str]]] = [
    ("Sanrensei", ["Q16", "D4", "Q4", "D16", "Q10", "F3"]),
    ("Kobayashi Fuseki", ["Q16", "D4", "D16", "Q4", "F3", "O3"]),
    ("Low Chinese", ["Q16", "D4", "Q4", "D16", "Q10", "C6"]),
    ("High Chinese", ["Q16", "D4", "Q4", "D16", "P10", "F3"]),
    ("Mini-Chinese", ["Q16", "D4", "Q3", "D16", "O3", "F3"]),
    ("Shusaku Opening", ["Q16", "D16", "R4", "D4", "O3", "C6"]),
    ("Parallel Star Points", ["Q16", "D16", "Q4", "D4"]),
    ("Cross Star Points", ["Q16", "D4", "D16", "Q4"]),
    ("3-3 Invasion Joseki", ["Q16", "D4", "Q4", "D16", "R17", "Q17"]),
    ("Komoku Knight Enclosure", ["Q16", "D4", "R4", "D16", "O3", "F3"]),
    ("Double Wing Formation", ["Q16", "D4", "D16", "Q4", "K17", "F3"]),
    ("Star-Point & Tengen", ["Q16", "D4", "K10", "Q4"]),
    ("Takamoku Opening", ["Q15", "D4", "Q4", "D16", "O17", "F3"]),
    ("Mokuhazushi Opening", ["R15", "D4", "Q4", "D16", "O17", "C6"]),
    ("Opposite Komoku", ["R16", "C4", "D16", "Q4"]),
    ("Split Diagonal", ["Q16", "D4", "C16", "R4", "O17", "F17"]),
]

DEV_OPENINGS_19: list[tuple[str, list[str]]] = [
    ("Empty 19x19", []),
    ("Single Corner", ["Q16", "D4"]),
    ("Double Komoku Dev", ["Q16", "C4", "Q3", "D16"]),
    ("Komoku Start", ["Q16", "D4", "R4", "D16"]),
]

# Backward-compatible aliases (9x9)
SEALED_OPENINGS = SEALED_OPENINGS_9
DEV_OPENINGS = DEV_OPENINGS_9


def openings_for_size(board_size: int) -> tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]:
    if board_size >= 19:
        return SEALED_OPENINGS_19, DEV_OPENINGS_19
    return SEALED_OPENINGS_9, DEV_OPENINGS_9
