"""Compare a fixed sample of six complete matches using pinned ONNX files, without running any entrant Python."""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from joseki.core.arena import entrant_fingerprint, stable_game_identity
from joseki.core.task import Entrant
from joseki.tasks import get_task
from verify_results import TASKS, seed_hashes
from verify_sources import SOURCES, check, check_file, verify_sources


def replay(directory: Path, name: str) -> int:
    task = get_task(name)
    submissions = pq.read_table(
        directory / "tables/submissions.parquet",
        filters=[("task", "=", name)],
        columns=["submission_id", "artifact_dir", "seeds_json"],
    )
    rows = {row["submission_id"]: row for row in submissions.to_pylist()}
    # Fixed selection, independent of ratings or outcomes.
    players = {}
    for sid in sorted(rows)[:2]:
        row = rows[sid]
        path = directory / row["artifact_dir"] / "seeds/seed_201/model.onnx"
        check_file(path, seed_hashes(row)[201])
        eid = sid + "#s201"
        players[eid] = Entrant(eid, eid, path)
    ids = list(players)
    matches = pq.read_table(
        directory / "tables/matches.parquet",
        filters=[("task", "=", name), ("white_id", "in", ids), ("black_id", "in", ids), ("opening_idx", "=", 0)],
        columns=[
            "game_id",
            "white_id",
            "black_id",
            "game_seed",
            "sims",
            "score_white",
            "result",
            "moves_uci",
            "termination",
            "plies",
        ],
    ).to_pylist()
    check(len(matches) == 2 and {r["white_id"] for r in matches} == set(ids), f"Missing pair for {name}")
    differences = 0
    for row in matches:
        w, b = players[row["white_id"]], players[row["black_id"]]
        game_id, seed = stable_game_identity(
            name, entrant_fingerprint(w), entrant_fingerprint(b), opening_idx=0, sims=row["sims"]
        )
        check((game_id, seed) == (row["game_id"], row["game_seed"]), f"Game fingerprint mismatch for {name}")
        played = task.play_match(w, b, opening_idx=0, game_id=game_id, sims=row["sims"], seed=seed)
        fields = ("score_white", "result", "termination", "plies", "moves_uci")
        changed = [k for k in fields if getattr(played, k) != row[k]]
        if changed:
            differences += 1
            print(f"{name} {game_id} differs in {changed}. Saved {row['result']}, replayed {played.result}.")
        else:
            print(f"{name} {game_id} matched ({played.plies} plies or hands, {played.result}).")
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Pinned local dataset with artifacts/")
    args = parser.parse_args()
    verify_sources()
    for file in ("tables/submissions.parquet", "tables/matches.parquet"):
        check_file(args.directory / file, SOURCES["tables_sha256"][file])
    differences = sum(replay(args.directory, task) for task in TASKS)
    if differences:
        raise SystemExit(f"{differences} sample replays differed. Check numerical runtime and platform versions.")


if __name__ == "__main__":
    main()
