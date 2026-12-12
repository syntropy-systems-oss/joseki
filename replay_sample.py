"""Compare fixed samples of complete matches using pinned ONNX files, without running any entrant Python."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

from checkpoint_fingerprints import tournament_fingerprint
from joseki.core.arena import stable_game_identity
from joseki.core.task import Entrant
from joseki.tasks import get_task
from verify_results import TASKS, seed_hashes
from verify_sources import SOURCES, check, check_file, verify_sources


def replay(directory: Path, name: str, *, gemma: bool = False, seed_number: int = 201) -> int:
    task = get_task(name)
    submissions = pq.read_table(
        directory / "tables/submissions.parquet",
        filters=[("task", "=", name)],
        columns=["submission_id", "artifact_dir", "seeds_json"],
    )
    rows = {row["submission_id"]: row for row in submissions.to_pylist()}
    # Fixed selection, independent of ratings or outcomes.
    pair = sorted(rows)[:2]
    if gemma:
        pair = [f"gemma4-26b-a4b-nothink-{name}-{h}" for h in ("prime-agent", "terminus-2")]
    players, fingerprints = {}, {}
    for sid in pair:
        row = rows[sid]
        path = directory / row["artifact_dir"] / f"seeds/seed_{seed_number}/model.onnx"
        check_file(path, seed_hashes(row)[seed_number])
        eid = f"{sid}#s{seed_number}"
        receipt = next(item for item in json.loads(row["seeds_json"]) if item["seed"] == seed_number)
        fingerprints[eid] = tournament_fingerprint(eid, receipt, path)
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
            name, fingerprints[w.entrant_id], fingerprints[b.entrant_id], opening_idx=0, sims=row["sims"]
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
    parser.add_argument(
        "--gemma", action="store_true", help="Compare Gemma Prime Agent and Terminus-2 on all three seeds"
    )
    args = parser.parse_args()
    # One thread matched the archived chess moves on the verification machine.
    threads = os.environ.setdefault("JOSEKI_ONNX_THREADS", "1")
    print(f"Replay setting JOSEKI_ONNX_THREADS={threads}")
    verify_sources()
    for file in ("tables/submissions.parquet", "tables/matches.parquet"):
        check_file(args.directory / file, SOURCES["tables_sha256"][file])
    seeds = (201, 202, 203) if args.gemma else (201,)
    differences = sum(replay(args.directory, task, gemma=args.gemma, seed_number=s) for task in TASKS for s in seeds)
    if differences:
        raise SystemExit(f"{differences} sample replays differed. Check numerical runtime and platform versions.")


if __name__ == "__main__":
    main()
