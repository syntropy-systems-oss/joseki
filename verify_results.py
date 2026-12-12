"""Offline checks for the pinned Joseki dataset. No provider calls, training or ONNX execution."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from checkpoint_fingerprints import LAYOUTS, tournament_fingerprint
from joseki.config import compute_base_state_sha256, load_config
from joseki.core.arena import entrant_fingerprint, stable_game_identity
from joseki.core.elo import compute_elo_ratings
from joseki.core.pool import _parent_submission_id
from joseki.core.task import MatchRecord
from joseki.env_factory import build_readonly_env, init_minimal_workspace
from joseki.tasks import get_task
from verify_sources import ROOT, RUNS, SOURCES, check, check_file, verify_sources

# task -> number of non-anchor submissions, simulation parameter, archived match count
TASKS = {"chess": (82, 48, 367536), "go": (78, 32, 332760), "poker": (83, 1, 435059)}
COLUMNS = [
    "game_id",
    "white_id",
    "black_id",
    "score_white",
    "opening_idx",
    "repeat",
    "sims",
    "game_seed",
    "rules_version",
    "result",
    "plies",
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def seed_hashes(submission: dict) -> dict[int, str]:
    seeds = json.loads(submission["seeds_json"])
    check([s["seed"] for s in seeds] == [201, 202, 203], f"Unexpected seeds for {submission['submission_id']}")
    return {s["seed"]: s["sha256"] for s in seeds}


def check_submissions(directory: Path, *, bundles: bool) -> dict[str, dict]:
    rows = pq.read_table(directory / "tables/submissions.parquet").to_pylist()
    by_id = {}
    for row in rows:
        sid = row["submission_id"]
        if sid in by_id:
            old = by_id[sid]
            check(
                old["task"] == row["task"]
                and old["artifact_dir"] == row["artifact_dir"]
                and seed_hashes(old) == seed_hashes(row)
                and old["train_py"] == row["train_py"],
                f"Conflicting repeated submission {sid}",
            )
        by_id[sid] = row
    check(set(by_id) == set(RUNS), "Receipt index and submission IDs disagree")
    check(len(rows) == 249 and len(by_id) == 243, "Unexpected submission counts")
    repacked = {
        f"{sid}#s{seed['seed']}"
        for sid, row in by_id.items()
        for seed in json.loads(row["seeds_json"])
        if seed["sha256"] != seed["original_graded_sha256"]
    }
    check(repacked == set(LAYOUTS) and len(repacked) == 9, "Unexpected set of repacked checkpoints")
    events = pq.read_table(directory / "tables/traces.parquet").to_pylist()
    unique = {(e["task"], e["submission_id"], e["event_idx"]): e for e in events}
    check(all(unique[e["task"], e["submission_id"], e["event_idx"]] == e for e in events), "Conflicting trace rows")
    check(len(events) == 8156 and len(unique) == 7723, "Unexpected trace counts")
    distinct = len({h for row in by_id.values() for h in seed_hashes(row).values()})
    print(f"Submissions {len(rows)} rows, {len(by_id)} IDs. Traces {len(events)} rows, {len(unique)} events.")
    print(f"Checkpoint slots {len(by_id) * 3}, distinct checkpoint hashes {distinct}.")
    if bundles:
        check_bundles(directory, by_id)
    return by_id


def check_bundles(directory: Path, by_id: dict[str, dict]) -> None:
    """Hash only the indexed files. Never import a submitted recipe or load an ONNX graph."""
    cfg = load_config(ROOT / "joseki.config.json")
    with tempfile.TemporaryDirectory() as tmp:
        base = {}
        for task in TASKS:
            ws, env = Path(tmp) / task / "workspace", Path(tmp) / task / "env"
            starter = init_minimal_workspace(task, ws)
            build_readonly_env(task, env)
            base[task] = starter, compute_base_state_sha256(ws, env)
    for sid, row in by_id.items():
        task, source, run_sha, manifest_sha = RUNS[sid]
        root = directory / row["artifact_dir"]
        check_file(root / "manifest.json", manifest_sha)
        check_file(root / "run.json", run_sha)
        mf, run = read_json(root / "manifest.json"), read_json(root / "run.json")
        check(mf["submission_id"] == run["run_id"] == sid and task == row["task"] == mf["task"] == run["task"], sid)
        check(run["joseki_code_sha256"] == SOURCES["versions"][source]["sha256"], f"Source mismatch for {sid}")
        check((run["starter_train_sha256"], run["base_state_sha256"]) == base[task], f"Base state mismatch for {sid}")
        game = cfg.games[task]
        for key in ("compute_budget", "train_budget"):
            check(run["ledger"][key] == getattr(game, key).to_dict(), f"{key} mismatch for {sid}")
        for key in ("max_turns", "max_no_edit_turns", "max_billed_tokens", "max_wall_seconds", "max_submit_attempts"):
            check(run["ledger"][key] == getattr(cfg, key), f"{key} mismatch for {sid}")
        check(mf["files"]["train.py"] == run["final_train_sha256"], f"Recipe mismatch for {sid}")
        hashes = seed_hashes(row)
        check({s["seed"]: s["sha256"] for s in mf["seeds"]} == hashes, f"Seed mismatch for {sid}")
        for seed, sha in hashes.items():
            check(mf["files"][f"seeds/seed_{seed}/model.onnx"] == sha, f"Seed file mismatch for {sid}")
        for name, sha in mf["files"].items():
            check(not Path(name).is_absolute() and ".." not in Path(name).parts, f"Invalid manifest path {name}")
            check_file(root / name, sha)
        for seed in mf["seeds"]:
            eid = f"{sid}#s{seed['seed']}"
            tournament_fingerprint(eid, seed, root / "seeds" / f"seed_{seed['seed']}" / "model.onnx")
        check((root / "train.py").read_text(encoding="utf-8") == row["train_py"], f"Submission text mismatch for {sid}")
    print(f"Verified {len(by_id)} bundles, source receipts, base states and budgets.")
    print(f"Reconstructed {len(LAYOUTS)} original graphs and weight files from packed checkpoints.")


def load_games(directory: Path, task: str, fps: dict[str, str]) -> list[MatchRecord]:
    """Keep the physical ordering used by the exporter and skip large nested replay columns."""
    table = pq.read_table(directory / "tables/matches.parquet", filters=[("task", "=", task)], columns=COLUMNS)
    _, sims, expected = TASKS[task]
    check(table.num_rows == expected, f"Unexpected row count for {task}")
    slots = set()
    games = []
    for batch in table.to_batches():
        for gid, w, b, score, op, rep, sim, seed, rules, result, plies in zip(*(c.to_pylist() for c in batch.columns)):
            w, b = sys.intern(w), sys.intern(b)
            check(w != b and w in fps and b in fps, f"Unknown pairing for {gid}")
            check(rules == "v3" and sim == sims and rep == 0 and 0 <= op < (16 if task == "poker" else 6), gid)
            identity = stable_game_identity(
                task, fps[w], fps[b], opening_idx=op, repeat=rep, sims=sim, rules_version=rules
            )
            check(identity == (gid, seed), f"Game ID or RNG seed mismatch for {gid}")
            check((w, b, op) not in slots, f"Repeated schedule slot for {gid}")
            slots.add((w, b, op))
            games.append(
                MatchRecord(
                    game_id=gid,
                    white_id=w,
                    black_id=b,
                    result=result,
                    score_white=score,
                    opening_name="",
                    opening_fen="",
                    termination="",
                    plies=plies,
                    moves_san=[],
                    moves_uci=[],
                    evals=[],
                    white_avg_ms=0,
                    black_avg_ms=0,
                    opening_idx=op,
                    repeat=rep,
                )
            )
    required = len(fps) * (len(fps) - 1) * 6
    check(sum(op < 6 for _, _, op in slots) == required, f"Incomplete common schedule for {task}")
    return games


def check_poker(games: list[MatchRecord], native: dict) -> None:
    """Native BB/100 uses the common six deal packs and removes within-submission matches."""
    values = defaultdict(list)
    check(len(games) == native["matches_used"], "Wrong poker calibration scope")
    for game in games:
        w, b = _parent_submission_id(game.white_id), _parent_submission_id(game.black_id)
        if w == b:
            continue
        check(game.plies == 24, game.game_id)
        bb100 = float(game.result.split()[0]) * 100 / game.plies
        values[w].append(bb100)
        values[b].append(-bb100)
    for row in native["leaderboard"]:
        data = values[row["id"]]
        margin = 1.96 * float(np.std(data, ddof=1)) / len(data) ** 0.5
        check(
            len(data) == row["pool_no_sibling_matches"]
            and round(float(np.mean(data)), 1) == row["pool_no_sibling_bb100"]
            and round(margin, 1) == row["pool_no_sibling_ci95"],
            f"Poker BB/100 or margin mismatch for {row['id']}",
        )
    print(f"Poker BB/100 and 95% margins matched for {len(values)} rows.")


def check_external_counts(task: str, native: dict, n_games: int) -> None:
    # Published calibration cells contain aggregate outcomes, without every external game or its seed assignment.
    cells = [cell for row in native["calibration_raw"].values() for cell in row.values()]
    check(n_games == native["tournament_games_used"], task)
    check(all(c["w"] + c.get("d", 0) + c["l"] == c["games"] for c in cells), task)
    total = sum(c["games"] for c in cells)
    check(total == native["calibration_games_used"], f"Calibration counts disagree for {task}")
    print(f"{task} external calibration totals reconcile ({total} games). External rating fit unverified.")


def check_seed_summary(common: list[MatchRecord], entrant_ids: list[str], lb: dict, options: dict) -> None:
    by_parent = defaultdict(list)
    for entry in compute_elo_ratings(entrant_ids, common, n_bootstrap=0, **options):
        by_parent[_parent_submission_id(entry.entrant_id)].append(entry.elo)
    for sid, row in lb.items():
        if row["is_anchor"]:
            continue
        values = by_parent[sid]
        result = (
            len(values),
            round(float(np.mean(values)), 1),
            round(float(np.std(values)), 1),
            min(values),
            max(values),
        )
        expected = tuple(row[key] for key in ("num_seeds", "mean_elo", "seed_std", "min_elo", "max_elo"))
        check(result == expected, f"Seed summary mismatch for {sid}, got {result}, expected {expected}")


def compare_poker_scope(ids: list[str], pooled: list[MatchRecord], lb: dict, options: dict) -> list[dict]:
    """A sensitivity check only. No replacement of any archived score."""
    common = [g for g in pooled if g.opening_idx < 6]
    ref = {k: r["pooled_elo"] for k, r in lb.items() if not r["is_anchor"]}
    fit = compute_elo_ratings(ids, common, n_bootstrap=0, **options)
    alt = {r.entrant_id: r.elo for r in fit if r.entrant_id in ref}

    def rank(scores, key):
        return 1 + sum(x > scores[key] for x in scores.values())

    ordered = sorted(ref, key=lambda sid: (-ref[sid], sid))
    rows = [
        {
            "submission_id": sid,
            "published_elo": ref[sid],
            "published_rank": rank(ref, sid),
            "six_pack_elo": alt[sid],
            "six_pack_rank": rank(alt, sid),
        }
        for sid in ordered
    ]
    changes = sum(r["published_rank"] != r["six_pack_rank"] for r in rows)
    print(f"Poker pooled Elo leader with all rows: {max(ref, key=ref.get)}. With packs 1–6: {max(alt, key=alt.get)}.")
    print(f"{changes} of {len(rows)} non-anchor ranks differ using competition ranks at published precision.")
    return rows


def verify_task(directory: Path, task: str, submissions: dict, lb: dict, native: dict) -> dict:
    spec = get_task(task)
    anchor, elo = spec.default_elo_anchor()
    options = {"anchor_id": anchor, "anchor_elo": elo}
    fps = {e.entrant_id: entrant_fingerprint(e) for e in spec.anchor_entrants()}
    for sid, row in submissions.items():
        if row["task"] != task:
            continue
        for seed in json.loads(row["seeds_json"]):
            eid = f"{sid}#s{seed['seed']}"
            fps[eid] = tournament_fingerprint(eid, seed)
    games = load_games(directory, task, fps)
    common = [g for g in games if g.opening_idx < 6]
    check_seed_summary(common, list(fps), lb, options)
    if task == "poker":
        check_poker(common, native)
    else:
        check_external_counts(task, native, len(common))

    # Mirror _compute_pooled_ratings_from_records. Keep first-seen parent order for seed resampling.
    # The seed-level checks above are complete, so reuse the in-memory records to bound memory.
    white_seeds, black_seeds, pooled, parents = [], [], [], {}
    for game in games:
        w, b = _parent_submission_id(game.white_id), _parent_submission_id(game.black_id)
        if w == b:
            continue
        white_seeds.append(game.white_id)
        black_seeds.append(game.black_id)
        game.white_id, game.black_id = sys.intern(w), sys.intern(b)
        parents[w] = parents[b] = None
        pooled.append(game)
    ids = list(parents)
    check(set(ids) == set(lb) and len(lb) == TASKS[task][0] + 2, f"Leaderboard roster mismatch for {task}")
    ratings = compute_elo_ratings(
        ids, pooled, n_bootstrap=100, seed=42, seed_clusters=(white_seeds, black_seeds), **options
    )
    for rating in ratings:
        sid = rating.entrant_id
        row = lb[sid]
        check(row["anchor_id"] == anchor and row["anchor_elo"] == elo, f"Anchor differs for {sid}")
        check(row["rules_version"] == "v3" and row["rating_version"] == "bt-v2", sid)
        check(row["score"] == row["pooled_elo"] == rating.elo, f"Pooled Elo mismatch for {sid}")
        for field in ("ci_low", "ci_high", "games", "wins", "draws", "losses", "win_rate"):
            actual = getattr(rating, field)
            check(actual == row[field], f"{sid} {field} differs, got {actual}, expected {row[field]}")
    print(
        f"{task} verified {len(games)} match identities, {len(lb)} pooled scores and intervals, "
        f"{len(lb) - 2} seed summaries ({len(common)} common matches).",
        flush=True,
    )
    report = {"matches": len(games), "common_matches": len(common), "pooled_rows": len(lb), "submissions": len(lb) - 2}
    if task == "poker":
        report["sensitivity"] = compare_poker_scope(ids, pooled, lb, options)
    return report


def check_snapshot(snapshot: dict, leaderboard: dict) -> list[dict]:
    """Compute the complete-setup overall averages shown by the website before filtering or grouping by model."""
    setups = defaultdict(dict)
    check({t["task"] for t in snapshot["tasks"]} == set(TASKS), "Unexpected website tasks")
    for game in snapshot["tasks"]:
        task = game["task"]
        board = leaderboard[task]
        check(set(board) == {r["submission_id"] for r in game["leaderboard"]}, f"Website roster mismatch for {task}")
        for row in game["leaderboard"]:
            sid = row["submission_id"]
            check(all(row[k] == v for k, v in board[sid].items()), f"Snapshot and table differ for {sid}")
            if not row["is_anchor"]:
                key = (row["model_spec"], row["reasoning_effort"], row["driver"])
                check(task not in setups[key], f"Ambiguous setup for {sid}")
                setups[key][task] = row["mean_elo"]
    overall = [
        {"model_spec": model, "reasoning_effort": effort, "driver": driver, "mean_elo": sum(values.values()) / 3}
        for (model, effort, driver), values in setups.items()
        if len(values) == 3
    ]
    print(f"Snapshot rows match. {len(overall)} of {len(setups)} setups cover all three games.")
    return sorted(overall, key=lambda r: -r["mean_elo"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local root of the pinned Hugging Face dataset")
    parser.add_argument(
        "--bundles", action="store_true", help="Also hash each published bundle and check its run receipt"
    )
    parser.add_argument(
        "--report", type=Path, help="Write results, overall averages and poker sensitivity to a new JSON file"
    )
    args = parser.parse_args()
    directory = args.directory
    verify_sources()
    for name, sha in {**SOURCES["tables_sha256"], **SOURCES["supplement_sha256"]}.items():
        check_file(directory / name, sha)
    submissions = check_submissions(directory, bundles=args.bundles)
    rows = pq.read_table(directory / "tables/leaderboard.parquet").to_pylist()
    leaderboard = defaultdict(dict)
    for row in rows:
        board = leaderboard[row["task"]]
        check(row["submission_id"] not in board, "Duplicate leaderboard ID")
        board[row["submission_id"]] = row
    check(set(leaderboard) == set(TASKS), "Unexpected tasks")
    native = read_json(directory / "native_ratings.json")
    snapshot = read_json(directory / "web/snapshot.json")
    overall = check_snapshot(snapshot, leaderboard)
    results = {t: verify_task(directory, t, submissions, leaderboard[t], native[t]) for t in TASKS}
    if args.report:
        report = {
            "revision": SOURCES["revision"],
            "bundles_checked": args.bundles,
            "tasks": results,
            "overall": overall,
        }
        with args.report.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
