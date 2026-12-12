"""Offline checks of the source reconstruction, verification boundaries and published rating logic."""

import hashlib
import json

import pytest

import verify_sources
from joseki.cli import build_parser
from joseki.core.task import MatchRecord
from verify_results import check_poker, check_snapshot, seed_hashes
from verify_sources import RUNS, SOURCES, check_file, reconstruct


def test_historical_index_covers_the_rated_roster():
    assert len(SOURCES["versions"]) == 11 and len(RUNS) == 243
    assert SOURCES["reference_sha256"] not in {v["sha256"] for v in SOURCES["versions"].values()}
    assert {receipt[1] for receipt in RUNS.values()} == set(SOURCES["versions"])


def test_historical_verifier_rejects_a_different_engine(monkeypatch):
    monkeypatch.setattr(verify_sources, "compute_joseki_code_sha256", lambda: "0" * 64)
    with pytest.raises(ValueError, match="benchmark-2026-12-12-gemma"):
        verify_sources.verify_sources()


def test_source_extraction_cannot_replace_existing_directory(tmp_path):
    sentinel = tmp_path / "keep"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError):
        reconstruct(next(iter(SOURCES["versions"])), tmp_path)
    assert sentinel.read_text() == "original"


def test_hash_change_is_rejected(tmp_path):
    p = tmp_path / "receipt"
    p.write_bytes(b"original")
    expected = hashlib.sha256(p.read_bytes()).hexdigest()
    check_file(p, expected)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_file(p, expected)


def test_seed_index_requires_all_three_seeds():
    values = [{"seed": seed, "sha256": "shared"} for seed in (201, 202, 203)]
    row = {"submission_id": "demo", "seeds_json": json.dumps(values)}
    assert len(seed_hashes(row)) == 3
    row["seeds_json"] = json.dumps(values[:2])
    with pytest.raises(ValueError, match="Unexpected seeds"):
        seed_hashes(row)


def test_website_average_uses_seed_means_and_only_complete_setups():
    tasks, tables = [], {}
    for i, task in enumerate(("chess", "go", "poker")):
        row = dict(
            submission_id=task,
            driver="pi",
            model_spec="x",
            reasoning_effort=None,
            is_anchor=False,
            mean_elo=400 + 100 * i,
            pooled_elo=999,
        )
        rows = [row]
        if i == 0:
            rows.append(dict(row, driver="other", submission_id="only-chess"))
        tasks.append({"task": task, "leaderboard": rows})
        tables[task] = {r["submission_id"]: dict(r) for r in rows}
    results = check_snapshot({"tasks": tasks}, tables)
    assert len(results) == 1 and results[0]["mean_elo"] == 500
    tables["go"]["go"]["mean_elo"] = 0
    with pytest.raises(ValueError, match="Snapshot and table differ"):
        check_snapshot({"tasks": tasks}, tables)


def test_poker_uses_both_seats_and_excludes_sibling_seed_opponents():
    def match(a, b, result):
        return MatchRecord("g", a, b, result, 1.0, "", "", "", 24, [], [], [], 0, 0)

    games = [
        match("a#s201", "b#s201", "+12.0 BB"),
        match("b#s201", "a#s201", "-12.0 BB"),
        match("a#s201", "a#s202", "+24.0 BB"),
    ]
    rows = [
        dict(id=key, pool_no_sibling_matches=2, pool_no_sibling_bb100=score, pool_no_sibling_ci95=0)
        for key, score in [("a", 50), ("b", -50)]
    ]
    check_poker(games, {"matches_used": 3, "leaderboard": rows})
    rows[0]["pool_no_sibling_matches"] = 3
    with pytest.raises(ValueError, match="Poker BB/100"):
        check_poker(games, {"matches_used": 3, "leaderboard": rows})


def test_documented_experiment_parses_without_starting_a_run():
    args = build_parser().parse_args(
        "--config joseki.local.json run chess --model local-fast --harness pi --device cpu --paranoid --run-id local-chess-01".split()
    )
    assert args.cmd == "run" and args.sandbox == "docker" and args.paranoid
