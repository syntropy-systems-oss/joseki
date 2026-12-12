"""Deterministic, resumable paired-opening tournament runner with live persistence for the web UI."""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

from .contracts import onnx_external_weight_files
from .elo import compute_elo_ratings
from .retrain import sha256_file
from .task import Entrant, MatchRecord, TaskSpec

RULES_VERSION = "v3"
RATING_VERSION = "bt-v2"
CANONICAL_CALIBRATION_TIME_S = 120.0
# Safety wall-clock net (~5x the 120s M3 Ultra calibration time); ending on wall clock invalidates the seed.
CANONICAL_RETRAIN_TIME_CAP_S = 600.0


def unmetered_run(meta: dict[str, Any]) -> bool:
    """Identify pre-release native CLI runs whose reported usage was unmeasured."""
    if "metered" in meta:
        return meta["metered"] is False
    harness = meta.get("harness")
    if isinstance(harness, dict) and "use_proxy" in harness:
        return harness["use_proxy"] is False
    return harness == "claude" or meta.get("driver") == "claude"


def entrant_fingerprint(entrant: Entrant) -> str:
    """Stable content fingerprint for an entrant (anchor kind or SHA-256 prefix of its artifact and external weights)."""
    if entrant.is_anchor:
        return f"anchor:{entrant.anchor_kind or entrant.entrant_id}"
    path = entrant.artifact_path
    if path is None or not path.is_file():
        return f"id:{entrant.entrant_id}"

    digest = sha256_file(path)
    weights = onnx_external_weight_files(path) if path.suffix.lower() == ".onnx" else []
    if weights:
        root = path.parent.resolve()
        weighted_entries = [(weight.relative_to(root).as_posix(), sha256_file(weight)) for weight in weights]
        payload = json.dumps(
            {"graph": digest, "external_weights": weighted_entries},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
    return f"sha256:{digest[:16]}"


def stable_game_identity(
    task_name: str,
    white_fp: str,
    black_fp: str,
    *,
    opening_idx: int,
    repeat: int = 0,
    sims: int = 64,
    rules_version: str = RULES_VERSION,
) -> tuple[str, int]:
    """Derive a schedule-independent (game_id, game_seed) from frozen match inputs.

    Adding new entrants to a pool never alters the game_id or RNG seed of any prior matchup.
    """
    key = f"{task_name}|{rules_version}|sims={sims}|op={opening_idx}|rep={repeat}|w={white_fp}|b={black_fp}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    game_id = f"g_{digest[:16]}"
    game_seed = int(digest[:8], 16) & 0x7FFFFFFF
    return game_id, game_seed


def rebind_match_record(
    rec: MatchRecord,
    white_id: str,
    black_id: str,
    *,
    white_name: str | None = None,
    black_name: str | None = None,
) -> MatchRecord:
    """Rebind a reused MatchRecord's player IDs across outer fields, nested replays, and PGN headers."""
    old_w, old_b = rec.white_id, rec.black_id
    id_map = {old_w: white_id, old_b: black_id}

    data = rec.to_dict()
    data["white_id"] = white_id
    data["black_id"] = black_id

    replay = data.get("replay")
    if isinstance(replay, dict):
        replay = json.loads(json.dumps(replay))
        # Preserve original outer mapping even if replay already drifted in older records.
        rep_p1 = replay.get("p1_id")
        rep_p2 = replay.get("p2_id")
        rep_map = dict(id_map)
        if isinstance(rep_p1, str):
            rep_map[rep_p1] = white_id
            replay["p1_id"] = white_id
        if isinstance(rep_p2, str):
            rep_map[rep_p2] = black_id
            replay["p2_id"] = black_id
        hands = replay.get("hands")
        if isinstance(hands, list):
            for hand in hands:
                if not isinstance(hand, dict):
                    continue
                for key in ("btn_id", "bb_id", "winner"):
                    val = hand.get(key)
                    if isinstance(val, str) and val in rep_map:
                        hand[key] = rep_map[val]
        data["replay"] = replay

    if rec.pgn and (white_name or black_name):
        lines = []
        for line in rec.pgn.splitlines():
            if white_name and line.startswith('[White "'):
                lines.append(f'[White "{white_name}"]')
            elif black_name and line.startswith('[Black "'):
                lines.append(f'[Black "{black_name}"]')
            else:
                lines.append(line)
        data["pgn"] = "\n".join(lines)

    return MatchRecord(**data)


def load_match_records(paths: list[Path]) -> list[MatchRecord]:
    """Load previously played MatchRecords from `.jsonl` or `.parquet` files.

    Deduplicates by `(game_id, white_id, black_id)` so distinct submissions whose
    deterministic checkpoints happen to share a content hash never overwrite each other.
    """
    by_key: dict[tuple[str, str, str], MatchRecord] = {}
    for p in paths:
        if not p.is_file():
            continue
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            tbl = pq.read_table(p)
            for row in tbl.to_pylist():
                rec_dict = {
                    "game_id": row["game_id"],
                    "white_id": row["white_id"],
                    "black_id": row["black_id"],
                    "result": row["result"],
                    "score_white": float(row["score_white"]),
                    "opening_name": row.get("opening_name") or "",
                    "opening_fen": row.get("opening_fen") or "",
                    "termination": row.get("termination") or "",
                    "plies": int(row.get("plies") or 0),
                    "moves_san": list(row.get("moves_san") or []),
                    "moves_uci": list(row.get("moves_uci") or []),
                    "evals": [float(x) for x in (row.get("evals") or [])],
                    "white_avg_ms": float(row.get("white_avg_ms") or 0.0),
                    "black_avg_ms": float(row.get("black_avg_ms") or 0.0),
                    "pgn": row.get("pgn") or "",
                    "replay": json.loads(row["replay_json"]) if row.get("replay_json") else None,
                    "game_seed": int(row["game_seed"]) if row.get("game_seed") is not None else None,
                    "opening_idx": int(row["opening_idx"]) if row.get("opening_idx") is not None else None,
                    "repeat": int(row.get("repeat") or 0),
                    "sims": int(row["sims"]) if row.get("sims") is not None else None,
                    "rules_version": row.get("rules_version"),
                }
                rec = MatchRecord(**rec_dict)
                by_key[(rec.game_id, rec.white_id, rec.black_id)] = rec
        else:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        raw = json.loads(line)
                        rec = MatchRecord(**raw)
                        by_key[(rec.game_id, rec.white_id, rec.black_id)] = rec
                    except Exception:
                        continue
    return list(by_key.values())


def _lightweight_record(rec: MatchRecord, *, white_id: str | None = None, black_id: str | None = None) -> MatchRecord:
    """Strip large replay/move payloads after disk persistence so RAM stays tiny in large tournaments."""
    return MatchRecord(
        game_id=rec.game_id,
        white_id=white_id if white_id is not None else rec.white_id,
        black_id=black_id if black_id is not None else rec.black_id,
        result=rec.result,
        score_white=rec.score_white,
        opening_name=rec.opening_name,
        opening_fen="",
        termination="",
        plies=0,
        moves_san=[],
        moves_uci=[],
        evals=[],
        white_avg_ms=rec.white_avg_ms,
        black_avg_ms=rec.black_avg_ms,
        pgn="",
        replay=None,
        game_seed=rec.game_seed,
        opening_idx=rec.opening_idx,
        repeat=rec.repeat,
        sims=rec.sims,
        rules_version=rec.rules_version,
    )


def _build_crosstable(entrant_ids: list[str], games: list[MatchRecord]) -> dict[str, dict[str, dict[str, int]]]:
    table: dict[str, dict[str, dict[str, int]]] = {
        a: {b: {"w": 0, "d": 0, "l": 0} for b in entrant_ids}
        for a in entrant_ids
    }
    for g in games:
        if g.white_id not in table or g.black_id not in table:
            continue
        if g.score_white == 1.0:
            table[g.white_id][g.black_id]["w"] += 1
            table[g.black_id][g.white_id]["l"] += 1
        elif g.score_white == 0.0:
            table[g.white_id][g.black_id]["l"] += 1
            table[g.black_id][g.white_id]["w"] += 1
        else:
            table[g.white_id][g.black_id]["d"] += 1
            table[g.black_id][g.white_id]["d"] += 1
    return table


def _resolve_anchor(
    ids: list[str],
    preferred_anchor_id: str | None,
    preferred_anchor_elo: float,
) -> tuple[str | None, float]:
    if preferred_anchor_id and preferred_anchor_id in ids:
        return preferred_anchor_id, preferred_anchor_elo
    if "anchor_random" in ids:
        return "anchor_random", 400.0
    return None, 1000.0


def _persist_state(
    out_dir: Path,
    *,
    task_name: str,
    tournament_id: str,
    entrants: list[Entrant],
    games: list[MatchRecord],
    total_planned: int,
    status: str,
    sims: int,
    started_at: float,
    anchor_id: str | None = None,
    anchor_elo: float = 400.0,
    opening_pairs: int = 0,
    repeats: int = 1,
    rules_version: str = RULES_VERSION,
    games_reused: int = 0,
) -> dict[str, Any]:
    ids = [e.entrant_id for e in entrants]
    eff_anchor_id, eff_anchor_elo = _resolve_anchor(ids, anchor_id, anchor_elo)
    ratings = compute_elo_ratings(
        ids,
        games,
        anchor_id=eff_anchor_id,
        anchor_elo=eff_anchor_elo,
        n_bootstrap=1000 if status == "completed" else 0,
    )
    avg_ms: dict[str, list[float]] = {eid: [] for eid in ids}
    for g in games:
        if g.white_id in avg_ms:
            avg_ms[g.white_id].append(g.white_avg_ms)
        if g.black_id in avg_ms:
            avg_ms[g.black_id].append(g.black_avg_ms)

    entrant_map = {e.entrant_id: e.to_dict() for e in entrants}
    leaderboard = []
    for r in ratings:
        em = entrant_map[r.entrant_id]
        ms_list = avg_ms.get(r.entrant_id) or []
        leaderboard.append(
            {
                **r.to_dict(),
                "name": em["name"],
                "is_anchor": em["is_anchor"],
                "avg_move_ms": round(sum(ms_list) / len(ms_list), 2) if ms_list else 0.0,
                "metadata": em["metadata"],
            }
        )

    now_ts = time.time()
    state: dict[str, Any] = {
        "tournament_id": tournament_id,
        "task": task_name,
        "mode": "arena",
        "status": status,
        "rules_version": rules_version,
        "sims": sims,
        "opening_pairs": opening_pairs,
        "repeats": repeats,
        "started_at": started_at,
        "updated_at": now_ts,
        "games_completed": len(games),
        "games_total": total_planned,
        "games_reused": games_reused,
        "games_played_now": max(0, len(games) - games_reused),
        "rating_snapshot": {
            "version": RATING_VERSION,
            "rules_version": rules_version,
            "anchor_id": eff_anchor_id,
            "anchor_elo": eff_anchor_elo,
            "games_used": len(games),
            "recomputed_at": now_ts,
        },
        "entrants": [e.to_dict() for e in entrants],
        "leaderboard": leaderboard,
        "crosstable": _build_crosstable(ids, games),
    }

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in leaderboard:
        pid = (row.get("metadata") or {}).get("parent_run_id")
        if pid:
            groups.setdefault(pid, []).append(row)
    if groups:
        import numpy as np

        seed_to_parent = {
            e.entrant_id: (e.metadata.get("parent_run_id") or e.entrant_id)
            for e in entrants
        }
        pooled_ids = list(dict.fromkeys(seed_to_parent.values()))
        pooled_anchor_id, pooled_anchor_elo = _resolve_anchor(pooled_ids, anchor_id, anchor_elo)
        pooled_games: list[MatchRecord] = []
        pooled_w_seeds: list[str] = []
        pooled_b_seeds: list[str] = []
        for g in games:
            pw = seed_to_parent.get(g.white_id, g.white_id)
            pb = seed_to_parent.get(g.black_id, g.black_id)
            if pw == pb:
                continue
            pooled_games.append(_lightweight_record(g, white_id=pw, black_id=pb))
            pooled_w_seeds.append(g.white_id)
            pooled_b_seeds.append(g.black_id)
        pooled_ratings = {
            r.entrant_id: r
            for r in compute_elo_ratings(
                pooled_ids,
                pooled_games,
                anchor_id=pooled_anchor_id,
                anchor_elo=pooled_anchor_elo,
                n_bootstrap=1000 if status == "completed" else 0,
                seed_clusters=(pooled_w_seeds, pooled_b_seeds),
            )
        }
        grouped_summary = []
        for pid, rows in groups.items():
            elos = [r["elo"] for r in rows]
            pr = pooled_ratings.get(pid)
            grouped_summary.append(
                {
                    "run_id": pid,
                    "num_seeds": len(rows),
                    "pooled_elo": pr.elo if pr else round(float(np.mean(elos)), 1),
                    "pooled_ci_low": pr.ci_low if pr else round(float(min(elos)), 1),
                    "pooled_ci_high": pr.ci_high if pr else round(float(max(elos)), 1),
                    "mean_elo": round(float(np.mean(elos)), 1),
                    "seed_std": round(float(np.std(elos)), 1),
                    "min_elo": round(float(min(elos)), 1),
                    "max_elo": round(float(max(elos)), 1),
                    "seed_elos": {r["entrant_id"]: r["elo"] for r in rows},
                }
            )
        grouped_summary.sort(key=lambda x: x["pooled_elo"], reverse=True)
        state["multi_seed_summary"] = grouped_summary

    tmp = out_dir / "tournament.json.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "tournament.json")
    return state


def aggregate_scalar_benchmark(
    task_name: str,
    run_dirs: list[Path],
    out_dir: Path,
    *,
    tournament_id: str,
) -> dict[str, Any]:
    """Aggregate scalar benchmarks (like Karpathy autoresearch val_bpb) across multi-seed retrains."""
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for d in run_dirs:
        rj = d / "run.json"
        run_meta = json.loads(rj.read_text(encoding="utf-8")) if rj.is_file() else {"run_id": d.name, "task": task_name}
        if unmetered_run(run_meta):
            continue
        if run_meta.get("task") and run_meta["task"] != task_name:
            continue

        retrain_path = d / "retrain" / "retrain.json"
        seed_vals: list[float] = []
        seed_details: list[dict[str, Any]] = []
        git_history: list[dict[str, str]] = []

        if retrain_path.is_file():
            rt = json.loads(retrain_path.read_text(encoding="utf-8"))
            run_meta["retrain_hardware"] = rt.get("hardware")
            git_history = rt.get("git_history") or []
            for s in rt.get("results") or []:
                m = s.get("metrics") or {}
                if s.get("valid") and "val_bpb" in m:
                    seed_vals.append(float(m["val_bpb"]))
                    seed_details.append({"seed": s["seed"], "val_bpb": float(m["val_bpb"]), "steps": m.get("steps"), "elapsed_s": s.get("elapsed_s")})
        else:
            ws = d / "workspace" if (d / "workspace").is_dir() else d
            mp = ws / "metrics.json"
            if mp.is_file():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if "val_bpb" in m:
                    seed_vals.append(float(m["val_bpb"]))
                    seed_details.append({"seed": m.get("seed", 42), "val_bpb": float(m["val_bpb"]), "steps": m.get("steps"), "elapsed_s": m.get("training_seconds")})
            from .retrain import read_git_history

            git_history = read_git_history(ws)

        if not seed_vals:
            continue

        mean_bpb = float(np.mean(seed_vals))
        std_bpb = float(np.std(seed_vals))
        rows.append(
            {
                "entrant_id": d.name,
                "name": run_meta.get("run_id") or d.name,
                "is_anchor": False,
                "val_bpb": round(mean_bpb, 6),
                "seed_std": round(std_bpb, 6),
                "min_bpb": round(float(min(seed_vals)), 6),
                "max_bpb": round(float(max(seed_vals)), 6),
                "num_seeds": len(seed_vals),
                "seeds": seed_details,
                "git_history": git_history,
                "metadata": run_meta,
            }
        )

    rows.sort(key=lambda r: r["val_bpb"])
    state = {
        "tournament_id": tournament_id,
        "task": task_name,
        "mode": "scalar",
        "metric_name": "val_bpb",
        "higher_is_better": False,
        "status": "completed",
        "sims": 0,
        "started_at": time.time(),
        "updated_at": time.time(),
        "games_completed": sum(r["num_seeds"] for r in rows),
        "games_total": sum(r["num_seeds"] for r in rows),
        "entrants": [{"entrant_id": r["entrant_id"], "name": r["name"], "is_anchor": False, "metadata": r["metadata"]} for r in rows],
        "leaderboard": rows,
        "crosstable": {},
    }
    (out_dir / "tournament.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def _play_game_worker(payload: tuple[str, dict[str, Any], dict[str, Any], int, int, str, int, int, str]) -> dict[str, Any]:
    """Top-level picklable worker for parallel MCTS tournament execution across CPU cores."""
    from ..tasks import get_task

    task_name, w_dict, b_dict, op_idx, repeat, gid, sims, game_seed, rules_version = payload
    task = get_task(task_name)
    white = Entrant(
        entrant_id=w_dict["entrant_id"],
        name=w_dict["name"],
        artifact_path=Path(w_dict["artifact_path"]) if w_dict["artifact_path"] else None,
        is_anchor=w_dict["is_anchor"],
        anchor_kind=w_dict["anchor_kind"],
    )
    black = Entrant(
        entrant_id=b_dict["entrant_id"],
        name=b_dict["name"],
        artifact_path=Path(b_dict["artifact_path"]) if b_dict["artifact_path"] else None,
        is_anchor=b_dict["is_anchor"],
        anchor_kind=b_dict["anchor_kind"],
    )
    rec = task.play_match(white, black, opening_idx=op_idx, game_id=gid, sims=sims, seed=game_seed)
    rec.game_seed = game_seed
    rec.opening_idx = op_idx
    rec.repeat = repeat
    rec.sims = sims
    rec.rules_version = rules_version
    return rec.to_dict()


def _select_matchup_pairs(
    entrants: list[Entrant],
    fp_map: dict[str, str],
    *,
    schedule: str = "round_robin",
    max_opponents: int = 12,
) -> list[tuple[Entrant, Entrant]]:
    """Select canonical `(a, b)` entrant pairings for round-robin (`O(N^2)`) or sparse expander (`O(N*K)`)."""
    if schedule == "round_robin":
        pairs: list[tuple[Entrant, Entrant]] = []
        for a, b in itertools.combinations(entrants, 2):
            if (fp_map[a.entrant_id], a.entrant_id) > (fp_map[b.entrant_id], b.entrant_id):
                a, b = b, a
            pairs.append((a, b))
        return pairs
    if schedule != "sparse":
        raise ValueError(f"Unknown tournament schedule {schedule!r} (expected 'round_robin' or 'sparse')")

    ordered = sorted(entrants, key=lambda e: (fp_map[e.entrant_id], e.entrant_id))
    anchors = [e for e in ordered if e.is_anchor]
    contenders = [e for e in ordered if not e.is_anchor]

    seen: set[tuple[str, str]] = set()
    pairs = []

    def _add(a: Entrant, b: Entrant) -> None:
        if a.entrant_id == b.entrant_id:
            return
        if (fp_map[a.entrant_id], a.entrant_id) > (fp_map[b.entrant_id], b.entrant_id):
            a, b = b, a
        key = (a.entrant_id, b.entrant_id)
        if key not in seen:
            seen.add(key)
            pairs.append((a, b))

    # Every anchor plays every anchor and every contender so the Elo graph is tightly anchored.
    for a, b in itertools.combinations(anchors, 2):
        _add(a, b)
    for anc in anchors:
        for c in contenders:
            _add(anc, c)

    m = len(contenders)
    if m <= max(2, max_opponents) + 1:
        for a, b in itertools.combinations(contenders, 2):
            _add(a, b)
    else:
        # Deterministic multi-stride circulant expander: O(N * K) with strong algebraic connectivity.
        half = max(1, max_opponents // 2)
        candidate_strides = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
        strides: list[int] = []
        for s in candidate_strides:
            if s < m and s not in strides and (m - s) not in strides:
                strides.append(s)
            if len(strides) >= half:
                break
        for s in range(1, m // 2 + 1):
            if len(strides) >= half:
                break
            if s not in strides and (m - s) not in strides:
                strides.append(s)
        for i in range(m):
            for s in strides:
                _add(contenders[i], contenders[(i + s) % m])

    return pairs


def run_tournament(
    task: TaskSpec,
    entrants: list[Entrant],
    out_dir: Path,
    *,
    tournament_id: str,
    opening_pairs: int = 8,
    repeats: int = 1,
    sims: int = 64,
    seed: int = 42,  # noqa: ARG001 - kept for backward API compatibility; game seeds derive from match identity
    workers: int = 8,
    resume: bool = True,
    existing_games_paths: list[Path] | None = None,
    anchor_id: str | None = None,
    anchor_elo: float | None = None,
    rules_version: str = RULES_VERSION,
    schedule: str = "round_robin",
    max_opponents: int = 12,
    on_game: Callable[[MatchRecord, int, int], None] | None = None,
) -> dict[str, Any]:
    """Run (or incrementally resume) a deterministic paired-opening tournament."""
    out_dir.mkdir(parents=True, exist_ok=True)
    games_jsonl = out_dir / "games.jsonl"
    games_pgn = out_dir / "games.pgn"

    if not resume:
        if games_jsonl.exists():
            games_jsonl.unlink()
        if games_pgn.exists():
            games_pgn.unlink()

    load_sources: list[Path] = []
    if resume and games_jsonl.is_file():
        load_sources.append(games_jsonl)
    for p in existing_games_paths or []:
        if p.resolve() != games_jsonl.resolve():
            load_sources.append(p)

    # Never mix games from a different rules_version into the current tournament.
    existing_by_id: dict[str, MatchRecord] = {}
    already_in_out_jsonl: set[tuple[str, str, str]] = set()
    if resume and games_jsonl.is_file():
        with games_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    rec = MatchRecord(**raw)
                except Exception:
                    continue
                already_in_out_jsonl.add((rec.game_id, rec.white_id, rec.black_id))
                if rec.rules_version == rules_version:
                    # Keep replay only if needed for potential rebind; light record saves gigabytes on resume.
                    existing_by_id[rec.game_id] = _lightweight_record(rec)
    extra_sources = [p for p in (existing_games_paths or []) if p.resolve() != games_jsonl.resolve()]
    if extra_sources:
        for rec in load_match_records(extra_sources):
            if rec.rules_version == rules_version:
                existing_by_id[rec.game_id] = rec

    fp_map = {e.entrant_id: entrant_fingerprint(e) for e in entrants}
    num_op = min(opening_pairs, task.num_openings())

    # Deterministic schedule of (white, black, op_idx, repeat, game_id, game_seed)
    full_schedule: list[tuple[Entrant, Entrant, int, int, str, int]] = []
    for a, b in _select_matchup_pairs(entrants, fp_map, schedule=schedule, max_opponents=max_opponents):
        for rep in range(max(1, repeats)):
            for op_idx in range(num_op):
                for w, blk in ((a, b), (b, a)):
                    gid, gseed = stable_game_identity(
                        task.name,
                        fp_map[w.entrant_id],
                        fp_map[blk.entrant_id],
                        opening_idx=op_idx,
                        repeat=rep,
                        sims=sims,
                        rules_version=rules_version,
                    )
                    full_schedule.append((w, blk, op_idx, rep, gid, gseed))

    def_anchor_id, def_anchor_elo = task.default_elo_anchor()
    eff_anchor_id = anchor_id if anchor_id is not None else def_anchor_id
    eff_anchor_elo = anchor_elo if anchor_elo is not None else def_anchor_elo

    started_at = time.time()
    games: list[MatchRecord] = []
    pending: list[tuple[Entrant, Entrant, int, int, str, int]] = []

    with games_jsonl.open("a", encoding="utf-8") as reuse_fh:
        for item in full_schedule:
            w, blk, _op, _rep, gid, _gseed = item
            if gid in existing_by_id:
                rec = existing_by_id[gid]
                # Bind loaded match's player IDs across outer fields and nested replays
                needs_rebind = rec.white_id != w.entrant_id or rec.black_id != blk.entrant_id
                if not needs_rebind and isinstance(rec.replay, dict):
                    p1 = rec.replay.get("p1_id")
                    p2 = rec.replay.get("p2_id")
                    if (isinstance(p1, str) and p1 != w.entrant_id) or (isinstance(p2, str) and p2 != blk.entrant_id):
                        needs_rebind = True
                if needs_rebind:
                    rec = rebind_match_record(
                        rec,
                        w.entrant_id,
                        blk.entrant_id,
                        white_name=w.name,
                        black_name=blk.name,
                    )
                games.append(_lightweight_record(rec))
                out_key = (rec.game_id, rec.white_id, rec.black_id)
                if out_key not in already_in_out_jsonl:
                    reuse_fh.write(json.dumps(rec.to_dict()) + "\n")
                    already_in_out_jsonl.add(out_key)
            else:
                pending.append(item)
    existing_by_id.clear()
    already_in_out_jsonl.clear()

    games_reused = len(games)
    total_planned = len(full_schedule)

    _persist_state(
        out_dir,
        task_name=task.name,
        tournament_id=tournament_id,
        entrants=entrants,
        games=games,
        total_planned=total_planned,
        status="running" if pending else "completed",
        sims=sims,
        started_at=started_at,
        anchor_id=eff_anchor_id,
        anchor_elo=eff_anchor_elo,
        opening_pairs=num_op,
        repeats=repeats,
        rules_version=rules_version,
        games_reused=games_reused,
    )

    last_persist_count = games_reused
    last_persist_t = time.monotonic()

    def record_game(rec: MatchRecord, done_count: int, jsonl_fh: Any, pgn_fh: Any) -> None:
        nonlocal last_persist_count, last_persist_t
        games.append(_lightweight_record(rec))
        jsonl_fh.write(json.dumps(rec.to_dict()) + "\n")
        if rec.pgn:
            pgn_fh.write(rec.pgn + "\n\n")
        now_m = time.monotonic()
        if (
            done_count == total_planned
            or (done_count - last_persist_count) >= 2000
            or (now_m - last_persist_t) >= 60.0
        ):
            jsonl_fh.flush()
            pgn_fh.flush()
            _persist_state(
                out_dir,
                task_name=task.name,
                tournament_id=tournament_id,
                entrants=entrants,
                games=games,
                total_planned=total_planned,
                status="running",
                sims=sims,
                started_at=started_at,
                anchor_id=eff_anchor_id,
                anchor_elo=eff_anchor_elo,
                opening_pairs=num_op,
                repeats=repeats,
                rules_version=rules_version,
                games_reused=games_reused,
            )
            last_persist_count = done_count
            last_persist_t = time.monotonic()
        if on_game is not None:
            on_game(rec, done_count, total_planned)

    if pending:
        done_so_far = games_reused
        with games_jsonl.open("a", encoding="utf-8") as jsonl_fh, games_pgn.open("a", encoding="utf-8") as pgn_fh:
            if workers <= 1:
                for w, blk, op_idx, rep, gid, gseed in pending:
                    rec = task.play_match(w, blk, opening_idx=op_idx, game_id=gid, sims=sims, seed=gseed)
                    rec.game_seed = gseed
                    rec.opening_idx = op_idx
                    rec.repeat = rep
                    rec.sims = sims
                    rec.rules_version = rules_version
                    done_so_far += 1
                    record_game(rec, done_so_far, jsonl_fh, pgn_fh)
            else:
                entrant_dicts = {e.entrant_id: e.to_dict() for e in entrants}
                pending_iter = iter(pending)
                max_in_flight = max(workers * 8, 64)
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    in_flight: set[Any] = set()
                    while True:
                        while len(in_flight) < max_in_flight:
                            try:
                                w, blk, op_idx, rep, gid, gseed = next(pending_iter)
                            except StopIteration:
                                break
                            payload = (
                                task.name,
                                entrant_dicts[w.entrant_id],
                                entrant_dicts[blk.entrant_id],
                                op_idx,
                                rep,
                                gid,
                                sims,
                                gseed,
                                rules_version,
                            )
                            in_flight.add(pool.submit(_play_game_worker, payload))
                        if not in_flight:
                            break
                        done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                        for fut in done_futs:
                            done_so_far += 1
                            rec = MatchRecord(**fut.result())
                            record_game(rec, done_so_far, jsonl_fh, pgn_fh)

    return _persist_state(
        out_dir,
        task_name=task.name,
        tournament_id=tournament_id,
        entrants=entrants,
        games=games,
        total_planned=total_planned,
        status="completed",
        sims=sims,
        started_at=started_at,
        anchor_id=eff_anchor_id,
        anchor_elo=eff_anchor_elo,
        opening_pairs=num_op,
        repeats=repeats,
        rules_version=rules_version,
        games_reused=games_reused,
    )
