"""Bradley-Terry MLE Elo rating solver with bootstrap 95% confidence intervals."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .task import MatchRecord


@dataclass
class EloEntry:
    entrant_id: str
    elo: float
    ci_low: float
    ci_high: float
    games: int
    wins: int
    draws: int
    losses: int
    win_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


def _fit_bt(
    n: int,
    pairs_i: np.ndarray,
    pairs_j: np.ndarray,
    scores_i: np.ndarray,
    weights: np.ndarray | None = None,
    reg: float = 1e-3,
) -> np.ndarray:
    """Fit Bradley-Terry log-strengths with mild L2 regularization so undefeated/winless bots stay finite."""
    if len(pairs_i) == 0:
        return np.zeros(n, dtype=np.float64)

    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        diff = theta[pairs_i] - theta[pairs_j]
        # Stable log-sigmoid
        # loss = -s * log(sig(d)) - (1-s) * log(1 - sig(d)) = log(1 + exp(d)) - s * d
        loss_vec = np.logaddexp(0.0, diff) - scores_i * diff
        p = 1.0 / (1.0 + np.exp(-np.clip(diff, -30.0, 30.0)))
        err = p - scores_i
        if weights is not None:
            loss_vec = loss_vec * weights
            err = err * weights
        loss = float(np.sum(loss_vec) + 0.5 * reg * np.sum(theta * theta))
        grad = reg * theta
        np.add.at(grad, pairs_i, err)
        np.add.at(grad, pairs_j, -err)
        return loss, grad

    res = minimize(
        nll_and_grad,
        np.zeros(n, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
    )
    theta = res.x
    return theta - np.mean(theta)


def _fit_bt_bootstrap_samples(
    ids: list[str],
    games_list: list[MatchRecord],
    *,
    anchor_id: str | None = "anchor_random",
    anchor_elo: float = 400.0,
    n_bootstrap: int = 1000,
    seed: int = 42,
    seed_clusters: tuple[list[str], list[str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, int], dict[str, int]]:
    """Core Bradley-Terry MLE solver with paired-opening cluster bootstrap and game_id deduplication."""
    idx = {eid: i for i, eid in enumerate(ids)}
    n = len(ids)

    wins = {eid: 0 for eid in ids}
    draws = {eid: 0 for eid in ids}
    losses = {eid: 0 for eid in ids}

    pi: list[int] = []
    pj: list[int] = []
    si: list[float] = []
    cluster_keys: list[tuple[Any, ...]] = []
    kept_w_seeds: list[str] = []
    kept_b_seeds: list[str] = []
    raw_w_seeds, raw_b_seeds = seed_clusters if seed_clusters is not None else ([], [])
    has_clusters = (
        seed_clusters is not None
        and len(raw_w_seeds) == len(games_list)
        and len(raw_b_seeds) == len(games_list)
    )

    # Deduplicate copied/rebound identical game records so copied games never count twice as evidence.
    seen_game_keys: set[tuple[str, str, str]] = set()
    for gi, g in enumerate(games_list):
        if g.white_id not in idx or g.black_id not in idx:
            continue
        if g.game_id:
            gkey = (g.game_id, g.white_id, g.black_id)
            if gkey in seen_game_keys:
                continue
            seen_game_keys.add(gkey)
        pi.append(idx[g.white_id])
        pj.append(idx[g.black_id])
        si.append(g.score_white)
        a_id, b_id = (g.white_id, g.black_id) if g.white_id <= g.black_id else (g.black_id, g.white_id)
        op_key = g.opening_idx if g.opening_idx is not None else g.opening_name
        cluster_keys.append((a_id, b_id, op_key, g.repeat))
        if has_clusters:
            kept_w_seeds.append(raw_w_seeds[gi])
            kept_b_seeds.append(raw_b_seeds[gi])
        if g.score_white == 1.0:
            wins[g.white_id] += 1
            losses[g.black_id] += 1
        elif g.score_white == 0.0:
            losses[g.white_id] += 1
            wins[g.black_id] += 1
        else:
            draws[g.white_id] += 1
            draws[g.black_id] += 1

    pi_arr = np.asarray(pi, dtype=np.int64)
    pj_arr = np.asarray(pj, dtype=np.int64)
    si_arr = np.asarray(si, dtype=np.float64)

    scale = 400.0 / math.log(10.0)
    theta = _fit_bt(n, pi_arr, pj_arr, si_arr)

    def to_elo(th: np.ndarray) -> np.ndarray:
        elos = th * scale
        if anchor_id and anchor_id in idx:
            shift = anchor_elo - elos[idx[anchor_id]]
        else:
            shift = 1000.0 - float(np.mean(elos)) if n else 0.0
        return elos + shift

    base_elos = to_elo(theta)

    # Paired-opening cluster bootstrap (plus seed-cluster resampling for multi-seed pooled Elo).
    if len(pi_arr) >= 4 and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        samples = np.empty((n_bootstrap, n), dtype=np.float64)

        # Sort cluster and seed keys deterministically so bootstrap CIs are invariant to games.jsonl arrival order.
        uniq_clusters = sorted(set(cluster_keys), key=lambda ck: (ck[0], ck[1], str(ck[2]), ck[3]))
        c_to_idx = {ck: k for k, ck in enumerate(uniq_clusters)}
        game_cidx = np.asarray([c_to_idx[ck] for ck in cluster_keys], dtype=np.int64)
        num_clusters = len(uniq_clusters)

        if has_clusters:
            all_seed_ids = sorted(set([*kept_w_seeds, *kept_b_seeds]))
            seed_to_idx = {sid: k for k, sid in enumerate(all_seed_ids)}
            w_sidx = np.asarray([seed_to_idx[s] for s in kept_w_seeds], dtype=np.int64)
            b_sidx = np.asarray([seed_to_idx[s] for s in kept_b_seeds], dtype=np.int64)
            parent_seeds: dict[int, set[int]] = {}
            for p_idx, s_id in zip(pi, kept_w_seeds):
                parent_seeds.setdefault(p_idx, set()).add(seed_to_idx[s_id])
            for p_idx, s_id in zip(pj, kept_b_seeds):
                parent_seeds.setdefault(p_idx, set()).add(seed_to_idx[s_id])
            multi_seed_groups = [
                np.asarray(sorted(parent_seeds[p_idx]), dtype=np.int64)
                for p_idx in sorted(parent_seeds)
                if len(parent_seeds[p_idx]) >= 2
            ]
            num_seeds_total = len(all_seed_ids)

            for b in range(n_bootstrap):
                mult = np.ones(num_seeds_total, dtype=np.float64)
                for grp in multi_seed_groups:
                    mult[grp] = 0.0
                    drawn = rng.choice(grp, size=len(grp), replace=True)
                    np.add.at(mult, drawn, 1.0)
                drawn_c = rng.integers(0, num_clusters, size=num_clusters)
                c_counts = np.bincount(drawn_c, minlength=num_clusters).astype(np.float64)
                w = c_counts[game_cidx] * mult[w_sidx] * mult[b_sidx]
                mask = w > 0.0
                if int(np.sum(mask)) < 2:
                    th_b = theta
                else:
                    th_b = _fit_bt(n, pi_arr[mask], pj_arr[mask], si_arr[mask], weights=w[mask])
                samples[b] = to_elo(th_b)
        else:
            for b in range(n_bootstrap):
                drawn_c = rng.integers(0, num_clusters, size=num_clusters)
                c_counts = np.bincount(drawn_c, minlength=num_clusters).astype(np.float64)
                w = c_counts[game_cidx]
                mask = w > 0.0
                if int(np.sum(mask)) < 2:
                    th_b = theta
                else:
                    th_b = _fit_bt(n, pi_arr[mask], pj_arr[mask], si_arr[mask], weights=w[mask])
                samples[b] = to_elo(th_b)
    else:
        samples = np.repeat(base_elos[None, :], max(1, n_bootstrap), axis=0)

    return base_elos, samples, wins, draws, losses


def compute_elo_ratings(
    entrant_ids: list[str],
    games: Iterable[MatchRecord],
    *,
    anchor_id: str | None = "anchor_random",
    anchor_elo: float = 400.0,
    n_bootstrap: int = 1000,
    seed: int = 42,
    seed_clusters: tuple[list[str], list[str]] | None = None,
) -> list[EloEntry]:
    games_list = list(games)
    ids = list(dict.fromkeys(entrant_ids))
    base_elos, samples, wins, draws, losses = _fit_bt_bootstrap_samples(
        ids,
        games_list,
        anchor_id=anchor_id,
        anchor_elo=anchor_elo,
        n_bootstrap=n_bootstrap,
        seed=seed,
        seed_clusters=seed_clusters,
    )
    if len(games_list) >= 4 and n_bootstrap > 0:
        ci_low = np.percentile(samples, 2.5, axis=0)
        ci_high = np.percentile(samples, 97.5, axis=0)
    else:
        ci_low = base_elos.copy()
        ci_high = base_elos.copy()

    entries: list[EloEntry] = []
    for i, eid in enumerate(ids):
        tot = wins[eid] + draws[eid] + losses[eid]
        wr = ((wins[eid] + 0.5 * draws[eid]) / tot) if tot else 0.0
        entries.append(
            EloEntry(
                entrant_id=eid,
                elo=round(float(base_elos[i]), 1),
                ci_low=round(float(ci_low[i]), 1),
                ci_high=round(float(ci_high[i]), 1),
                games=tot,
                wins=wins[eid],
                draws=draws[eid],
                losses=losses[eid],
                win_rate=round(wr, 4),
            )
        )

    entries.sort(key=lambda e: e.elo, reverse=True)
    return entries


def paired_bootstrap_elo_diff(
    baseline_id: str,
    candidate_id: str,
    entrant_ids: list[str],
    games: Iterable[MatchRecord],
    *,
    anchor_id: str | None = "anchor_random",
    anchor_elo: float = 400.0,
    n_bootstrap: int = 1000,
    seed: int = 42,
    seed_clusters: tuple[list[str], list[str]] | None = None,
) -> dict[str, float]:
    """Compare two entrants rated against the same pool on identical paired bootstrap replicates."""
    ids = list(dict.fromkeys(entrant_ids))
    idx = {eid: i for i, eid in enumerate(ids)}
    if baseline_id not in idx or candidate_id not in idx:
        raise ValueError("Both baseline_id and candidate_id must be present in entrant_ids")
    base_elos, samples, _, _, _ = _fit_bt_bootstrap_samples(
        ids,
        list(games),
        anchor_id=anchor_id,
        anchor_elo=anchor_elo,
        n_bootstrap=n_bootstrap,
        seed=seed,
        seed_clusters=seed_clusters,
    )
    bi, ci = idx[baseline_id], idx[candidate_id]
    delta = float(base_elos[ci] - base_elos[bi])
    diffs = samples[:, ci] - samples[:, bi]
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    se = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    # Two-sided paired bootstrap p-value against H0: delta == 0
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "delta_elo": round(delta, 1),
        "ci_low": round(float(ci_low), 1),
        "ci_high": round(float(ci_high), 1),
        "delta_se": round(se, 1),
        "p_value": round(p_val, 4),
    }
