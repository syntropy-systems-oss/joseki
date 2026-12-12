"""Minimal CLI for Joseki v0.3.0: list, run, tournament, pack, export-hf."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .config import load_config
from .core.arena import run_tournament
from .core.pool import export_hf_dataset, pack_submission, publish_hf_dataset
from .core.task import Entrant
from .harnesses import list_harnesses
from .runner import run_experiment
from .tasks import get_task, list_tasks

console = Console()


def cmd_list(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    t = Table(title=f"Joseki v{cfg.version} (max_no_edit_turns={cfg.max_no_edit_turns})")
    t.add_column("Axis", style="bold cyan")
    t.add_column("Entries")
    t.add_row("Games", ", ".join(sorted(cfg.games)) + f"  (registered: {', '.join(list_tasks())})")
    t.add_row("Models", ", ".join(sorted(cfg.models)))
    t.add_row("Harnesses", ", ".join(list_harnesses()))
    console.print(t)


def cmd_run(args: argparse.Namespace) -> None:
    if args.resume and not args.run_id:
        raise SystemExit("ERROR: --resume requires --run-id pointing to the existing run directory.")
    cfg = load_config(args.config)
    rec = run_experiment(
        args.game,
        args.model,
        args.harness,
        config=cfg,
        run_id=args.run_id,
        out_root=Path(args.out_dir) if args.out_dir else None,
        sandbox=args.sandbox,
        image=args.image,
        device=args.device,
        paranoid=True if args.paranoid else None,
        resume=bool(args.resume),
    )
    if not rec["submitted"]:
        raise SystemExit(1)


def cmd_approve(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    pending = run_dir / "pending_review.json"
    if not pending.is_file():
        raise SystemExit(f"No pending paranoid review found in {run_dir}")
    info = json.loads(pending.read_text(encoding="utf-8"))
    sha = str(info["train_py_sha256"])
    approved = not bool(args.reject)
    decision = {"sha256": sha, "approved": approved, "reason": args.reason or ""}
    (run_dir / "review_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    verb = "APPROVED" if approved else "REJECTED"
    console.print(f"[bold]{verb}[/bold] {info.get('action')} for {run_dir.name} (sha={sha[:12]})")


def _entrants_from_run_dir(task, run_dir: Path) -> list[Entrant]:
    run_dir = run_dir.resolve()
    run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8")) if (run_dir / "run.json").is_file() else {}
    run_id = str(run_meta.get("run_id") or run_dir.name)
    out: list[Entrant] = []

    manifest_json = run_dir / "manifest.json"
    retrain_json = run_dir / "retrain" / "retrain.json"
    if manifest_json.is_file():
        mf = json.loads(manifest_json.read_text(encoding="utf-8"))
        sub_id = str(mf.get("submission_id") or run_id)
        for row in mf.get("seeds") or []:
            art = run_dir / str(row.get("artifact", ""))
            if art.is_file():
                seed = row.get("seed")
                out.append(
                    Entrant(
                        entrant_id=f"{sub_id}#s{seed}",
                        name=f"{sub_id} (seed {seed})",
                        artifact_path=art,
                        metadata={
                            "run_id": sub_id,
                            "parent_run_id": sub_id,
                            "seed": seed,
                            "model": mf.get("model_spec"),
                            "driver": mf.get("driver"),
                        },
                    )
                )
        if not out and isinstance(mf.get("single_artifact"), dict):
            art = run_dir / str(mf["single_artifact"].get("artifact", ""))
            if art.is_file():
                out.append(Entrant(entrant_id=sub_id, name=sub_id, artifact_path=art, metadata={"run_id": sub_id, "parent_run_id": sub_id}))
    elif retrain_json.is_file():
        data = json.loads(retrain_json.read_text(encoding="utf-8"))
        for row in data.get("results") or []:
            if not row.get("valid"):
                continue
            seed = row.get("seed")
            local_art = run_dir / "retrain" / f"seed_{seed}" / task.artifact_filename
            art = local_art if local_art.is_file() else Path(row.get("artifact_path", ""))
            if not art.is_file():
                continue
            expected_sha = row.get("artifact_sha256")
            if expected_sha:
                from .core.retrain import sha256_file

                actual_sha = sha256_file(art)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Artifact SHA-256 mismatch for {run_id}#s{seed} ({art}): "
                        f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                    )
            out.append(
                Entrant(
                    entrant_id=f"{run_id}#s{seed}",
                    name=f"{run_id} (seed {seed})",
                    artifact_path=art,
                    metadata={
                        "run_id": run_id,
                        "parent_run_id": run_id,
                        "seed": seed,
                        "model": run_meta.get("model_name"),
                        "driver": run_meta.get("driver"),
                    },
                )
            )
    elif run_meta.get("submitted") is not False:
        art = run_dir / "workspace" / task.artifact_filename
        if art.is_file():
            out.append(Entrant(entrant_id=run_id, name=run_id, artifact_path=art, metadata={"run_id": run_id}))
    if not out:
        raise ValueError(f"No valid ONNX entrants found in {run_dir}")
    return out


def cmd_tournament(args: argparse.Namespace) -> None:
    task = get_task(args.game)
    entrants: list[Entrant] = list(task.anchor_entrants())
    seen_ids: set[str] = {e.entrant_id for e in entrants}
    for p in args.runs:
        for ent in _entrants_from_run_dir(task, Path(p)):
            if ent.entrant_id in seen_ids:
                raise ValueError(f"Duplicate entrant_id {ent.entrant_id!r} from {p}")
            seen_ids.add(ent.entrant_id)
            entrants.append(ent)
    tdir = Path(args.out).resolve()
    run_tournament(
        task,
        entrants,
        tdir,
        tournament_id=tdir.name,
        sims=args.sims if args.sims is not None else task.default_sims,
        opening_pairs=args.openings if args.openings is not None else task.default_openings,
        repeats=args.repeats,
        workers=args.workers,
    )


def cmd_pack(args: argparse.Namespace) -> None:
    task = get_task(args.game)
    mf = pack_submission(task, Path(args.run_dir), Path(args.out))
    console.print(f"Packed {mf['task']}/{mf['submission_id']} -> {args.out}")


def cmd_export_hf(args: argparse.Namespace) -> None:
    bdir = Path(args.bundles)
    bundle_dirs = sorted(p.parent for p in bdir.rglob("manifest.json"))
    tourn_dirs = [Path(p) for p in (args.tournaments or [])]
    notes = Path(args.release_notes).read_text(encoding="utf-8") if args.release_notes else ""
    out_dir = Path(args.out)
    stats = export_hf_dataset(
        out_dir,
        repo_id=args.repo,
        bundle_dirs=bundle_dirs,
        tournament_dirs=tourn_dirs,
        revision_label=args.revision,
        release_notes=notes,
        telemetry_only=args.telemetry_only,
    )
    console.print(
        f"Exported HF Dataset -> {stats['out_dir']} "
        f"(lb={stats['leaderboard_rows']}, subs={stats['submission_rows']}, "
        f"matches={stats['match_rows']}, traces={stats['trace_rows']})"
    )
    if args.push:
        url = publish_hf_dataset(out_dir, args.repo, token=args.token, private=args.private)
        console.print(f"Published -> {url}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="joseki", description="Joseki v0.3.0 — minimal orthogonal ML benchmark")
    ap.add_argument("--config", type=Path, default=None, help="Path to joseki.config.json")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s_list = sub.add_parser("list", help="List games, models, and harnesses")
    s_list.set_defaults(func=cmd_list)

    s_run = sub.add_parser("run", help="Run a (game, model, harness) experiment")
    s_run.add_argument("game", help="Game name (e.g. chess, go, poker)")
    s_run.add_argument("--model", required=True, help="Model name in joseki.config.json or provider:model")
    s_run.add_argument("--harness", default="pi", choices=list_harnesses(), help="Harness name")
    s_run.add_argument("--run-id", default=None, help="Optional run ID")
    s_run.add_argument("--out-dir", default=None, help="Runs output root directory")
    s_run.add_argument("--sandbox", default="docker", choices=("docker", "podman", "none"))
    s_run.add_argument("--image", default=None, help="Optional container image override")
    s_run.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"), help="Training compute device")
    s_run.add_argument("--paranoid", action="store_true", help="Pause before running train.py until approved")
    s_run.add_argument("--resume", action="store_true", help="Resume an interrupted run in place (requires --run-id)")
    s_run.set_defaults(func=cmd_run)

    s_app = sub.add_parser("approve", help="Approve or reject a paused paranoid code review")
    s_app.add_argument("run_dir", help="Run directory containing pending_review.json")
    s_app.add_argument("--reject", action="store_true", help="Reject instead of approve")
    s_app.add_argument("--reason", default="", help="Optional rejection reason")
    s_app.set_defaults(func=cmd_approve)

    s_tourn = sub.add_parser("tournament", help="Run a paired-opening tournament")
    s_tourn.add_argument("game")
    s_tourn.add_argument("runs", nargs="+")
    s_tourn.add_argument("--out", required=True)
    s_tourn.add_argument("--sims", type=int, default=None)
    s_tourn.add_argument("--openings", type=int, default=None)
    s_tourn.add_argument("--repeats", type=int, default=1)
    s_tourn.add_argument("--workers", type=int, default=4)
    s_tourn.set_defaults(func=cmd_tournament)

    s_pack = sub.add_parser("pack", help="Pack a verified submission bundle")
    s_pack.add_argument("game")
    s_pack.add_argument("run_dir")
    s_pack.add_argument("--out", required=True)
    s_pack.set_defaults(func=cmd_pack)

    s_exp = sub.add_parser("export-hf", help="Export Hugging Face dataset")
    s_exp.add_argument("--repo", required=True)
    s_exp.add_argument("--bundles", required=True)
    s_exp.add_argument("--tournaments", nargs="*", default=[])
    s_exp.add_argument("--release-notes", default=None)
    s_exp.add_argument("--revision", default=None)
    s_exp.add_argument("--telemetry-only", action="store_true")
    s_exp.add_argument("--out", required=True)
    s_exp.add_argument("--push", action="store_true")
    s_exp.add_argument("--private", action="store_true")
    s_exp.add_argument("--token", default=None)
    s_exp.set_defaults(func=cmd_export_hf)

    return ap


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
