"""Portable submission bundles & Hugging Face Hub dataset export (pack / verify / publish / pull / export-hf).

Produces a single Hugging Face Dataset repository layout with:
  - `eval.yaml` (HF Community Evals benchmark definition)
  - `README.md` (Dataset Card with explicit YAML `configs:` for the HF Dataset Viewer)
  - `tables/{leaderboard,submissions,matches,traces}.parquet` (explicit PyArrow schemas)
  - `artifacts/<task>/<budget>-<hw>/<submission_id>/...` (SHA-256-verified train.py + sealed artifacts/seeds)
  - `eval_results/<submission_id>.yaml` (model-repo score templates with an optional dataset revision)
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .arena import RULES_VERSION, load_match_records, unmetered_run
from .contracts import onnx_external_weight_files
from .elo import compute_elo_ratings
from .retrain import is_unchanged_starter, sha256_file, verify_immutable_files
from .task import MatchRecord, TaskSpec

BUNDLE_FORMAT_VERSION = 1

# Explicit PyArrow schemas so HF Dataset Viewer never hits type-inference mismatches across shards.
LEADERBOARD_SCHEMA = pa.schema(
    [
        ("task", pa.string()),
        ("budget_tier", pa.string()),
        ("hardware_bucket", pa.string()),
        ("submission_id", pa.string()),
        ("entrant_id", pa.string()),
        ("is_anchor", pa.bool_()),
        ("is_noop_starter", pa.bool_()),
        ("stop_reason", pa.string()),
        ("attempt", pa.int32()),
        ("backend_timeout_s", pa.float64()),
        ("metric_name", pa.string()),
        ("score", pa.float64()),
        ("higher_is_better", pa.bool_()),
        ("num_seeds", pa.int32()),
        ("pooled_elo", pa.float64()),
        ("mean_elo", pa.float64()),
        ("seed_std", pa.float64()),
        ("min_elo", pa.float64()),
        ("max_elo", pa.float64()),
        ("ci_low", pa.float64()),
        ("ci_high", pa.float64()),
        ("games", pa.int32()),
        ("wins", pa.int32()),
        ("draws", pa.int32()),
        ("losses", pa.int32()),
        ("win_rate", pa.float64()),
        ("anchor_win_rate", pa.float64()),
        ("anchor_games", pa.int32()),
        ("anchor_wdl", pa.string()),
        ("avg_move_ms", pa.float64()),
        ("model_spec", pa.string()),
        ("driver", pa.string()),
        ("reasoning_effort", pa.float64()),
        ("billed_agent_tokens", pa.int64()),
        ("thinking_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("compute_seconds", pa.float64()),
        ("container_overhead_seconds", pa.float64()),
        ("session_wall_seconds", pa.float64()),
        ("timing_mode", pa.string()),
        ("anchor_id", pa.string()),
        ("anchor_elo", pa.float64()),
        ("rating_version", pa.string()),
        ("rules_version", pa.string()),
        ("tournament_id", pa.string()),
        ("updated_at", pa.string()),
    ]
)

SUBMISSIONS_SCHEMA = pa.schema(
    [
        ("submission_id", pa.string()),
        ("task", pa.string()),
        ("budget_tier", pa.string()),
        ("hardware_bucket", pa.string()),
        ("model_spec", pa.string()),
        ("model_revision", pa.string()),
        ("backend", pa.string()),
        ("driver", pa.string()),
        ("reasoning_effort", pa.float64()),
        ("temperature", pa.float64()),
        ("extra_body_json", pa.string()),
        ("billed_agent_tokens", pa.int64()),
        ("thinking_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("compute_seconds", pa.float64()),
        ("container_overhead_seconds", pa.float64()),
        ("session_wall_seconds", pa.float64()),
        ("timing_mode", pa.string()),
        ("num_seeds", pa.int32()),
        ("seeds_json", pa.string()),
        ("hardware_json", pa.string()),
        ("retrain_hardware_json", pa.string()),
        ("dataset_json", pa.string()),
        ("train_py", pa.string()),
        ("is_noop_starter", pa.bool_()),
        ("stop_reason", pa.string()),
        ("attempt", pa.int32()),
        ("backend_timeout_s", pa.float64()),
        ("artifact_dir", pa.string()),
        ("packed_at", pa.int64()),
    ]
)

MATCHES_SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("task", pa.string()),
        ("tournament_id", pa.string()),
        ("budget_tier", pa.string()),
        ("rules_version", pa.string()),
        ("sims", pa.int32()),
        ("opening_idx", pa.int32()),
        ("repeat", pa.int32()),
        ("game_seed", pa.int64()),
        ("white_id", pa.string()),
        ("black_id", pa.string()),
        ("result", pa.string()),
        ("score_white", pa.float64()),
        ("opening_name", pa.string()),
        ("opening_fen", pa.string()),
        ("termination", pa.string()),
        ("plies", pa.int32()),
        ("moves_san", pa.list_(pa.string())),
        ("moves_uci", pa.list_(pa.string())),
        ("evals", pa.list_(pa.float64())),
        ("white_avg_ms", pa.float64()),
        ("black_avg_ms", pa.float64()),
        ("pgn", pa.string()),
        ("replay_json", pa.string()),
    ]
)

TRACES_SCHEMA = pa.schema(
    [
        ("submission_id", pa.string()),
        ("task", pa.string()),
        ("event_idx", pa.int32()),
        ("ts", pa.float64()),
        ("event_type", pa.string()),
        ("turn", pa.int32()),
        ("input_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("thinking_tokens", pa.int64()),
        ("elapsed_s", pa.float64()),
        ("tool", pa.string()),
        ("payload_json", pa.string()),
    ]
)


def _slug(value: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-")
    return s or "submission"


def _budget_tier_label(run_data: dict[str, Any]) -> str:
    ledger = run_data.get("ledger") or {}
    spec = ledger.get("spec") or {}
    if spec:
        name = str(spec.get("name") or "custom")
        tok = spec.get("max_agent_tokens")
        comp = spec.get("max_compute_seconds")
        if tok and comp:
            tok_s = f"{int(tok) // 1000}k" if int(tok) % 1000 == 0 else str(int(tok))
            return _slug(f"{name}-{tok_s}-{int(round(float(comp)))}s")
        if comp:
            return _slug(f"{name}-{int(round(float(comp)))}s")
        return _slug(name)
    tb = ledger.get("train_budget") or {}
    if tb:
        ver = str(run_data.get("version") or "0.3.0")
        flops = int(tb.get("flops") or 0)
        steps = int(tb.get("env_steps") or 0)
        return _slug(f"v{ver}-{flops}f-{steps}steps")
    return "custom"


def _hardware_bucket_label(hw: dict[str, Any] | None) -> str:
    if not hw:
        return "unknown"
    sandbox = str(hw.get("sandbox") or "host")
    dev = str(hw.get("device") or "cpu")
    cpus = hw.get("cpus_limit")
    if cpus:
        return _slug(f"{sandbox}-{dev}-{int(cpus)}cpu")
    return _slug(f"{sandbox}-{dev}")


def dataset_provenance(data_dir: Path) -> dict[str, Any]:
    """Capture immutable dataset metadata and SHA-256 hashes of every data file."""
    info: dict[str, Any] = {"dir_name": data_dir.name, "files_sha256": {}}
    meta_path = data_dir / "meta.json"
    if meta_path.is_file() and not meta_path.is_symlink():
        try:
            info["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    for fn in ("train.npz", "val.npz", "train.bin", "val.bin", "token_bytes.npy", "meta.json"):
        p = data_dir / fn
        if p.is_file() and not p.is_symlink():
            info["files_sha256"][fn] = sha256_file(p)
    return info


_HOST_PATH_RE = re.compile(r"/(?:Users|home|data)/[^\s\"']+/([^/\s\"']+)")


def _scrub_host_paths(obj: Any) -> Any:
    """Recursively strip operator-local absolute paths from serialized metadata."""
    if isinstance(obj, str):
        m = re.match(r"^Missing artifact:\s+(.+)$", obj.strip())
        if m:
            return f"missing_exploration_artifact: {Path(m.group(1).strip()).name}"
        return _HOST_PATH_RE.sub(r"\1", obj)
    if isinstance(obj, list):
        return [_scrub_host_paths(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _scrub_host_paths(v) for k, v in obj.items()}
    return obj


def _strip_onnx_source_metadata(onnx_path: Path) -> bool:
    """Recursively strip exporter metadata_props and doc_string fields from an ONNX protobuf.

    Preserves external weight sidecar references (`TensorProto.external_data`) untouched
    by loading with `load_external_data=False` and writing only when metadata was removed.
    """
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)

    def _strip_msg(msg: Any) -> bool:
        changed = False
        for fd, val in list(msg.ListFields()):
            if fd.name == "metadata_props" and len(val) > 0:
                msg.ClearField("metadata_props")
                changed = True
            elif fd.name == "doc_string" and val:
                msg.ClearField("doc_string")
                changed = True
            elif fd.type == fd.TYPE_MESSAGE:
                if fd.is_repeated:
                    for sub in val:
                        changed = _strip_msg(sub) or changed
                else:
                    changed = _strip_msg(val) or changed
        return changed

    changed = _strip_msg(model)
    if changed:
        onnx_path.write_bytes(model.SerializeToString())
        onnx.checker.check_model(str(onnx_path))
    return changed


def _sanitize_run_metadata(rd: dict[str, Any]) -> dict[str, Any]:
    """Strip host-local paths while keeping model, harness, budget, ledger, inference, dataset, and hardware."""
    keep_keys = (
        "version",
        "run_id",
        "task",
        "driver",
        "backend",
        "model_name",
        "model_spec",
        "inference",
        "dataset",
        "joseki_code_sha256",
        "base_state_sha256",
        "starter_train_sha256",
        "final_train_sha256",
        "submitted",
        "unchanged_starter",
        "stop_reason",
        "ledger",
        "hardware",
        "validation",
    )
    return _scrub_host_paths({k: copy.deepcopy(rd[k]) for k in keep_keys if k in rd})


def pack_submission(
    task: TaskSpec,
    run_dir: Path,
    out_dir: Path,
    *,
    include_trace: bool = True,
    submission_id: str | None = None,
    reject_unchanged: bool = True,
) -> dict[str, Any]:
    """Pack a verified Joseki run (plus sealed retrained seeds if present) into a portable SHA-256 bundle."""
    run_dir = run_dir.resolve()
    ws = run_dir / "workspace" if (run_dir / "workspace").is_dir() else run_dir
    if ws.is_symlink():
        raise ValueError("Refusing to pack symlinked workspace")

    rj = run_dir / "run.json"
    if not rj.is_file():
        raise FileNotFoundError(f"Missing run.json in {run_dir}")
    rd = json.loads(rj.read_text(encoding="utf-8"))
    if unmetered_run(rd):
        raise ValueError(f"Refusing to pack unmetered run {run_dir.name!r}")
    if rd.get("task") and rd["task"] != task.name:
        raise ValueError(f"Run task {rd['task']!r} does not match requested task {task.name!r}")

    ok_imm, imm_errs = verify_immutable_files(ws)
    if not ok_imm:
        raise ValueError("Immutable file check failed: " + "; ".join(imm_errs))

    train_py = ws / "train.py"
    if train_py.is_symlink() or not train_py.is_file():
        raise FileNotFoundError(f"Missing train.py in {ws}")
    if reject_unchanged and is_unchanged_starter(ws):
        raise ValueError(
            f"Refusing to pack unchanged starter train.py in {run_dir.name!r} "
            "(pass reject_unchanged=False / --allow-unchanged to explicitly pack a baseline)."
        )

    sub_id = _slug(submission_id or str(rd.get("run_id") or run_dir.name))
    out_dir = out_dir.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    file_hashes: dict[str, str] = {}

    def _copy_hashed(src: Path, rel_dst: str) -> None:
        if src.is_symlink() or not src.is_file():
            raise ValueError(f"Expected regular file at {src}")
        dst = out_dir / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        file_hashes[rel_dst] = sha256_file(dst)

    def _copy_artifact_with_externals(src_art: Path, rel_dst: str) -> list[str]:
        if src_art.suffix.lower() == ".onnx":
            ext_files = onnx_external_weight_files(src_art)
            if ext_files:
                # Inline external weight sidecars into a single self-contained ONNX file
                # so browser onnxruntime-web can load checkpoints directly from bytes.
                try:
                    import onnx

                    dst = out_dir / rel_dst
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    model = onnx.load(str(src_art), load_external_data=True)
                    onnx.save_model(model, str(dst), save_as_external_data=False)
                    file_hashes[rel_dst] = sha256_file(dst)
                    return []
                except Exception:
                    pass
        _copy_hashed(src_art, rel_dst)
        ext_rels: list[str] = []
        if src_art.suffix.lower() == ".onnx":
            art_dir = src_art.parent.resolve()
            rel_parent = Path(rel_dst).parent
            for ext_file in onnx_external_weight_files(src_art):
                rel_ext = (rel_parent / ext_file.resolve().relative_to(art_dir)).as_posix()
                _copy_hashed(ext_file, rel_ext)
                ext_rels.append(rel_ext)
        return ext_rels

    _copy_hashed(train_py, "train.py")

    sanitized_run = _sanitize_run_metadata(rd)
    run_out = out_dir / "run.json"
    run_out.write_text(json.dumps(sanitized_run, indent=2), encoding="utf-8")
    file_hashes["run.json"] = sha256_file(run_out)

    trace_src = run_dir / "trace.jsonl"
    if include_trace and trace_src.is_file() and not trace_src.is_symlink():
        _copy_hashed(trace_src, "trace.jsonl")

    seeds_manifest: list[dict[str, Any]] = []
    retrain_hardware: dict[str, Any] | None = None
    retrain_time_budget: float | None = None
    retrain_flop_budget: int | None = None
    retrain_env_step_budget: int | None = None
    git_history: list[dict[str, str]] = []

    rt_path = run_dir / "retrain" / "retrain.json"
    if rt_path.is_file() and not rt_path.is_symlink():
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
        retrain_hardware = rt.get("hardware")
        retrain_time_budget = rt.get("time_budget")
        retrain_flop_budget = rt.get("flop_budget")
        retrain_env_step_budget = rt.get("env_step_budget")
        git_history = list(rt.get("git_history") or [])
        rt_results = list(rt.get("results") or [])
        failed_seeds = [srec.get("seed") for srec in rt_results if not srec.get("valid")]
        if failed_seeds or (rt.get("seeds") and len(rt_results) != len(rt.get("seeds", []))):
            raise ValueError(
                f"Refusing to pack incomplete retrain for {run_dir.name!r}: "
                f"failed seeds={failed_seeds} (all K retrain seeds must be valid)."
            )
        for srec in rt_results:
            seed_num = int(srec["seed"])
            sdir = Path(srec["dir"])
            if not (sdir / task.artifact_filename).is_file():
                local_sdir = run_dir / "retrain" / f"seed_{seed_num}"
                if (local_sdir / task.artifact_filename).is_file():
                    sdir = local_sdir
            art = sdir / task.artifact_filename
            if not art.is_file():
                raise ValueError(f"Missing retrained artifact for seed {seed_num} in {run_dir.name!r}")
            val = task.validate_artifact(sdir)
            if not val.valid:
                raise ValueError(f"Invalid retrained artifact for seed {seed_num} in {run_dir.name!r}: {'; '.join(val.errors)}")
            rel = f"seeds/seed_{seed_num}/{task.artifact_filename}"
            ext_rels = _copy_artifact_with_externals(art, rel)
            seed_metrics: dict[str, Any] = dict(srec.get("metrics") or {})
            fr = srec.get("flop_report")
            if isinstance(fr, dict):
                for fk in (
                    "budget_flops",
                    "hard_limit_flops",
                    "measured_flops",
                    "measured_torch_flops",
                    "measured_external_flops",
                    "flops_exceeded",
                    "budget_env_steps",
                    "hard_limit_env_steps",
                    "measured_env_steps",
                    "env_steps_exceeded",
                    "exceeded",
                    "stop_limit",
                    "counted_limit_ok",
                    "time_budget_s",
                ):
                    if fk in fr and fr[fk] is not None:
                        seed_metrics[fk] = fr[fk]
                if fr.get("elapsed_s") is not None:
                    seed_metrics["runner_elapsed_s"] = fr["elapsed_s"]
            if srec.get("stop_limit") and "stop_limit" not in seed_metrics:
                seed_metrics["stop_limit"] = srec["stop_limit"]
            grader_val = srec.get("validation")
            pack_val = val.to_dict()
            seed_entry: dict[str, Any] = {
                "seed": seed_num,
                "artifact": rel,
                "sha256": file_hashes[rel],
                "original_graded_sha256": str(srec.get("artifact_sha256") or file_hashes[rel]),
                "elapsed_s": srec.get("elapsed_s"),
                "validation": _scrub_host_paths(grader_val) if isinstance(grader_val, dict) else pack_val,
                "pack_validation": pack_val,
                "metrics": seed_metrics,
            }
            if ext_rels:
                seed_entry["external_files"] = ext_rels
            seeds_manifest.append(seed_entry)

    single_artifact: dict[str, Any] | None = None
    if not seeds_manifest:
        art = ws / task.artifact_filename
        val = task.validate_artifact(ws)
        if not art.is_file() or not val.valid:
            errs = "; ".join(val.errors) if val.errors else f"missing {task.artifact_filename}"
            raise ValueError(f"Cannot pack invalid artifact: {errs}")
        rel = f"artifact/{task.artifact_filename}"
        ext_rels = _copy_artifact_with_externals(art, rel)
        single_artifact = {
            "artifact": rel,
            "sha256": file_hashes[rel],
            "validation": val.to_dict(),
        }
        if ext_rels:
            single_artifact["external_files"] = ext_rels

    hw_ref = retrain_hardware or rd.get("hardware")
    manifest: dict[str, Any] = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "submission_id": sub_id,
        "task": task.name,
        "task_kind": "scalar" if task.is_scalar_task else "arena",
        "artifact_filename": task.artifact_filename,
        "budget_tier": _budget_tier_label(rd),
        "hardware_bucket": _hardware_bucket_label(hw_ref),
        "model_spec": rd.get("model_spec"),
        "backend": rd.get("backend"),
        "driver": rd.get("driver"),
        "inference": rd.get("inference"),
        "dataset": rd.get("dataset"),
        "ledger": rd.get("ledger"),
        "hardware": rd.get("hardware"),
        "retrain_hardware": retrain_hardware,
        "retrain_time_budget": retrain_time_budget,
        "retrain_flop_budget": retrain_flop_budget,
        "retrain_env_step_budget": retrain_env_step_budget,
        "git_history": git_history,
        "seeds": seeds_manifest,
        "single_artifact": single_artifact,
        "files": file_hashes,
        "packed_at": int(time.time()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_bundle(bundle_dir: Path) -> tuple[bool, list[str]]:
    """Verify a packed/pulled Joseki submission bundle's manifest and SHA-256 checksums."""
    mp = bundle_dir / "manifest.json"
    if mp.is_symlink() or not mp.is_file():
        return False, ["Missing manifest.json"]
    try:
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False, ["Invalid manifest.json"]
    except (OSError, ValueError) as exc:
        return False, [f"Invalid manifest.json: {exc}"]

    if manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
        return False, [f"Unsupported bundle format_version: {manifest.get('format_version')}"]

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return False, ["Manifest contains no file checksums"]

    root = bundle_dir.resolve()
    errors: list[str] = []
    for rel, expected_sha in files.items():
        if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
            errors.append(f"Invalid bundle file path: {rel}")
            continue
        p = root / rel
        if p.is_symlink() or not p.is_file() or root not in p.resolve().parents:
            errors.append(f"Missing or invalid bundle file: {rel}")
            continue
        if sha256_file(p) != expected_sha:
            errors.append(f"Checksum mismatch: {rel}")
            continue
        if p.suffix.lower() == ".onnx":
            try:
                ext_files = onnx_external_weight_files(p)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"ONNX external weights invalid for {rel}: {exc}")
                continue
            for ext_p in ext_files:
                try:
                    ext_rel = ext_p.resolve().relative_to(root).as_posix()
                except ValueError:
                    errors.append(f"ONNX external weight escapes bundle root: {ext_p}")
                    continue
                if ext_rel not in files:
                    errors.append(f"ONNX external weight not covered by manifest: {ext_rel}")
    return len(errors) == 0, errors


_EFFORT_LEVEL_MAP: dict[str, float] = {
    "none": 0.0,
    "off": 0.0,
    "minimal": 0.1,
    "low": 0.25,
    "medium": 0.5,
    "high": 0.75,
    "xhigh": 0.95,
    "max": 1.0,
}


def _extract_reasoning_effort(mf: dict[str, Any]) -> float | None:
    inf = mf.get("inference") or {}
    eb = inf.get("extra_body") or {}
    val = eb.get("reasoning_effort")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        mapped = _EFFORT_LEVEL_MAP.get(val.strip().lower())
        if mapped is not None:
            return mapped
    reasoning = eb.get("reasoning")
    if isinstance(reasoning, dict):
        if reasoning.get("enabled") is False or reasoning.get("exclude") is True:
            return 0.0
        rval = reasoning.get("effort")
        if isinstance(rval, (int, float)) and not isinstance(rval, bool):
            return float(rval)
        if isinstance(rval, str):
            mapped = _EFFORT_LEVEL_MAP.get(rval.strip().lower())
            if mapped is not None:
                return mapped
    oc = eb.get("output_config")
    if isinstance(oc, dict):
        oval = oc.get("effort")
        if isinstance(oval, (int, float)) and not isinstance(oval, bool):
            return float(oval)
        if isinstance(oval, str):
            mapped = _EFFORT_LEVEL_MAP.get(oval.strip().lower())
            if mapped is not None:
                return mapped
    ctk = eb.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if ctk.get("enable_thinking") is False:
            return 0.0
        cval = ctk.get("reasoning_effort")
        if isinstance(cval, (int, float)) and not isinstance(cval, bool):
            return float(cval)
        if isinstance(cval, str):
            mapped = _EFFORT_LEVEL_MAP.get(cval.strip().lower())
            if mapped is not None:
                return mapped
    return None


def _infer_bundle_task_kind(mf: dict[str, Any]) -> str:
    """Resolve the evaluation mode for a standalone bundle, including older manifests."""
    kind = mf.get("task_kind")
    if kind in ("scalar", "arena"):
        return kind
    from ..tasks import get_task, list_tasks

    if mf["task"] in list_tasks():
        return "scalar" if get_task(mf["task"]).is_scalar_task else "arena"
    return "scalar" if mf.get("artifact_filename") == "metrics.json" else "arena"


def _format_eval_result_yaml(
    *,
    repo_id: str,
    task_id: str,
    value_str: str,
    date_str: str,
    notes: str,
    revision: str | None = None,
) -> str:
    rev_line = f"    revision: {json.dumps(revision)}\n" if revision else ""
    return (
        f"- dataset:\n"
        f"    id: {json.dumps(repo_id)}\n"
        f"    task_id: {json.dumps(task_id)}\n"
        f"{rev_line}"
        f"  value: {value_str}\n"
        f"  date: \"{date_str}\"\n"
        f"  notes: {json.dumps(notes)}\n"
    )


def export_hf_dataset(
    out_dir: Path,
    *,
    repo_id: str,
    bundle_dirs: list[Path],
    tournament_dirs: list[Path],
    revision_label: str | None = None,
    release_notes: str = "",
    telemetry_only: bool = False,
) -> dict[str, Any]:
    """Build a complete, HF Dataset Viewer-ready repository folder with explicit Arrow schemas.

    Writes:
      - `README.md` (Dataset Card with YAML `configs:` pointing at `tables/*.parquet`)
      - `eval.yaml` (HF Community Evals specification)
      - `tables/{leaderboard,submissions,matches,traces}.parquet`
      - `artifacts/<task>/<budget>-<hw>/<submission_id>/...`
      - `eval_results/<submission_id>.yaml` (model-repo score templates)
    """
    out_dir = out_dir.resolve()
    revision = (revision_label or "").strip() or None
    tables_dir = out_dir / "tables"
    artifacts_dir = out_dir / "artifacts"
    eval_results_dir = out_dir / "eval_results"
    tables_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    eval_results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify and copy bundles into artifacts/ + collect submission & trace rows
    # Explicit allowlist for public trace metadata (strips raw provider thinking/reasoning blocks & prompts).
    _PUBLIC_TRACE_FIELDS = (
        "ts",
        "type",
        "event",
        "turn",
        "attempt",
        "repair_attempt",
        "tool",
        *([] if telemetry_only else ["command"]),
        "exit_code",
        "elapsed_s",
        "duration_s",
        "prompt_eval_s",
        "generation_s",
        "turn_tps",
        "input_tokens",
        "cached_input_tokens",
        "uncached_input_tokens",
        "cache_creation_input_tokens",
        "output_tokens",
        "thinking_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "billed_agent_tokens",
        "stop_reason",
        "finish_reason",
        "status",
        "error",
    )

    def _sanitize_trace_event(ev: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {k: ev[k] for k in _PUBLIC_TRACE_FIELDS if k in ev and ev[k] is not None}
        if isinstance(ev.get("tool_calls"), list):
            tnames = [str(tc.get("name")) for tc in ev["tool_calls"] if isinstance(tc, dict) and tc.get("name")]
            if tnames:
                clean["tool_names"] = tnames
        if isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            clean["usage"] = {
                k: u[k]
                for k in (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "input_tokens",
                    "output_tokens",
                    "thinking_tokens",
                    "cache_read_tokens",
                    "cache_creation_tokens",
                )
                if k in u and u[k] is not None
            }
        return clean

    manifests_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    submission_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []

    for bdir in bundle_dirs:
        ok, errs = verify_bundle(bdir)
        if not ok:
            raise ValueError(f"Bundle {bdir} failed verification: {'; '.join(errs)}")
        mf = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        sub_id = str(mf["submission_id"])
        task_name = str(mf["task"])
        budget_tier = str(mf.get("budget_tier") or "custom")
        hw_bucket = str(mf.get("hardware_bucket") or "unknown")
        rel_art = f"artifacts/{task_name}/{budget_tier}-{hw_bucket}/{sub_id}"
        dst_art = out_dir / rel_art
        pub_mf = copy.deepcopy(mf)
        if dst_art.resolve() != bdir.resolve():
            if dst_art.exists():
                shutil.rmtree(dst_art)
            shutil.copytree(bdir, dst_art)
            # Sanitize copied trace.jsonl in artifacts/ so raw provider thinking blocks are never published
            dst_trace = dst_art / "trace.jsonl"
            if dst_trace.is_file():
                sanitized_lines: list[str] = []
                for raw_ln in dst_trace.read_text(encoding="utf-8").splitlines():
                    raw_ln = raw_ln.strip()
                    if not raw_ln:
                        continue
                    try:
                        sanitized_lines.append(json.dumps(_sanitize_trace_event(json.loads(raw_ln))))
                    except ValueError:
                        continue
                dst_trace.write_text("\n".join(sanitized_lines) + ("\n" if sanitized_lines else ""), encoding="utf-8")
            # Re-sanitize copied run.json so host-local paths never leak from older packed bundles
            dst_run_json = dst_art / "run.json"
            if dst_run_json.is_file():
                try:
                    raw_rj = json.loads(dst_run_json.read_text(encoding="utf-8"))
                    if isinstance(raw_rj, dict):
                        dst_run_json.write_text(
                            json.dumps(_sanitize_run_metadata(raw_rj), indent=2),
                            encoding="utf-8",
                        )
                except ValueError:
                    pass
            stripped_onnx_rels: set[str] = set()
            if telemetry_only:
                # Strip model-generated code, raw session logs, and ONNX source stack-trace metadata
                (dst_art / "train.py").unlink(missing_ok=True)
                sess_dir = dst_art / ".joseki_session"
                if sess_dir.exists():
                    shutil.rmtree(sess_dir)
                for onnx_p in sorted(dst_art.rglob("*.onnx")):
                    if onnx_p.is_file() and not onnx_p.is_symlink():
                        if _strip_onnx_source_metadata(onnx_p):
                            stripped_onnx_rels.add(onnx_p.relative_to(dst_art).as_posix())

            # Rebuild public manifest.json from the finished, sanitized directory so verify_bundle passes 100%
            pub_files: dict[str, str] = dict(pub_mf.get("files") or {})
            if telemetry_only:
                pub_mf["telemetry_only"] = True
                if "train.py" in pub_files:
                    pub_mf["private_train_py_sha256"] = pub_files.pop("train.py")
            updated_files: dict[str, str] = {}
            for rel in list(pub_files):
                fp = dst_art / rel
                if fp.is_file() and not fp.is_symlink():
                    updated_files[rel] = sha256_file(fp)
            pub_mf["files"] = updated_files
            for seed_rec in pub_mf.get("seeds") or []:
                rel = str(seed_rec.get("artifact") or "")
                orig_sha = str(seed_rec.get("original_graded_sha256") or seed_rec.get("sha256") or "")
                if orig_sha:
                    seed_rec["original_graded_sha256"] = orig_sha
                if rel and rel in updated_files:
                    seed_rec["sha256"] = updated_files[rel]
                if rel in stripped_onnx_rels:
                    seed_rec["metadata_stripped"] = True
            sa_rec = pub_mf.get("single_artifact")
            if isinstance(sa_rec, dict):
                rel = str(sa_rec.get("artifact") or "")
                orig_sha = str(sa_rec.get("original_graded_sha256") or sa_rec.get("sha256") or "")
                if orig_sha:
                    sa_rec["original_graded_sha256"] = orig_sha
                if rel and rel in updated_files:
                    sa_rec["sha256"] = updated_files[rel]
                if rel in stripped_onnx_rels:
                    sa_rec["metadata_stripped"] = True
            (dst_art / "manifest.json").write_text(json.dumps(pub_mf, indent=2), encoding="utf-8")
            ok_pub, errs_pub = verify_bundle(dst_art)
            if not ok_pub:
                raise ValueError(f"Exported bundle {dst_art} failed verification: {'; '.join(errs_pub)}")

        mf = pub_mf

        train_p = bdir / "train.py"
        train_src = "" if telemetry_only else (train_p.read_text(encoding="utf-8") if train_p.is_file() else "")
        starter_sha = _starter_train_sha256(task_name)
        train_sha = sha256_file(train_p) if train_p.is_file() else ""
        is_noop = bool(starter_sha and train_sha and train_sha == starter_sha)
        run_json_p = bdir / "run.json"
        stop_reason = ""
        attempt_num = 1
        backend_timeout_s = 300.0
        if run_json_p.is_file():
            try:
                rj_data = json.loads(run_json_p.read_text(encoding="utf-8"))
                stop_reason = str(rj_data.get("stop_reason") or "")
                if rj_data.get("attempt") is not None:
                    attempt_num = int(rj_data["attempt"])
                if rj_data.get("backend_timeout_s") is not None:
                    backend_timeout_s = float(rj_data["backend_timeout_s"])
            except Exception:
                stop_reason = ""
        manifests_by_key[(task_name, sub_id)] = {
            **mf,
            "_artifact_dir": rel_art,
            "_is_noop_starter": is_noop,
            "_stop_reason": stop_reason,
            "_attempt": attempt_num,
            "_backend_timeout_s": backend_timeout_s,
        }
        led = mf.get("ledger") or {}
        inf = mf.get("inference") or {}
        eff = _extract_reasoning_effort(mf)
        submission_rows.append(
            {
                "submission_id": sub_id,
                "task": task_name,
                "budget_tier": budget_tier,
                "hardware_bucket": hw_bucket,
                "model_spec": str(mf.get("model_spec") or ""),
                "model_revision": str(inf.get("model_revision") or ""),
                "backend": str(mf.get("backend") or ""),
                "driver": str(mf.get("driver") or ""),
                "reasoning_effort": eff,
                "temperature": float(inf["temp"]) if inf.get("temp") is not None else None,
                "extra_body_json": json.dumps(inf.get("extra_body") or {}),
                "billed_agent_tokens": int(led.get("billed_agent_tokens") or 0),
                "thinking_tokens": int(led.get("thinking_tokens") or 0),
                "output_tokens": int(led.get("output_tokens") or 0),
                "compute_seconds": float(led.get("compute_seconds") or 0.0),
                "container_overhead_seconds": float(led.get("container_overhead_seconds") or 0.0),
                "session_wall_seconds": float(led.get("session_wall_seconds") or 0.0),
                "timing_mode": str(led.get("timing_mode") or "command_wall"),
                "num_seeds": len(mf.get("seeds") or []),
                "seeds_json": json.dumps(mf.get("seeds") or []),
                "hardware_json": json.dumps(mf.get("hardware") or {}),
                "retrain_hardware_json": json.dumps(mf.get("retrain_hardware") or {}),
                "dataset_json": json.dumps(mf.get("dataset") or {}),
                "train_py": train_src,
                "is_noop_starter": is_noop,
                "stop_reason": stop_reason,
                "attempt": attempt_num,
                "backend_timeout_s": backend_timeout_s,
                "artifact_dir": rel_art,
                "packed_at": int(mf.get("packed_at") or 0),
            }
        )

        trace_p = bdir / "trace.jsonl"
        if trace_p.is_file():
            for idx_ev, line in enumerate(trace_p.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                trace_rows.append(
                    {
                        "submission_id": sub_id,
                        "task": task_name,
                        "event_idx": idx_ev,
                        "ts": float(ev.get("ts") or 0.0),
                        "event_type": str(ev.get("type") or ""),
                        "turn": int(ev["turn"]) if ev.get("turn") is not None else None,
                        "input_tokens": int(ev["input_tokens"]) if ev.get("input_tokens") is not None else None,
                        "output_tokens": int(ev["output_tokens"]) if ev.get("output_tokens") is not None else None,
                        "thinking_tokens": int(ev["thinking_tokens"]) if ev.get("thinking_tokens") is not None else None,
                        "elapsed_s": float(ev["elapsed_s"]) if ev.get("elapsed_s") is not None else None,
                        "tool": str(ev["tool"]) if ev.get("tool") is not None else None,
                        "payload_json": json.dumps(_sanitize_trace_event(ev)),
                    }
                )

    # 2. Merge existing matches.parquet (if exporting incrementally) + new tournament games
    matches_by_id: dict[tuple[str, str, str], dict[str, Any]] = {}
    existing_matches_pq = tables_dir / "matches.parquet"
    if existing_matches_pq.is_file():
        for row in pq.read_table(existing_matches_pq).to_pylist():
            matches_by_id[(row["game_id"], row["white_id"], row["black_id"])] = row

    leaderboard_rows: list[dict[str, Any]] = []
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    task_ids: dict[str, str] = {}

    for tdir in tournament_dirs:
        tj = tdir / "tournament.json"
        if not tj.is_file():
            continue
        state = json.loads(tj.read_text(encoding="utf-8"))
        task_name = str(state.get("task") or "chess")
        mode = "scalar" if state.get("mode") == "scalar" else "arena"
        task_eval_id = f"{task_name}_{mode}"
        task_ids[task_name] = task_eval_id
        tid = str(state.get("tournament_id") or tdir.name)
        snap = state.get("rating_snapshot") or {}
        anchor_id = str(snap.get("anchor_id") or "")
        anchor_elo = float(snap.get("anchor_elo") or 0.0)
        rating_ver = str(snap.get("version") or "bt-v1")
        rules_ver = str(state.get("rules_version") or RULES_VERSION)
        default_sims = int(state.get("sims") or 0)

        # Infer uniform budget_tier for the tournament from packed bundles of this task
        task_tiers = {
            str(m.get("budget_tier") or "")
            for (tk, _), m in manifests_by_key.items()
            if tk == task_name and m.get("budget_tier")
        }
        tourn_budget_tier = next(iter(task_tiers)) if len(task_tiers) == 1 else ""

        # Ingest matches
        gjl = tdir / "games.jsonl"
        tourn_games = load_match_records([gjl])
        for rec in tourn_games:
            matches_by_id[(rec.game_id, rec.white_id, rec.black_id)] = {
                "game_id": rec.game_id,
                "task": task_name,
                "tournament_id": tid,
                "budget_tier": tourn_budget_tier,
                "rules_version": rec.rules_version or rules_ver,
                "sims": int(rec.sims if rec.sims is not None else default_sims),
                "opening_idx": int(rec.opening_idx) if rec.opening_idx is not None else -1,
                "repeat": int(rec.repeat),
                "game_seed": int(rec.game_seed) if rec.game_seed is not None else 0,
                "white_id": rec.white_id,
                "black_id": rec.black_id,
                "result": rec.result,
                "score_white": float(rec.score_white),
                "opening_name": rec.opening_name,
                "opening_fen": rec.opening_fen,
                "termination": rec.termination,
                "plies": int(rec.plies),
                "moves_san": list(rec.moves_san),
                "moves_uci": list(rec.moves_uci),
                "evals": [float(x) for x in rec.evals],
                "white_avg_ms": float(rec.white_avg_ms),
                "black_avg_ms": float(rec.black_avg_ms),
                "pgn": rec.pgn,
                "replay_json": json.dumps(rec.replay) if rec.replay is not None else "",
            }

        # Scalar benchmarks (e.g. autoresearch val_bpb)
        if mode == "scalar":
            metric_name = str(state.get("metric_name") or "val_bpb")
            higher_is_better = bool(state.get("higher_is_better", False))
            for row in state.get("leaderboard") or []:
                eid = str(row.get("entrant_id") or row.get("name") or "")
                meta = row.get("metadata") or {}
                mf = manifests_by_key.get((task_name, eid)) or {}
                led = mf.get("ledger") or meta.get("ledger") or {}
                eff = _extract_reasoning_effort(mf) if mf else None
                raw_score = row.get(metric_name, row.get("val_bpb"))
                if raw_score is None:
                    continue
                score_v = float(raw_score)
                leaderboard_rows.append(
                    {
                        "task": task_name,
                        "budget_tier": str(mf.get("budget_tier") or ""),
                        "hardware_bucket": str(mf.get("hardware_bucket") or ""),
                        "submission_id": eid,
                        "entrant_id": eid,
                        "is_anchor": bool(row.get("is_anchor", False)),
                        "is_noop_starter": bool(mf.get("_is_noop_starter", False)),
                        "stop_reason": str(mf.get("_stop_reason") or ""),
                        "attempt": int(mf.get("_attempt", 1)),
                        "backend_timeout_s": float(mf.get("_backend_timeout_s", 300.0)),
                        "metric_name": metric_name,
                        "score": score_v,
                        "higher_is_better": higher_is_better,
                        "num_seeds": int(row.get("num_seeds", 1)),
                        "pooled_elo": None,
                        "mean_elo": None,
                        "seed_std": float(row.get("seed_std", 0.0)),
                        "min_elo": None,
                        "max_elo": None,
                        "ci_low": None,
                        "ci_high": None,
                        "games": int(row.get("num_seeds", 1)),
                        "wins": 0,
                        "draws": 0,
                        "losses": 0,
                        "win_rate": 0.0,
                        "anchor_win_rate": None,
                        "anchor_games": 0,
                        "anchor_wdl": "",
                        "avg_move_ms": 0.0,
                        "model_spec": str(mf.get("model_spec") or meta.get("model_spec") or ""),
                        "driver": str(mf.get("driver") or meta.get("driver") or ""),
                        "reasoning_effort": eff,
                        "billed_agent_tokens": int(led.get("billed_agent_tokens") or 0),
                        "thinking_tokens": int(led.get("thinking_tokens") or 0),
                        "output_tokens": int(led.get("output_tokens") or 0),
                        "compute_seconds": float(led.get("compute_seconds") or 0.0),
                        "container_overhead_seconds": float(led.get("container_overhead_seconds") or 0.0),
                        "session_wall_seconds": float(led.get("session_wall_seconds") or 0.0),
                        "timing_mode": str(led.get("timing_mode") or ""),
                        "anchor_id": "",
                        "anchor_elo": 0.0,
                        "rating_version": "scalar-v1",
                        "rules_version": rules_ver,
                        "tournament_id": tid,
                        "updated_at": now_iso,
                    }
                )
                eval_yaml_text = _format_eval_result_yaml(
                    repo_id=repo_id,
                    task_id=task_eval_id,
                    value_str=f"{score_v:.6f}",
                    date_str=now_iso[:10],
                    notes=(
                        f"metric={metric_name}, driver={mf.get('driver') or meta.get('driver') or ''}, "
                        f"budget={mf.get('budget_tier') or ''}, hw={mf.get('hardware_bucket') or ''}, "
                        f"seeds={int(row.get('num_seeds', 1))}"
                    ),
                    revision=revision,
                )
                (eval_results_dir / f"{_slug(task_name)}__{_slug(eid)}.yaml").write_text(eval_yaml_text, encoding="utf-8")
            continue

        # Competitive arenas: compute pooled Bradley-Terry ratings + seed-aware bootstrap CIs identically to the verifier
        tournament_start = len(leaderboard_rows)
        summary_by_run = {g["run_id"]: g for g in (state.get("multi_seed_summary") or [])}
        anchor_h2h = _compute_anchor_h2h(tourn_games, anchor_id)
        pooled_by_id: dict[str, dict[str, Any]] = {}
        if tourn_games:
            pooled_list = _compute_pooled_ratings_from_records(
                tourn_games,
                anchor_id=anchor_id or None,
                anchor_elo=anchor_elo if anchor_id else 400.0,
                pooled=bool(summary_by_run),
            )
            pooled_by_id = {r["entrant_id"]: r for r in pooled_list}

        emitted_parents: set[str] = set()
        for row in state.get("leaderboard") or []:
            meta = row.get("metadata") or {}
            pid = meta.get("parent_run_id")
            if pid and pid in summary_by_run:
                if pid in emitted_parents:
                    continue
                emitted_parents.add(pid)
                g = summary_by_run[pid]
                mf = manifests_by_key.get((task_name, pid)) or {}
                led = mf.get("ledger") or meta.get("ledger") or {}
                eff = _extract_reasoning_effort(mf) if mf else None
                seed_rows = [r for r in state["leaderboard"] if (r.get("metadata") or {}).get("parent_run_id") == pid]
                pr = pooled_by_id.get(pid)
                if pr is not None:
                    pooled_elo_v = float(pr["elo"])
                    ci_low_v = float(pr["ci_low"])
                    ci_high_v = float(pr["ci_high"])
                    tot_g = int(pr["games"])
                    tot_w = int(pr["wins"])
                    tot_d = int(pr["draws"])
                    tot_l = int(pr["losses"])
                else:
                    pooled_elo_v = float(g["pooled_elo"])
                    ci_low_v = float(g.get("pooled_ci_low", g["min_elo"]))
                    ci_high_v = float(g.get("pooled_ci_high", g["max_elo"]))
                    tot_g = sum(int(r.get("games", 0)) for r in seed_rows)
                    tot_w = sum(int(r.get("wins", 0)) for r in seed_rows)
                    tot_d = sum(int(r.get("draws", 0)) for r in seed_rows)
                    tot_l = sum(int(r.get("losses", 0)) for r in seed_rows)
                avg_ms = sum(float(r.get("avg_move_ms", 0.0)) for r in seed_rows) / max(1, len(seed_rows))
                aw, ad, al = anchor_h2h.get(pid, (0, 0, 0))
                atot = aw + ad + al
                leaderboard_rows.append(
                    {
                        "task": task_name,
                        "budget_tier": str(mf.get("budget_tier") or ""),
                        "hardware_bucket": str(mf.get("hardware_bucket") or ""),
                        "submission_id": pid,
                        "entrant_id": pid,
                        "is_anchor": False,
                        "is_noop_starter": bool(mf.get("_is_noop_starter", False)),
                        "stop_reason": str(mf.get("_stop_reason") or ""),
                        "attempt": int(mf.get("_attempt", 1)),
                        "backend_timeout_s": float(mf.get("_backend_timeout_s", 300.0)),
                        "metric_name": "elo",
                        "score": pooled_elo_v,
                        "higher_is_better": True,
                        "num_seeds": int(g["num_seeds"]),
                        "pooled_elo": pooled_elo_v,
                        "mean_elo": float(g["mean_elo"]),
                        "seed_std": float(g["seed_std"]),
                        "min_elo": float(g["min_elo"]),
                        "max_elo": float(g["max_elo"]),
                        "ci_low": ci_low_v,
                        "ci_high": ci_high_v,
                        "games": tot_g,
                        "wins": tot_w,
                        "draws": tot_d,
                        "losses": tot_l,
                        "win_rate": round((tot_w + 0.5 * tot_d) / tot_g, 4) if tot_g else 0.0,
                        "anchor_win_rate": round((aw + 0.5 * ad) / atot, 4) if atot else None,
                        "anchor_games": atot,
                        "anchor_wdl": f"{aw}-{ad}-{al}" if atot else "",
                        "avg_move_ms": round(avg_ms, 2),
                        "model_spec": str(mf.get("model_spec") or meta.get("model_spec") or ""),
                        "driver": str(mf.get("driver") or meta.get("driver") or ""),
                        "reasoning_effort": eff,
                        "billed_agent_tokens": int(led.get("billed_agent_tokens") or 0),
                        "thinking_tokens": int(led.get("thinking_tokens") or 0),
                        "output_tokens": int(led.get("output_tokens") or 0),
                        "compute_seconds": float(led.get("compute_seconds") or 0.0),
                        "container_overhead_seconds": float(led.get("container_overhead_seconds") or 0.0),
                        "session_wall_seconds": float(led.get("session_wall_seconds") or 0.0),
                        "timing_mode": str(led.get("timing_mode") or ""),
                        "anchor_id": anchor_id,
                        "anchor_elo": anchor_elo,
                        "rating_version": rating_ver,
                        "rules_version": rules_ver,
                        "tournament_id": tid,
                        "updated_at": now_iso,
                    }
                )
                # Emit standard HF .eval_results template (omit dataset.revision unless explicitly provided)
                eff_note = f", effort={eff}" if eff is not None else ""
                eval_yaml_text = _format_eval_result_yaml(
                    repo_id=repo_id,
                    task_id=task_eval_id,
                    value_str=f"{pooled_elo_v:.1f}",
                    date_str=now_iso[:10],
                    notes=(
                        f"task={task_name}, submission={pid}, scale=internal_pooled_bt_elo, "
                        f"driver={mf.get('driver') or meta.get('driver') or ''}{eff_note}, "
                        f"budget={mf.get('budget_tier') or ''}, hw={mf.get('hardware_bucket') or ''}, "
                        f"seeds={g['num_seeds']}, anchor={anchor_id}@{anchor_elo:.0f}"
                    ),
                    revision=revision,
                )
                (eval_results_dir / f"{_slug(task_name)}__{_slug(pid)}.yaml").write_text(eval_yaml_text, encoding="utf-8")
            else:
                eid = str(row["entrant_id"])
                mf = manifests_by_key.get((task_name, eid)) or {}
                led = mf.get("ledger") or meta.get("ledger") or {}
                eff = _extract_reasoning_effort(mf) if mf else None
                pr = pooled_by_id.get(eid)
                elo_v = float(pr["elo"]) if pr is not None else float(row.get("elo", 0.0))
                ci_low_v = float(pr["ci_low"]) if pr is not None else float(row.get("ci_low", elo_v))
                ci_high_v = float(pr["ci_high"]) if pr is not None else float(row.get("ci_high", elo_v))
                games_n = int(pr["games"]) if pr is not None else int(row.get("games", 0))
                wins_n = int(pr["wins"]) if pr is not None else int(row.get("wins", 0))
                draws_n = int(pr["draws"]) if pr is not None else int(row.get("draws", 0))
                losses_n = int(pr["losses"]) if pr is not None else int(row.get("losses", 0))
                aw, ad, al = anchor_h2h.get(eid, (0, 0, 0)) if eid != anchor_id else (0, 0, 0)
                atot = aw + ad + al
                leaderboard_rows.append(
                    {
                        "task": task_name,
                        "budget_tier": str(mf.get("budget_tier") or ""),
                        "hardware_bucket": str(mf.get("hardware_bucket") or ""),
                        "submission_id": eid,
                        "entrant_id": eid,
                        "is_anchor": bool(row.get("is_anchor", False)),
                        "is_noop_starter": bool(mf.get("_is_noop_starter", False)),
                        "stop_reason": str(mf.get("_stop_reason") or ""),
                        "attempt": int(mf.get("_attempt", 1)) if not row.get("is_anchor") else 0,
                        "backend_timeout_s": float(mf.get("_backend_timeout_s", 300.0)) if not row.get("is_anchor") else 0.0,
                        "metric_name": "elo",
                        "score": elo_v,
                        "higher_is_better": True,
                        "num_seeds": 1 if not row.get("is_anchor") else 0,
                        "pooled_elo": elo_v,
                        "mean_elo": elo_v,
                        "seed_std": 0.0,
                        "min_elo": elo_v,
                        "max_elo": elo_v,
                        "ci_low": ci_low_v,
                        "ci_high": ci_high_v,
                        "games": games_n,
                        "wins": wins_n,
                        "draws": draws_n,
                        "losses": losses_n,
                        "win_rate": round((wins_n + 0.5 * draws_n) / games_n, 4) if games_n else 0.0,
                        "anchor_win_rate": round((aw + 0.5 * ad) / atot, 4) if atot else None,
                        "anchor_games": atot,
                        "anchor_wdl": f"{aw}-{ad}-{al}" if atot else "",
                        "avg_move_ms": float(row.get("avg_move_ms", 0.0)),
                        "model_spec": str(mf.get("model_spec") or meta.get("model_spec") or ""),
                        "driver": str(mf.get("driver") or meta.get("driver") or ""),
                        "reasoning_effort": eff,
                        "billed_agent_tokens": int(led.get("billed_agent_tokens") or 0),
                        "thinking_tokens": int(led.get("thinking_tokens") or 0),
                        "output_tokens": int(led.get("output_tokens") or 0),
                        "compute_seconds": float(led.get("compute_seconds") or 0.0),
                        "container_overhead_seconds": float(led.get("container_overhead_seconds") or 0.0),
                        "session_wall_seconds": float(led.get("session_wall_seconds") or 0.0),
                        "timing_mode": str(led.get("timing_mode") or ""),
                        "anchor_id": anchor_id,
                        "anchor_elo": anchor_elo,
                        "rating_version": rating_ver,
                        "rules_version": rules_ver,
                        "tournament_id": tid,
                        "updated_at": now_iso,
                    }
                )

        leaderboard_rows[tournament_start:] = sorted(
            leaderboard_rows[tournament_start:], key=lambda row: row["score"], reverse=True
        )

    # 3. Write typed Parquet tables with explicit schemas (chunked row groups on matches.parquet for HF Dataset Viewer)
    pq.write_table(pa.Table.from_pylist(leaderboard_rows, schema=LEADERBOARD_SCHEMA), tables_dir / "leaderboard.parquet")
    pq.write_table(pa.Table.from_pylist(submission_rows, schema=SUBMISSIONS_SCHEMA), tables_dir / "submissions.parquet")
    pq.write_table(
        pa.Table.from_pylist(list(matches_by_id.values()), schema=MATCHES_SCHEMA),
        tables_dir / "matches.parquet",
        row_group_size=2000,
    )
    pq.write_table(pa.Table.from_pylist(trace_rows, schema=TRACES_SCHEMA), tables_dir / "traces.parquet")

    for mf in manifests_by_key.values():
        name = mf["task"]
        if name not in task_ids:
            task_ids[name] = f"{name}_{_infer_bundle_task_kind(mf)}"
    sorted_eval_task_ids = sorted(task_ids.values()) or ["chess_arena"]
    release_notes_section = f"\n{release_notes.strip()}\n" if release_notes.strip() else ""
    registered_tasks_md = ", ".join(f"`{tid}`" for tid in sorted_eval_task_ids)

    # 4. Write HF Dataset Card README.md with explicit multi-config YAML frontmatter
    has_scalar = any(tid.endswith("_scalar") for tid in sorted_eval_task_ids)
    lb_desc = (
        "ranks competitive submissions by pooled Bradley-Terry Elo. Each rated row includes a 95% bootstrap interval and per-seed summary statistics."
        + (" Scalar rows report the task’s metric, score, and whether higher values are better." if has_scalar else "")
    )
    subs_desc = (
        "contains inference settings, compute and token usage, dataset hashes, hardware details, and sanitized checkpoint manifests (`train_py` is intentionally empty in `--telemetry-only` exports)."
        if telemetry_only
        else "contains training recipes, inference settings, compute and token usage, dataset hashes, hardware details, and checkpoint manifests."
    )
    readme_text = f"""---
license: cc-by-4.0
task_categories:
  - reinforcement-learning
  - text-generation
tags:
  - benchmark
  - ml-engineering
  - agents
  - elo
  - onnx
  - joseki
configs:
  - config_name: leaderboard
    default: true
    data_files:
      - split: train
        path: tables/leaderboard.parquet
  - config_name: submissions
    data_files:
      - split: train
        path: tables/submissions.parquet
  - config_name: matches
    data_files:
      - split: train
        path: tables/matches.parquet
  - config_name: traces
    data_files:
      - split: train
        path: tables/traces.parquet
---

# Joseki Benchmark Pool (`{repo_id}`)

This dataset contains frozen ML-engineering submissions, trained ONNX checkpoints, match records, and evaluation results from Syntropy Systems, Inc., licensed under **CC-BY-4.0** (attribution to Syntropy Systems, Inc.). Joseki benchmark code: **Coming soon** — play the models live at [joseki.syntropy.systems](https://joseki.syntropy.systems).
{release_notes_section}
## Tables

- **`leaderboard`** {lb_desc}
- **`submissions`** {subs_desc}
- **`matches`** records game IDs, seeds, moves, outcomes, and timings (chunked into `2,000`-row groups for Hub Dataset Viewer compatibility; full open-source replay/referee runner coming soon).
- **`traces`** contains numeric/enum agent telemetry and token usage by submission.

Frozen submission bundles live under `artifacts/` (CLI & open-source release coming soon). Root JSON files (`native_ratings.json`, `roster.json`, `seed_receipts.json`) are downloadable repository files rather than `load_dataset` Parquet configs.

## Hugging Face Community Evals (Beta / Forward-Looking)

`eval.yaml` defines {registered_tasks_md} against the Hugging Face Community Evals schema (all tasks reference the shared `leaderboard` / `train` split; filter by the `task` column for a single arena). Note that native Hub leaderboards currently require allow-listing (beta), and API-only models do not have Hub model repositories to host `.eval_results/` templates — `eval.yaml` and `eval_results/*.yaml` are provided for forward compatibility and open-weights submissions. Pass the published dataset commit hash to `export-hf --revision` to pin scores. [Hugging Face evaluation results](https://huggingface.co/docs/hub/en/eval-results)

## Quick Load

```python
from datasets import load_dataset

lb = load_dataset("{repo_id}", "leaderboard", split="train")
matches = load_dataset("{repo_id}", "matches", split="train")
```
"""
    (out_dir / "README.md").write_text(readme_text, encoding="utf-8")

    # 5. Write HF Community Evals `eval.yaml` (omit optional evaluation_framework unless registered on Hub)
    eval_tasks_yaml = "".join(
        f"  - id: {json.dumps(tid)}\n    config: leaderboard\n    split: train\n"
        for tid in sorted_eval_task_ids
    )
    if telemetry_only:
        eval_desc = (
            "  Budgeted ML-engineering benchmark for AI agents and harnesses: multi-seed\n"
            "  sealed retraining, sanitized ONNX checkpoints, evaluation telemetry, and\n"
            + ("  paired-opening Elo arenas or scalar evaluations.\n" if has_scalar else "  paired-opening Elo arenas.\n")
        )
    else:
        eval_desc = (
            "  Budgeted ML-engineering benchmark for AI agents and harnesses: reproducible\n"
            "  train.py recipes, multi-seed sealed retraining, and paired-opening Elo arenas\n"
            "  or scalar evaluations.\n"
        )
    eval_yaml = (
        f"name: Joseki\n"
        f"description: >\n"
        f"{eval_desc}"
        f"tasks:\n"
        f"{eval_tasks_yaml}"
    )
    (out_dir / "eval.yaml").write_text(eval_yaml, encoding="utf-8")

    # 6. Write browser-ready `web/snapshot.json` + lazy per-task `web/replays/<task>.json`
    #    so static benchmark UIs (e.g. joseki.syntropy.systems) read straight from HF Hub.
    web_info = _write_web_snapshot(
        out_dir=out_dir,
        repo_id=repo_id,
        revision=revision,
        exported_at=now_iso,
        leaderboard_rows=leaderboard_rows,
        submission_rows=submission_rows,
        manifests_by_key=manifests_by_key,
        matches_by_id=matches_by_id,
        tournament_dirs=tournament_dirs,
    )

    return {
        "out_dir": str(out_dir),
        "repo_id": repo_id,
        "leaderboard_rows": len(leaderboard_rows),
        "submission_rows": len(submission_rows),
        "match_rows": len(matches_by_id),
        "trace_rows": len(trace_rows),
        "tasks": sorted(task_ids),
        "web_snapshot": web_info["snapshot_path"],
        "web_replays": web_info["replays"],
    }


def _task_title(task_name: str) -> str:
    from ..tasks import get_task

    try:
        return get_task(task_name).title
    except Exception:
        return task_name.replace("_", " ").title()


def _task_order_index(task_name: str) -> int:
    from ..tasks import list_tasks

    order = list_tasks()
    return order.index(task_name) if task_name in order else len(order)


def _select_featured_replays(
    task_matches: list[dict[str, Any]],
    rank_order: dict[str, int],
    *,
    limit: int = 36,
) -> list[dict[str, Any]]:
    """Pick up to `limit` diverse, high-signal games (top matchups, anchor battles, varied openings)."""
    if not task_matches:
        return []

    def _score_game(m: dict[str, Any]) -> tuple[int, int, int, str]:
        wp = _parent_submission_id(str(m["white_id"]))
        bp = _parent_submission_id(str(m["black_id"]))
        if wp == bp:
            return (999, 999, 0, str(m["game_id"]))
        rw = rank_order.get(wp, 50)
        rb = rank_order.get(bp, 50)
        decisive = 0 if float(m.get("score_white", 0.5)) != 0.5 else 1
        plies = int(m.get("plies") or 0)
        # Prefer top matchups, decisive games, and moderate-length non-trivial games
        len_penalty = 0 if 20 <= plies <= 140 else 1
        return (rw + rb, decisive + len_penalty, -plies, str(m["game_id"]))

    ordered = sorted(task_matches, key=_score_game)
    picked: list[dict[str, Any]] = []
    pair_counts: dict[tuple[str, str], int] = {}
    for m in ordered:
        wp = _parent_submission_id(str(m["white_id"]))
        bp = _parent_submission_id(str(m["black_id"]))
        if wp == bp:
            continue
        pair = (min(wp, bp), max(wp, bp))
        if pair_counts.get(pair, 0) >= 2:
            continue
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
        picked.append(
            {
                "game_id": m["game_id"],
                "white_id": m["white_id"],
                "black_id": m["black_id"],
                "white_parent": wp,
                "black_parent": bp,
                "result": m["result"],
                "score_white": float(m["score_white"]),
                "opening_name": m.get("opening_name") or "",
                "opening_fen": m.get("opening_fen") or "",
                "termination": m.get("termination") or "",
                "plies": int(m.get("plies") or 0),
                "moves_san": list(m.get("moves_san") or []),
                "moves_uci": list(m.get("moves_uci") or []),
                "evals": [round(float(x), 3) for x in (m.get("evals") or [])],
                "white_avg_ms": round(float(m.get("white_avg_ms") or 0.0), 2),
                "black_avg_ms": round(float(m.get("black_avg_ms") or 0.0), 2),
                "game_seed": int(m.get("game_seed") or 0),
                "replay": json.loads(m["replay_json"]) if m.get("replay_json") else None,
            }
        )
        if len(picked) >= limit:
            break
    return picked


def _write_web_snapshot(
    *,
    out_dir: Path,
    repo_id: str,
    revision: str | None,
    exported_at: str,
    leaderboard_rows: list[dict[str, Any]],
    submission_rows: list[dict[str, Any]],
    manifests_by_key: dict[tuple[str, str], dict[str, Any]],
    matches_by_id: dict[str, dict[str, Any]],
    tournament_dirs: list[Path],
) -> dict[str, Any]:
    web_dir = out_dir / "web"
    replays_dir = web_dir / "replays"
    web_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-seed Elos from tournament.json multi_seed_summary (keyed by (task, run_id)!)
    seed_elos_by_sub: dict[tuple[str, str], dict[str, float]] = {}
    tourn_meta_by_task: dict[str, dict[str, Any]] = {}
    for tdir in tournament_dirs:
        tj = tdir / "tournament.json"
        if not tj.is_file():
            continue
        state = json.loads(tj.read_text(encoding="utf-8"))
        tname = str(state.get("task") or "chess")
        tourn_meta_by_task[tname] = state
        for g in state.get("multi_seed_summary") or []:
            rid = str(g.get("run_id") or "")
            if rid:
                seed_elos_by_sub[(tname, rid)] = {str(k): float(v) for k, v in (g.get("seed_elos") or {}).items()}

    lb_by_task: dict[str, list[dict[str, Any]]] = {}
    for row in leaderboard_rows:
        tname = str(row["task"])
        sid = str(row["submission_id"])
        web_row = dict(row)
        mf = manifests_by_key.get((tname, sid)) or {}
        led = mf.get("ledger") or {}
        if led.get("input_tokens"):
            web_row["input_tokens"] = int(led.get("input_tokens") or 0)
            web_row["cached_input_tokens"] = int(led.get("cached_input_tokens") or 0)
            web_row["cache_creation_input_tokens"] = int(led.get("cache_creation_input_tokens") or 0)
            web_row["uncached_input_tokens"] = int(led.get("uncached_input_tokens") or 0)
        lb_by_task.setdefault(tname, []).append(web_row)

    subs_by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for srow in submission_rows:
        tname = str(srow["task"])
        sid = str(srow["submission_id"])
        mf = manifests_by_key.get((tname, sid)) or {}
        led = mf.get("ledger") or {}
        hw = json.loads(srow["hardware_json"]) if srow.get("hardware_json") else {}
        rhw = json.loads(srow["retrain_hardware_json"]) if srow.get("retrain_hardware_json") else {}
        ds = json.loads(srow["dataset_json"]) if srow.get("dataset_json") else {}
        seeds_summary = [
            {
                "seed": int(s["seed"]),
                "artifact": str(s.get("artifact") or ""),
                "sha256": str(s.get("sha256") or ""),
                "original_graded_sha256": str(s.get("original_graded_sha256") or s.get("sha256") or ""),
                "elapsed_s": s.get("elapsed_s"),
                "file_mb": (s.get("validation") or {}).get("file_mb"),
                "batch_ms": (s.get("validation") or {}).get("batch_ms"),
                "measured_flops": (s.get("metrics") or {}).get("measured_flops"),
                "measured_env_steps": (s.get("metrics") or {}).get("measured_env_steps"),
                "stop_limit": (s.get("metrics") or {}).get("stop_limit"),
            }
            for s in (mf.get("seeds") or [])
        ]
        subs_by_task.setdefault(tname, {})[sid] = {
            "submission_id": sid,
            "task": tname,
            "budget_tier": srow["budget_tier"],
            "hardware_bucket": srow["hardware_bucket"],
            "model_spec": srow["model_spec"],
            "model_revision": srow["model_revision"],
            "driver": srow["driver"],
            "reasoning_effort": srow["reasoning_effort"],
            "temperature": srow["temperature"],
            "input_tokens": int(led.get("input_tokens") or 0),
            "cached_input_tokens": int(led.get("cached_input_tokens") or 0),
            "cache_creation_input_tokens": int(led.get("cache_creation_input_tokens") or 0),
            "uncached_input_tokens": int(led.get("uncached_input_tokens") or 0),
            "billed_agent_tokens": srow["billed_agent_tokens"],
            "thinking_tokens": srow["thinking_tokens"],
            "output_tokens": srow["output_tokens"],
            "compute_seconds": srow["compute_seconds"],
            "container_overhead_seconds": srow["container_overhead_seconds"],
            "session_wall_seconds": srow["session_wall_seconds"],
            "timing_mode": srow["timing_mode"],
            "image": hw.get("image") or rhw.get("image") or "",
            "image_id": hw.get("image_id") or rhw.get("image_id") or "",
            "cpus_limit": hw.get("cpus_limit") or rhw.get("cpus_limit"),
            "memory_limit": hw.get("memory_limit") or rhw.get("memory_limit"),
            "device": hw.get("device") or rhw.get("device") or "",
            "dataset_sha256": ds.get("files_sha256") or {},
            "dataset_meta": ds.get("meta") or {},
            "seeds": seeds_summary,
            "seed_elos": seed_elos_by_sub.get((tname, sid), {}),
            "artifact_dir": srow["artifact_dir"],
            "is_noop_starter": bool(srow.get("is_noop_starter", False)),
            "stop_reason": str(srow.get("stop_reason") or ""),
            "attempt": int(srow.get("attempt", 1)),
            "backend_timeout_s": float(srow.get("backend_timeout_s", 300.0)),
            "train_py": srow["train_py"],
        }

    matches_by_task: dict[str, list[dict[str, Any]]] = {}
    for m in matches_by_id.values():
        matches_by_task.setdefault(str(m["task"]), []).append(m)

    all_tasks = sorted(
        set(lb_by_task) | set(subs_by_task),
        key=lambda t: (_task_order_index(t), t),
    )

    task_blocks: list[dict[str, Any]] = []
    replay_files: list[str] = []
    for tname in all_tasks:
        rows = lb_by_task.get(tname, [])
        tstate = tourn_meta_by_task.get(tname) or {}
        mode = str(tstate.get("mode") or ("scalar" if rows and rows[0].get("metric_name") != "elo" else "arena"))
        metric_name = str(rows[0]["metric_name"]) if rows else ("val_bpb" if mode == "scalar" else "elo")
        higher_is_better = bool(rows[0]["higher_is_better"]) if rows else (mode != "scalar")
        tmatches = matches_by_task.get(tname, [])

        # Build pooled crosstable (parent vs parent)
        entrant_ids = [str(r["entrant_id"]) for r in rows]
        crosstable: dict[str, dict[str, dict[str, int]]] = {
            a: {b: {"w": 0, "d": 0, "l": 0} for b in entrant_ids}
            for a in entrant_ids
        }
        for m in tmatches:
            wp = _parent_submission_id(str(m["white_id"]))
            bp = _parent_submission_id(str(m["black_id"]))
            if wp == bp or wp not in crosstable or bp not in crosstable:
                continue
            sw = float(m["score_white"])
            if sw == 1.0:
                crosstable[wp][bp]["w"] += 1
                crosstable[bp][wp]["l"] += 1
            elif sw == 0.0:
                crosstable[wp][bp]["l"] += 1
                crosstable[bp][wp]["w"] += 1
            else:
                crosstable[wp][bp]["d"] += 1
                crosstable[bp][wp]["d"] += 1

        # Write lazy replay bundle for competitive tasks
        replay_rel = ""
        if mode == "arena" and tmatches:
            rank_order = {str(r["entrant_id"]): idx for idx, r in enumerate(rows)}
            featured = _select_featured_replays(tmatches, rank_order, limit=36)
            replay_rel = f"web/replays/{_slug(tname)}.json"
            (out_dir / replay_rel).write_text(
                json.dumps(
                    {
                        "task": tname,
                        "tournament_id": str(tstate.get("tournament_id") or ""),
                        "total_games": len(tmatches),
                        "games": featured,
                    },
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            replay_files.append(replay_rel)

        task_blocks.append(
            {
                "task": tname,
                "title": _task_title(tname),
                "mode": mode,
                "metric_name": metric_name,
                "higher_is_better": higher_is_better,
                "tournament_id": str(rows[0]["tournament_id"]) if rows else str(tstate.get("tournament_id") or ""),
                "anchor_id": str(rows[0]["anchor_id"]) if rows else "",
                "anchor_elo": float(rows[0]["anchor_elo"]) if rows else 0.0,
                "rating_version": str(rows[0]["rating_version"]) if rows else "bt-v1",
                "rules_version": str(rows[0]["rules_version"]) if rows else RULES_VERSION,
                "sims": int(tstate.get("sims") or 0),
                "games_total": len(tmatches),
                "replay_file": replay_rel,
                "leaderboard": rows,
                "submissions": subs_by_task.get(tname, {}),
                "crosstable": crosstable if mode == "arena" else {},
            }
        )

    harnesses = sorted({str(s["driver"]) for s in submission_rows if s.get("driver")})
    models = sorted({str(s["model_spec"]) for s in submission_rows if s.get("model_spec")})
    total_checkpoints = sum(int(s.get("num_seeds") or 0) for s in submission_rows)

    snapshot = {
        "schema_version": 1,
        "repo_id": repo_id,
        "revision": revision or "main",
        "exported_at": exported_at,
        "summary": {
            "total_submissions": len(submission_rows),
            "total_checkpoints": total_checkpoints,
            "total_games": len(matches_by_id),
            "total_tasks": len(task_blocks),
            "harnesses": harnesses,
            "models": models,
        },
        "tasks": task_blocks,
    }
    snap_path = web_dir / "snapshot.json"
    snap_path.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
    return {"snapshot_path": str(snap_path), "replays": replay_files}


def _parent_submission_id(entrant_id: str) -> str:
    """Map `<submission>#s<seed>` back to `<submission>`, leaving anchors & single-seed IDs unchanged."""
    if "#s" in entrant_id:
        prefix, suffix = entrant_id.rsplit("#s", 1)
        if suffix.isdigit():
            return prefix
    return entrant_id


_STARTER_SHA_CACHE: dict[str, str | None] = {}


def _starter_train_sha256(task_name: str) -> str | None:
    if task_name in _STARTER_SHA_CACHE:
        return _STARTER_SHA_CACHE[task_name]
    try:
        import tempfile

        from ..tasks import get_task

        spec = get_task(task_name)
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            data_d = Path(td) / "data"
            ws.mkdir()
            data_d.mkdir()
            spec.init_workspace(ws, data_d)
            tp = ws / "train.py"
            digest = sha256_file(tp) if tp.is_file() else None
    except Exception:
        digest = None
    _STARTER_SHA_CACHE[task_name] = digest
    return digest


def _compute_anchor_h2h(
    tourn_games: list[MatchRecord],
    anchor_id: str,
) -> dict[str, tuple[int, int, int]]:
    """Compute pooled head-to-head (wins, draws, losses) of each parent submission vs `anchor_id`."""
    stats: dict[str, list[int]] = {}
    if not anchor_id:
        return {}
    for g in tourn_games:
        wp = _parent_submission_id(g.white_id)
        bp = _parent_submission_id(g.black_id)
        if wp == bp:
            continue
        if bp == anchor_id:
            rec = stats.setdefault(wp, [0, 0, 0])
            if g.score_white == 1.0:
                rec[0] += 1
            elif g.score_white == 0.0:
                rec[2] += 1
            else:
                rec[1] += 1
        elif wp == anchor_id:
            rec = stats.setdefault(bp, [0, 0, 0])
            if g.score_white == 0.0:
                rec[0] += 1
            elif g.score_white == 1.0:
                rec[2] += 1
            else:
                rec[1] += 1
    return {k: (v[0], v[1], v[2]) for k, v in stats.items()}


def _compute_pooled_ratings_from_records(
    games: list[MatchRecord],
    *,
    anchor_id: str | None = "anchor_material",
    anchor_elo: float = 1200.0,
    pooled: bool = True,
    n_bootstrap: int = 100,
) -> list[dict[str, Any]]:
    """Compute Bradley-Terry Elo ratings + seed-aware 95% bootstrap CIs from MatchRecords.

    When `pooled=True` and multi-seed IDs (`<submission>#s<seed>`) are present, pools each
    submission's seeds into one entrant, drops intra-submission seed-vs-seed matches, and
    performs a two-stage cluster bootstrap (resampling seeds with replacement, then games)
    so CIs honestly reflect both seed variance and game variance.
    """
    use_games = games
    seed_clusters: tuple[list[str], list[str]] | None = None
    if pooled and any(_parent_submission_id(g.white_id) != g.white_id or _parent_submission_id(g.black_id) != g.black_id for g in games):
        pooled_list: list[MatchRecord] = []
        w_seeds: list[str] = []
        b_seeds: list[str] = []
        for g in games:
            wp = _parent_submission_id(g.white_id)
            bp = _parent_submission_id(g.black_id)
            if wp == bp:
                continue
            pooled_list.append(
                MatchRecord(
                    **{
                        **g.to_dict(),
                        "white_id": wp,
                        "black_id": bp,
                    }
                )
            )
            w_seeds.append(g.white_id)
            b_seeds.append(g.black_id)
        use_games = pooled_list
        seed_clusters = (w_seeds, b_seeds)

    eids: list[str] = []
    for g in use_games:
        eids.extend([g.white_id, g.black_id])
    ids = list(dict.fromkeys(eids))
    eff_anchor = anchor_id if (anchor_id and anchor_id in ids) else ("anchor_random" if "anchor_random" in ids else None)
    eff_elo = anchor_elo if eff_anchor == anchor_id else 400.0
    ratings = compute_elo_ratings(
        ids,
        use_games,
        anchor_id=eff_anchor,
        anchor_elo=eff_elo,
        n_bootstrap=n_bootstrap,
        seed_clusters=seed_clusters,
    )
    return [r.to_dict() for r in ratings]


def recompute_leaderboard_from_parquet(
    dataset_dir: Path,
    *,
    task_name: str,
    anchor_id: str | None = "anchor_material",
    anchor_elo: float = 1200.0,
    pooled: bool = True,
) -> list[dict[str, Any]]:
    """Independently recompute Elo ratings and bootstrap CIs straight from `tables/matches.parquet`."""
    mp = dataset_dir / "tables" / "matches.parquet"
    tbl = pq.read_table(mp)
    games: list[MatchRecord] = []
    for row in tbl.to_pylist():
        if row["task"] != task_name:
            continue
        games.append(
            MatchRecord(
                game_id=row["game_id"],
                white_id=row["white_id"],
                black_id=row["black_id"],
                result=row["result"],
                score_white=float(row["score_white"]),
                opening_name=row["opening_name"],
                opening_fen=row["opening_fen"],
                termination=row["termination"],
                plies=int(row["plies"]),
                moves_san=list(row["moves_san"]),
                moves_uci=list(row["moves_uci"]),
                evals=[float(x) for x in row["evals"]],
                white_avg_ms=float(row["white_avg_ms"]),
                black_avg_ms=float(row["black_avg_ms"]),
                pgn=row["pgn"],
            )
        )
    return _compute_pooled_ratings_from_records(
        games,
        anchor_id=anchor_id,
        anchor_elo=anchor_elo,
        pooled=pooled,
    )


def publish_bundle(
    bundle_dir: Path,
    repo_id: str,
    *,
    path_in_repo: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> str:
    """Upload a verified submission bundle to a Hugging Face Dataset repository."""
    ok, errs = verify_bundle(bundle_dir)
    if not ok:
        raise ValueError("Bundle failed verification before publish: " + "; ".join(errs))

    from huggingface_hub import HfApi

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    hw = manifest.get("hardware_bucket") or "unknown"
    target_path = path_in_repo or f"artifacts/{manifest['task']}/{manifest['budget_tier']}-{hw}/{manifest['submission_id']}"

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=private)
    api.upload_folder(
        folder_path=str(bundle_dir),
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo=target_path,
        commit_message=f"Add Joseki bundle {manifest['task']}/{manifest['submission_id']}",
    )
    return f"https://huggingface.co/datasets/{repo_id}/tree/main/{target_path}"


def publish_hf_dataset(
    dataset_dir: Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    commit_message: str = "Update Joseki benchmark dataset & leaderboard",
    create_pr: bool = False,
    commit_description: str | None = None,
) -> str:
    """Atomically upload an exported HF dataset folder (Parquet tables + artifacts + cards) in one commit or PR."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=private)
    info = api.upload_folder(
        folder_path=str(dataset_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
        commit_description=commit_description,
        create_pr=create_pr,
    )
    pr_url = getattr(info, "pr_url", None)
    if create_pr and pr_url:
        return str(pr_url)
    return str(getattr(info, "commit_url", f"https://huggingface.co/datasets/{repo_id}"))


def pull_pool(
    repo_id: str,
    dest_dir: Path,
    *,
    task: str | None = None,
    budget_tier: str | None = None,
    token: str | None = None,
) -> tuple[Path, list[Path], list[str]]:
    """Download frozen submission bundles + match tables from a Hugging Face Dataset repo and verify checksums."""
    from huggingface_hub import snapshot_download

    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    if task and budget_tier:
        patterns = [f"artifacts/{task}/{budget_tier}*/**", f"{task}/{budget_tier}/**", "tables/matches.parquet"]
    elif task:
        patterns = [f"artifacts/{task}/**", f"{task}/**", "tables/matches.parquet"]
    else:
        patterns = None

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest_dir),
        allow_patterns=patterns,
        token=token,
    )

    valid_bundles: list[Path] = []
    warnings: list[str] = []
    for mp in sorted(dest_dir.rglob("manifest.json")):
        bdir = mp.parent
        ok, errs = verify_bundle(bdir)
        if ok:
            valid_bundles.append(bdir)
        else:
            warnings.append(f"{bdir.name}: {'; '.join(errs)}")
    return dest_dir, valid_bundles, warnings
