"""Minimal workspace verification helpers (SHA-256, syntax check, immutable check, starter check)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from .execution import Execution


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_immutable_files(workspace: Path) -> tuple[bool, list[str]]:
    """Verify legacy immutable file manifest if present (v0.3.0 mounts env read-only)."""
    hp = workspace / ".immutable_hashes.json"
    if workspace.name == "workspace" or workspace.name.startswith("seed_"):
        sealed = workspace.parent / "immutable_hashes.json"
        if sealed.is_file():
            hp = sealed
    if hp.is_symlink():
        return False, ["Invalid immutable file manifest"]
    if not hp.is_file():
        return True, []
    try:
        expected = json.loads(hp.read_text(encoding="utf-8"))
        if not isinstance(expected, dict):
            raise ValueError
    except (ValueError, OSError):
        return False, ["Invalid immutable file manifest"]
    errors: list[str] = []
    root = workspace.resolve()
    for rel, exp_hash in expected.items():
        p = root / rel
        if Path(rel).is_absolute() or ".." in Path(rel).parts or p.resolve() != p:
            errors.append(f"Invalid immutable file path: {rel}")
        elif not p.is_file():
            errors.append(f"Immutable file deleted: {rel}")
        elif sha256_file(p) != exp_hash:
            errors.append(f"Immutable file tampered with: {rel}")
    return len(errors) == 0, errors


def read_git_history(workspace: Path, limit: int = 40, *, execution: Execution = Execution()) -> list[dict[str, str]]:
    """Read recent git commits if workspace is a git repo."""
    if not (workspace / ".git").exists():
        return []
    proc = execution.run(
        workspace,
        ["git", "--no-pager", "log", "--no-show-signature", f"-n{limit}", "--pretty=format:%h\t%s"],
        timeout=15,
    )
    if proc.returncode != 0:
        return []
    out = []
    for line in proc.stdout.splitlines():
        if "\t" in line:
            sha, msg = line.split("\t", 1)
            out.append({"sha": sha, "message": msg})
    return out


def is_unchanged_starter(workspace: Path) -> bool:
    """Return True if workspace/train.py is byte-identical to the initial starter recipe."""
    ws = workspace / "workspace" if (workspace / "workspace").is_dir() else workspace
    train_py = ws / "train.py"
    if not train_py.is_file() or train_py.is_symlink():
        return False
    train_sha = sha256_file(train_py)
    starter_marker = ws / ".starter_train_sha256"
    if starter_marker.is_file() and not starter_marker.is_symlink():
        if train_sha == starter_marker.read_text(encoding="utf-8").strip():
            return True
    from ..env_factory import STARTER_TRAIN_PY

    return train_sha == hashlib.sha256(STARTER_TRAIN_PY.encode("utf-8")).hexdigest()


def has_valid_python_syntax(train_py: Path) -> bool:
    """Return True if train_py exists and parses cleanly as Python."""
    if not train_py.is_file() or train_py.is_symlink():
        return False
    try:
        ast.parse(train_py.read_text(encoding="utf-8"))
        return True
    except (SyntaxError, UnicodeDecodeError, OSError):
        return False
