"""Single configuration loader and deterministic provenance hashing for Joseki v0.3.0."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ComputeBudget:
    flops: int
    env_steps: int

    def to_dict(self) -> dict[str, int]:
        return {"flops": int(self.flops), "env_steps": int(self.env_steps)}


@dataclass(frozen=True)
class GameConfig:
    name: str
    compute_budget: ComputeBudget
    train_budget: ComputeBudget
    seeds: tuple[int, ...] = (201, 202, 203)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "compute_budget": self.compute_budget.to_dict(),
            "train_budget": self.train_budget.to_dict(),
            "seeds": list(self.seeds),
        }


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model_spec: str
    base_url: str | None = None
    api_key: str | None = None
    temp: float | None = None
    context_window: int = 131072
    turn_max_tokens: int | None = None
    paranoid: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("api_key", None)
        return d


@dataclass(frozen=True)
class JosekiConfig:
    version: str
    max_no_edit_turns: int
    games: dict[str, GameConfig]
    models: dict[str, ModelConfig]
    max_turns: int = 250
    max_billed_tokens: int = 0
    max_wall_seconds: float = 3600.0
    max_submit_attempts: int = 8
    config_path: Path | None = None

    def get_game(self, name: str) -> GameConfig:
        if name not in self.games:
            raise KeyError(f"Unknown game {name!r} in config. Available: {sorted(self.games)}")
        return self.games[name]

    def get_model(self, name_or_spec: str) -> ModelConfig:
        if name_or_spec in self.models:
            return self.models[name_or_spec]
        if ":" in name_or_spec:
            return ModelConfig(name=name_or_spec, model_spec=name_or_spec)
        raise KeyError(f"Unknown model {name_or_spec!r} in config. Available: {sorted(self.models)}")

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "max_no_edit_turns": self.max_no_edit_turns,
            "games": {k: v.to_dict() for k, v in self.games.items()},
            "models": {k: v.to_dict() for k, v in self.models.items()},
        }


def load_config(path: Path | None = None) -> JosekiConfig:
    """Load joseki.config.json from explicit path, CWD, or package root."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    else:
        candidates.append(Path.cwd() / "joseki.config.json")
        candidates.append(Path(__file__).resolve().parent.parent / "joseki.config.json")

    cfg_path = next((p for p in candidates if p.is_file()), None)
    if cfg_path is None:
        raise FileNotFoundError("Could not find joseki.config.json")

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    games: dict[str, GameConfig] = {}
    for gname, gdata in (raw.get("games") or {}).items():
        cb = gdata["compute_budget"]
        tb = gdata["train_budget"]
        games[gname] = GameConfig(
            name=gname,
            compute_budget=ComputeBudget(flops=int(cb["flops"]), env_steps=int(cb["env_steps"])),
            train_budget=ComputeBudget(flops=int(tb["flops"]), env_steps=int(tb["env_steps"])),
            seeds=tuple(int(s) for s in (gdata.get("seeds") or [201, 202, 203])),
        )

    models: dict[str, ModelConfig] = {}
    for mname, mdata in (raw.get("models") or {}).items():
        models[mname] = ModelConfig(
            name=mname,
            model_spec=str(mdata["model_spec"]),
            base_url=mdata.get("base_url"),
            api_key=mdata.get("api_key"),
            temp=float(mdata["temp"]) if mdata.get("temp") is not None else None,
            context_window=int(mdata.get("context_window") or 131072),
            turn_max_tokens=int(mdata["turn_max_tokens"]) if mdata.get("turn_max_tokens") is not None else None,
            paranoid=bool(mdata.get("paranoid", False)),
            extra_body=dict(mdata.get("extra_body") or {}),
        )

    return JosekiConfig(
        version=str(raw.get("version") or "0.3.0"),
        max_no_edit_turns=max(1, int(raw.get("max_no_edit_turns") or 20)),
        max_turns=max(0, int(raw.get("max_turns") if raw.get("max_turns") is not None else 250)),
        max_billed_tokens=max(0, int(raw.get("max_billed_tokens") if raw.get("max_billed_tokens") is not None else 0)),
        max_wall_seconds=max(0.0, float(raw.get("max_wall_seconds") if raw.get("max_wall_seconds") is not None else 3600.0)),
        max_submit_attempts=max(0, int(raw.get("max_submit_attempts") if raw.get("max_submit_attempts") is not None else 8)),
        games=games,
        models=models,
        config_path=cfg_path.resolve(),
    )


def compute_tree_sha256(root: Path, *, suffixes: tuple[str, ...] | None = None) -> str:
    """Deterministic SHA-256 over relative pathnames + file contents."""
    root = root.resolve()
    h = hashlib.sha256()
    paths: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in ("__pycache__", ".git", ".pytest_cache", ".joseki_session") for part in p.parts):
            continue
        if suffixes is not None and p.suffix not in suffixes:
            continue
        paths.append(p)
    for p in paths:
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def compute_git_commit() -> str | None:
    """Return short git HEAD commit (with '-dirty' suffix if modified), or None outside git."""
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not sha:
            return None
        dirty = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--", "joseki", "docker", "joseki.config.json"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return None


def compute_joseki_code_sha256() -> str:
    """Deterministic SHA-256 of the Joseki package source code and Docker sandbox definitions."""
    pkg_root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(compute_tree_sha256(pkg_root, suffixes=(".py", ".ts", ".json", ".md", ".toml")).encode("ascii"))
    docker_dir = pkg_root.parent / "docker"
    if docker_dir.is_dir():
        h.update(b"\x00docker\x00")
        h.update(compute_tree_sha256(docker_dir).encode("ascii"))
    return h.hexdigest()


def compute_base_state_sha256(workspace: Path, env_dir: Path | None = None) -> str:
    """Deterministic SHA-256 of the initial workspace and read-only environment state."""
    h = hashlib.sha256()
    h.update(b"workspace\x00")
    h.update(compute_tree_sha256(workspace).encode("ascii"))
    if env_dir is not None and env_dir.is_dir():
        h.update(b"\x00env\x00")
        h.update(compute_tree_sha256(env_dir).encode("ascii"))
    return h.hexdigest()
