"""Check Joseki reference bytes and reconstruct the source identified by each published run."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from joseki.config import compute_joseki_code_sha256, compute_tree_sha256

ROOT = Path(__file__).resolve().parent
PROVENANCE = ROOT / "provenance"
SOURCES = json.loads((PROVENANCE / "sources.json").read_text(encoding="utf-8"))
RUNS = json.loads((PROVENANCE / "runs.json").read_text(encoding="utf-8"))["runs"]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_file(path: Path, expected_sha256: str) -> None:
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    check(actual == expected_sha256, f"SHA-256 mismatch for {path} (got {actual}, expected {expected_sha256})")


def combined_digest(root: Path) -> str:
    """Apply the same package and Docker digest as joseki.config, at a different root."""
    package = compute_tree_sha256(root / "joseki", suffixes=(".py", ".ts", ".json", ".md", ".toml"))
    docker = compute_tree_sha256(root / "docker")
    return hashlib.sha256(f"{package}\0docker\0{docker}".encode("ascii")).hexdigest()


def reconstruct(label: str, destination: Path) -> None:
    """Write only the 57 files included in the run's Joseki code digest, in an unused directory."""
    version = SOURCES["versions"][label]
    paths = SOURCES["engine_files"]
    check(set(version["overrides"]) <= set(paths), f"Unknown overrides for {label}")
    destination.mkdir(parents=True, exist_ok=False)
    for name in paths:
        rel = Path(name)
        check(rel.parts[0] in {"joseki", "docker"} and ".." not in rel.parts, f"Unexpected path {name}")
        src = ROOT / rel
        override = version["overrides"].get(name)
        if override:
            src = PROVENANCE / "variants" / f"{name}.{override[:12]}.txt"
            check_file(src, override)
        check(not src.is_symlink() and src.resolve().is_relative_to(ROOT), f"Unexpected file {name}")
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(src.read_bytes())
    check(combined_digest(destination) == version["sha256"], f"Historical source mismatch for {label}")


def verify_sources() -> None:
    reference = compute_joseki_code_sha256()
    check(
        reference == SOURCES["reference_sha256"],
        f"Reference source mismatch ({reference}). Check the December results from a clean checkout "
        "of benchmark-2026-12-12-gemma or the corresponding release ZIP.",
    )
    counts = Counter(row[1] for row in RUNS.values())
    versions = SOURCES["versions"]
    check(set(counts) == set(versions), "Source list and receipt index disagree")
    with tempfile.TemporaryDirectory() as tmp:
        for label, version in versions.items():
            check(version["sha256"].startswith(label) and counts[label] == version["runs"], f"Bad entry for {label}")
            reconstruct(label, Path(tmp) / label)
    print(f"Reference {reference}")
    print(f"Verified {len(versions)} historical source trees for {len(RUNS)} indexed runs.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", help="12-character source ID from provenance/sources.json or a submission ID")
    parser.add_argument("--out", type=Path, help="New directory for the reconstructed joseki/ and docker/ trees")
    args = parser.parse_args()
    if bool(args.extract) != bool(args.out):
        parser.error("Use --extract and --out together")
    verify_sources()
    if args.extract:
        key = RUNS[args.extract][1] if args.extract in RUNS else args.extract
        if key not in SOURCES["versions"]:
            parser.error("Unknown source or submission ID")
        reconstruct(key, args.out)
        print(f"Extracted {key} to {args.out}")


if __name__ == "__main__":
    main()
