"""Run explicitly from benchmark-2026-12-12-gemma to check the historical engine bytes."""

import subprocess
import sys

from verify_sources import RUNS, SOURCES, reconstruct, verify_sources


def test_all_historical_trees_use_their_own_digest_function(tmp_path):
    verify_sources()
    assert len(SOURCES["versions"]) == 11 and len(RUNS) == 243
    assert SOURCES["reference_sha256"] not in {v["sha256"] for v in SOURCES["versions"].values()}
    for label, version in SOURCES["versions"].items():
        dst = tmp_path / label
        reconstruct(label, dst)
        program = "from joseki.config import compute_joseki_code_sha256 as digest; print(digest())"
        own_hash = subprocess.check_output([sys.executable, "-B", "-S", "-c", program], text=True, cwd=dst).strip()
        assert own_hash == version["sha256"]
