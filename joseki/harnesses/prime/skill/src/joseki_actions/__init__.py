"""Golden-path prime-agent skill exposing Joseki's `test` and `submit` actions."""

from __future__ import annotations

import json
import os
import urllib.request


async def run(action: str = "test", seed: int = 0) -> str:
    """Execute Joseki action ('test' or 'submit') against the host MeteringProxy."""
    base = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
    key = os.environ.get("OPENAI_API_KEY", "")
    if action not in ("test", "submit"):
        raise ValueError("action must be 'test' or 'submit'")
    payload = json.dumps({"seed": int(seed)} if action == "test" else {}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/joseki/{action}",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("output") or data.get("message") or json.dumps(data))
