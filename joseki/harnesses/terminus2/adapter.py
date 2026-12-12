"""Golden-path Harbor `terminus-2` harness adapter exposing joseki-test and joseki-submit CLI actions."""

from __future__ import annotations

import shlex
from pathlib import Path

from ..base import CONTINUATION_PROMPT, HarnessAdapter, HarnessLaunchSpec, check_stop_shell_cmd

_ACTION_SCRIPT = '''#!/usr/bin/env python3
import json, os, sys, urllib.request
action = "{action}"
base = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
key = os.environ.get("OPENAI_API_KEY", "")
seed = int(sys.argv[1]) if action == "test" and len(sys.argv) > 1 else 0
body = json.dumps({{"seed": seed}} if action == "test" else {{}}).encode("utf-8")
req = urllib.request.Request(
    f"{{base}}/joseki/{{action}}",
    data=body,
    headers={{"Content-Type": "application/json", "Authorization": f"Bearer {{key}}"}},
    method="POST",
)
with urllib.request.urlopen(req, timeout=3600) as resp:
    data = json.loads(resp.read().decode("utf-8"))
print(data.get("output") or data.get("message") or json.dumps(data))
ok = data.get("ok") if action == "test" else data.get("passed")
raise SystemExit(0 if ok else 1)
'''


class Terminus2Harness(HarnessAdapter):
    name = "terminus-2"
    default_image = "joseki-agent"

    def prepare(
        self,
        *,
        runtime_dir: Path,
        workspace_mount: str,
        model_alias: str,
        base_url: str,
        api_key: str,
        context_window: int,
        turn_max_tokens: int | None,
        prompt: str,
        session_dir: Path | None = None,
        session_mount: str | None = None,
        resume: bool = False,
    ) -> HarnessLaunchSpec:
        bin_dir = runtime_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        for act, fname in (("test", "joseki-test"), ("submit", "joseki-submit")):
            p = bin_dir / fname
            p.write_text(_ACTION_SCRIPT.format(action=act), encoding="utf-8")
            p.chmod(0o755)
        display_max_tok = int(turn_max_tokens) if (turn_max_tokens and turn_max_tokens > 0) else min(int(context_window), 65536)

        rt_mount = "/opt/joseki_runtime" if workspace_mount == "/workspace" else str(runtime_dir)
        prompt_file = runtime_dir / "prompt.txt"
        prompt_file.write_text(
            prompt + "\nCLI commands available: `joseki-test` (runs test) and `joseki-submit` (submits train.py).",
            encoding="utf-8",
        )
        cont_file = runtime_dir / "continue_prompt.txt"
        cont_file.write_text(
            CONTINUATION_PROMPT
            + " CLI commands available: `joseki-test` (runs test) and `joseki-submit` (submits train.py).",
            encoding="utf-8",
        )
        base_cmd = (
            f"joseki-terminus2 --model {shlex.quote(model_alias)} "
            f"--context-window {int(context_window)} "
            f"--turn-max-tokens {display_max_tok} "
            f"--workspace {shlex.quote(workspace_mount)}"
        )
        check_stop = check_stop_shell_cmd()
        if resume:
            cmd = (
                f"while ! {check_stop}; do "
                f"{base_cmd} --prompt-file {shlex.quote(rt_mount + '/continue_prompt.txt')}; "
                "done"
            )
        else:
            cmd = (
                f"{base_cmd} --prompt-file {shlex.quote(rt_mount + '/prompt.txt')}; "
                f"while ! {check_stop}; do "
                f"{base_cmd} --prompt-file {shlex.quote(rt_mount + '/continue_prompt.txt')}; "
                "done"
            )
        return HarnessLaunchSpec(
            command=cmd,
            env={
                "OPENAI_BASE_URL": base_url,
                "OPENAI_API_KEY": api_key,
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "PATH": f"{rt_mount}/bin:/usr/local/bin:/usr/bin:/bin",
            },
            workdir=workspace_mount,
        )
