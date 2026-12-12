"""Golden-path `pi` harness adapter (only wires edit/read on train.py + test + submit)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from ..base import CONTINUATION_PROMPT, HarnessAdapter, HarnessLaunchSpec, check_stop_shell_cmd


class PiHarness(HarnessAdapter):
    name = "pi"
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
        home_dir = runtime_dir / "home"
        pi_agent_dir = home_dir / ".pi" / "agent"
        pi_agent_dir.mkdir(parents=True, exist_ok=True)
        display_max_tok = int(turn_max_tokens) if (turn_max_tokens and turn_max_tokens > 0) else min(int(context_window), 65536)

        models_cfg = {
            "providers": {
                "joseki": {
                    "baseUrl": base_url,
                    "api": "openai-completions",
                    "apiKey": "OPENAI_API_KEY",
                    "models": [
                        {
                            "id": model_alias,
                            "name": model_alias,
                            "reasoning": False,
                            "input": ["text"],
                            "contextWindow": int(context_window),
                            "maxTokens": display_max_tok,
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        }
                    ],
                }
            }
        }
        (pi_agent_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")

        ext_src = Path(__file__).resolve().parent / "extension.ts"
        ext_dst = runtime_dir / "pi_extension.ts"
        ext_dst.write_text(ext_src.read_text(encoding="utf-8"), encoding="utf-8")

        prompt_file = runtime_dir / "prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")

        rt_mount = "/opt/joseki_runtime" if workspace_mount == "/workspace" else str(runtime_dir)
        # Persistent session file outside /workspace so crash/power-flicker --resume continues seamlessly.
        session_path = (
            f"{session_mount.rstrip('/')}/pi_session.jsonl"
            if session_mount
            else f"{rt_mount}/pi_session.jsonl"
        )
        base_flags = (
            f"pi --provider joseki --model {shlex.quote(model_alias)} "
            f"--session {shlex.quote(session_path)} --no-extensions -e {shlex.quote(rt_mount + '/pi_extension.ts')} "
            "--tools read,edit,write,test,submit --no-skills --no-context-files --no-prompt-templates --no-themes --offline"
        )
        check_stop = check_stop_shell_cmd()
        has_existing = bool(
            resume
            and session_dir is not None
            and (session_dir / "pi_session.jsonl").is_file()
            and (session_dir / "pi_session.jsonl").stat().st_size > 0
        )
        if has_existing:
            cmd = (
                f"while ! {check_stop}; do "
                f"{base_flags} -p {shlex.quote(CONTINUATION_PROMPT)}; "
                "done"
            )
        else:
            cmd = (
                f"{base_flags} -p {shlex.quote(prompt)}; "
                f"while ! {check_stop}; do "
                f"{base_flags} -p {shlex.quote(CONTINUATION_PROMPT)}; "
                "done"
            )
        return HarnessLaunchSpec(
            command=cmd,
            env={
                "HOME": f"{rt_mount}/home",
                "PI_CODING_AGENT_DIR": f"{rt_mount}/home/.pi/agent",
                "PI_OFFLINE": "1",
                "OPENAI_BASE_URL": base_url,
                "OPENAI_API_KEY": api_key,
            },
            workdir=workspace_mount,
        )
