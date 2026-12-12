"""Golden-path `prime-agent` harness adapter."""

from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path

from ..base import CONTINUATION_PROMPT, HarnessAdapter, HarnessLaunchSpec, check_stop_shell_cmd


class PrimeHarness(HarnessAdapter):
    name = "prime-agent"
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
        prime_dir = home_dir / ".prime" / "agent"
        prime_dir.mkdir(parents=True, exist_ok=True)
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
                            "contextWindow": int(context_window),
                            "maxTokens": display_max_tok,
                        }
                    ],
                }
            }
        }
        (prime_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")

        skill_src = Path(__file__).resolve().parent / "skill"
        skill_dst = runtime_dir / "prime_skill"
        if skill_dst.exists():
            shutil.rmtree(skill_dst)
        shutil.copytree(skill_src, skill_dst)

        prime_prompt = (
            prompt
            + "\nIn the Python REPL: call `await joseki_actions(action='test')` to run `test`, "
            "and `await joseki_actions(action='submit')` to run `submit`."
        )
        rt_mount = "/opt/joseki_runtime" if workspace_mount == "/workspace" else str(runtime_dir)
        sess_mount_dir = session_mount.rstrip("/") if session_mount else f"{rt_mount}/prime_sessions"
        base_flags = (
            f"prime-agent --provider joseki --model {shlex.quote(model_alias)} "
            f"--session-dir {shlex.quote(sess_mount_dir)} --no-skills --no-context-files --no-prompt-templates --no-themes --offline "
            "--skill /usr/local/share/prime-agent/skills/edit "
            f"--skill {shlex.quote(rt_mount + '/prime_skill')}"
        )
        check_stop = check_stop_shell_cmd()
        has_existing = bool(
            resume
            and session_dir is not None
            and any(session_dir.glob("*.jsonl"))
        )
        if has_existing:
            cmd = (
                f"ln -sfn /opt/prime-home/.prime/agent/kernel-venv {shlex.quote(rt_mount + '/home/.prime/agent/kernel-venv')} && "
                f"while ! {check_stop}; do "
                f"{base_flags} -c -p {shlex.quote(CONTINUATION_PROMPT)}; "
                "done"
            )
        else:
            cmd = (
                f"ln -sfn /opt/prime-home/.prime/agent/kernel-venv {shlex.quote(rt_mount + '/home/.prime/agent/kernel-venv')} && "
                f"{base_flags} -p {shlex.quote(prime_prompt)}; "
                f"while ! {check_stop}; do "
                f"{base_flags} -c -p {shlex.quote(CONTINUATION_PROMPT)}; "
                "done"
            )
        return HarnessLaunchSpec(
            command=cmd,
            env={
                "HOME": f"{rt_mount}/home",
                "OPENAI_BASE_URL": base_url,
                "OPENAI_API_KEY": api_key,
                "DO_NOT_TRACK": "1",
                "UV_OFFLINE": "1",
                "PYTHONPATH": f"{rt_mount}/prime_skill/src",
            },
            workdir=workspace_mount,
        )
