#!/opt/harbor/bin/python
"""Container-local launcher for Harbor's official Terminus-2 tmux agent.

Runs `harbor.agents.terminus_2.terminus_2.Terminus2` directly against a local
`tmux` session in the current container workspace, routing all LLM calls to
`OPENAI_BASE_URL` / `OPENAI_API_KEY` (Joseki's metered OpenAI proxy).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Prevent LiteLLM from attempting any outbound cost-map fetch inside --network=none containers.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.agents.terminus_2.terminus_2 import Terminus2  # noqa: E402
from harbor.environments.base import ExecResult  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.trial.paths import EnvironmentPaths  # noqa: E402


class LocalTmuxEnvironment:
    """Minimal Harbor BaseEnvironment shim executing locally inside the sandbox container."""

    def __init__(self, workspace: Path, logs_dir: Path) -> None:
        self.workspace = workspace.resolve()
        self.logs_dir = logs_dir.resolve()
        self.session_id = "joseki-local"
        self.default_user = None

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,  # noqa: ARG002
    ) -> ExecResult:
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        proc = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-c",
            command,
            cwd=cwd or str(self.workspace),
            env=run_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            rc = proc.returncode if proc.returncode is not None else 0
            return ExecResult(
                stdout=out_b.decode("utf-8", errors="replace"),
                stderr=err_b.decode("utf-8", errors="replace"),
                return_code=rc,
            )
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            return ExecResult(stdout="", stderr=f"Command timed out after {timeout_sec}s", return_code=124)

    async def is_dir(self, path: str) -> bool:
        return Path(path).is_dir()

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, dst)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, dst)


async def _run(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    os.chdir(workspace)
    if args.prompt_file:
        instruction = Path(args.prompt_file).read_text(encoding="utf-8")
    elif args.prompt:
        instruction = " ".join(args.prompt)
    else:
        raise SystemExit("Either --prompt-file or a prompt string is required")

    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    api_key = os.environ.get("OPENAI_API_KEY", "local").strip()
    if not base_url:
        raise SystemExit("OPENAI_BASE_URL must be set")

    model_name = args.model if "/" in args.model else f"openai/{args.model}"
    logs_dir = Path(tempfile.mkdtemp(prefix="joseki-terminus2-"))
    tmux_dir = logs_dir / "tmux"
    tmux_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMUX_TMPDIR"] = str(tmux_dir)
    EnvironmentPaths.agent_dir = logs_dir

    env = LocalTmuxEnvironment(workspace=workspace, logs_dir=logs_dir)
    extra_env = {
        "PATH": os.environ.get("PATH", "/opt/joseki/.venv/bin:/usr/local/bin:/usr/bin:/bin"),
        "JOSEKI_DEVICE": os.environ.get("JOSEKI_DEVICE", "cpu"),
        "PYTHONUNBUFFERED": "1",
        "TMUX_TMPDIR": str(tmux_dir),
    }
    agent = Terminus2(
        logs_dir=logs_dir,
        model_name=model_name,
        api_base=base_url,
        parser_name=args.parser,
        max_turns=args.max_turns,
        record_terminal_session=False,
        suppress_max_turns_warning=True,
        model_info={
            "max_input_tokens": int(args.context_window),
            "max_output_tokens": int(args.turn_max_tokens),
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        },
        llm_kwargs={"api_key": api_key, "num_retries": 0},
        llm_call_kwargs={"num_retries": 0},
        extra_env=extra_env,
    )

    context = AgentContext()
    try:
        await agent.setup(env)  # type: ignore[arg-type]
        await agent.run(instruction, env, context)  # type: ignore[arg-type]
        return 0
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        low = msg.lower()
        if any(
            tok in low
            for tok in (
                "budget_exhausted",
                "rollout_complete",
                "submission passed",
                "rollout limit reached",
                "max_no_edit_turns",
                "max_turns",
                "max_billed_tokens",
                "max_wall_seconds",
                "max_submit_attempts",
            )
        ):
            print(f"[joseki-terminus2] stopped cleanly on proxy termination: {msg}", flush=True)
            return 0
        print(f"[joseki-terminus2] error: {exc!r}", file=sys.stderr, flush=True)
        return 1
    finally:
        if getattr(agent, "_session", None) is not None:
            try:
                await agent._session.stop()
            except Exception:  # noqa: BLE001
                pass
        try:
            proc = await asyncio.create_subprocess_exec(
                "tmux", "kill-server", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
            )
            await asyncio.wait_for(proc.wait(), timeout=5)
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(logs_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Harbor Terminus-2 locally inside a Joseki container")
    ap.add_argument("--model", required=True, help="OpenAI-compatible model ID served by Joseki proxy")
    ap.add_argument("--prompt-file", default=None, help="Path to prompt file")
    ap.add_argument("--workspace", default="/workspace", help="Workspace directory")
    ap.add_argument("--max-turns", type=int, default=None, help="Optional max Terminus-2 episodes")
    ap.add_argument("--context-window", type=int, default=131072, help="Model max input context window")
    ap.add_argument("--turn-max-tokens", type=int, default=16384, help="Model max output tokens per turn")
    ap.add_argument("--parser", choices=["json", "xml"], default="json")
    ap.add_argument("prompt", nargs="*", help="Prompt text if --prompt-file is omitted")
    args = ap.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
