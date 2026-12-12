"""Minimal HarnessAdapter protocol — adding a harness only wires the 3 actions (edit, test, submit)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class HarnessLaunchSpec:
    command: str
    env: dict[str, str] = field(default_factory=dict)
    workdir: str = "/workspace"


CONTINUATION_PROMPT = "Not submitted yet. Continue: edit train.py, call test, or call submit."


def check_stop_shell_cmd() -> str:
    """Uniform proxy state check shared by all harnesses so submission opportunity is identical."""
    return (
        "python3 -c 'import json,os,urllib.request; "
        "req=urllib.request.Request(os.environ[\"OPENAI_BASE_URL\"].rstrip(\"/\")+\"/joseki/state\", "
        "headers={\"Authorization\":\"Bearer \"+os.environ[\"OPENAI_API_KEY\"]}); "
        "st=json.loads(urllib.request.urlopen(req,timeout=10).read()); "
        "raise SystemExit(0 if st.get(\"should_stop\") else 1)'"
    )


class HarnessAdapter(ABC):
    name: str
    default_image: str = "joseki-harnesses"

    @abstractmethod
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
        """Prepare golden-path plugin/config files in runtime_dir and return the launch command."""
        ...
