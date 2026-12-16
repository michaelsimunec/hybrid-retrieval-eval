"""The one place a model is called: the Claude Code CLI with every tool turned off.

Anything that needs a model takes a `Model` (a function from prompt to text), so tests and the demo pass in a
stand-in and nothing here is reached without a signed-in `claude` on the path.
"""

from __future__ import annotations

import json
import re
import subprocess
from typing import Callable

Model = Callable[[str], str]
MAX_REPLY_CHARS = 20_000


class ModelError(RuntimeError):
    """The model could not be reached, or its answer could not be read."""


def ask_model(prompt: str, model: str = "sonnet", timeout: float = 600) -> str:
    """One call to `claude -p` with tools off. The answer is cut to a size cap."""
    try:
        out = subprocess.run(["claude", "-p", prompt, "--model", model, "--tools", ""],
                             capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        raise ModelError(f"claude -p could not run: {e}") from e
    if out.returncode != 0:
        raise ModelError(f"claude -p failed: {(out.stderr or out.stdout).strip()[:300]}")
    return out.stdout.strip()[:MAX_REPLY_CHARS]


def parse_json_object(text: str) -> dict:
    """The first JSON object in a model answer. Raises ModelError when there is none."""
    match = re.search(r"\{.*\}", text[:MAX_REPLY_CHARS], re.S)
    if not match:
        raise ModelError("no JSON object in the answer")
    try:
        data = json.loads(match.group(0))
    except ValueError as e:
        raise ModelError(f"unreadable JSON: {e}") from e
    if not isinstance(data, dict):
        raise ModelError("the answer is not a JSON object")
    return data
