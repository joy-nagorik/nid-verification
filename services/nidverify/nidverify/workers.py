"""Runs an engine worker: one process in the engine's own environment, one JSON request in, one JSON answer out.

The worker loads its model, does everything the request asks, and exits, which frees the model's memory.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from typing import Any

from .config import ENGINES_DIR, worker_python

log = logging.getLogger(__name__)

TIMEOUT_SECONDS = int(os.getenv("NIDVERIFY_WORKER_TIMEOUT", "3300"))


class WorkerError(Exception):
    """A worker failed. input_error: it rejected the input, rather than breaking."""

    def __init__(self, message: str, input_error: bool = False) -> None:
        super().__init__(message)
        self.input_error = input_error


def call(
    folder: str,
    request: dict[str, Any],
    name: str,
    timeout: int | None = None,
    env: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Sends the request to the worker in services/<folder> and returns its answer. env: added to its environment."""
    python = worker_python(folder)
    if not python.exists():
        raise WorkerError(f"{name} is not installed: run 'uv sync' in services/{folder}.")

    environment = {**os.environ, **dict(env), "PYTHONUNBUFFERED": "1"}
    try:
        done = subprocess.run(
            [str(python), "-m", "app.cli"],
            cwd=ENGINES_DIR / folder,
            input=json.dumps(request).encode(),
            capture_output=True,
            timeout=timeout or TIMEOUT_SECONDS,
            env=environment,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise WorkerError(f"{name} did not finish within {error.timeout:.0f} s.") from error
    except OSError as error:
        raise WorkerError(f"{name} could not be started: {error}") from error

    # The worker's log, for the API's log.
    for line in done.stderr.decode(errors="replace").splitlines()[-20:]:
        log.debug("[%s] %s", folder, line)

    try:
        answer = json.loads(done.stdout.decode() or "null")
    except (UnicodeDecodeError, json.JSONDecodeError):
        answer = None

    if done.returncode != 0:
        detail = answer.get("error") if isinstance(answer, dict) else None
        if detail is None:
            tail = done.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["no output"]
            detail = f"exit code {done.returncode}: {tail[0][:300]}"
        raise WorkerError(f"{name} failed: {detail}" if done.returncode != 2 else detail, done.returncode == 2)
    if not isinstance(answer, dict):
        raise WorkerError(f"{name} sent an unreadable answer.")
    return answer
