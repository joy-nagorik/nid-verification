"""Runs an engine worker: one process in the engine's own environment, one JSON request in, one JSON answer out.

The worker loads its model, does everything the request asks, and exits, which frees the model's memory.

An engine with a `warm` prefix instead keeps one worker running with its model loaded (`--serve`, on a Unix socket
only this user can open), so a request does not wait for the model to load again. The worker exits after
NIDVERIFY_WARM_IDLE_MINUTES without a request. One warm worker per folder: starting one with other settings (another
model, say) stops the old one, so two models never hold memory at once. Anything wrong with it falls back to a
one-off worker. NIDVERIFY_WARM_WORKERS=0 turns it off.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .config import ENGINES_DIR, worker_python

log = logging.getLogger(__name__)

TIMEOUT_SECONDS = int(os.getenv("NIDVERIFY_WORKER_TIMEOUT", "3300"))
WARM = os.getenv("NIDVERIFY_WARM_WORKERS", "1").strip() != "0"
IDLE_SECONDS = float(os.getenv("NIDVERIFY_WARM_IDLE_MINUTES", "10")) * 60
# Seconds a new warm worker gets to import its libraries and start listening.
START_SECONDS = 60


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
    warm: str | None = None,
) -> dict[str, Any]:
    """
    Sends the request to the worker in services/<folder> and returns its answer. env: added to its environment.
    warm: the prefix of the environment variables that configure the worker; set, an OCR request goes to a warm
    worker started with the same values.
    """
    python = worker_python(folder)
    if not python.exists():
        raise WorkerError(f"{name} is not installed: run 'uv sync' in services/{folder}.")

    environment = {**os.environ, **dict(env), "PYTHONUNBUFFERED": "1"}
    if warm and WARM and request.get("command") == "ocr":
        try:
            code, answer = _call_warm(folder, python, request, environment, warm, timeout or TIMEOUT_SECONDS)
            return _finish(code, answer, name, "")
        except _NoWarmWorker as error:
            log.warning("%s: no warm worker (%s); starting a one-off worker.", name, error)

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
    return _finish(done.returncode, answer, name, done.stderr.decode(errors="replace"))


def _finish(code: int, answer: Any, name: str, stderr: str) -> dict[str, Any]:
    if code != 0:
        detail = answer.get("error") if isinstance(answer, dict) else None
        if detail is None:
            tail = stderr.strip().splitlines()[-1:] or ["no output"]
            detail = f"exit code {code}: {tail[0][:300]}"
        raise WorkerError(f"{name} failed: {detail}" if code != 2 else detail, code == 2)
    if not isinstance(answer, dict):
        raise WorkerError(f"{name} sent an unreadable answer.")
    return answer


class _NoWarmWorker(Exception):
    """The warm worker could not be reached or started, or broke before answering: a one-off worker is used."""


def _warm_dir() -> Path:
    """A folder only this user can open. macOS limits a socket path to 104 bytes, so it is kept short."""
    base = Path(tempfile.gettempdir())
    folder = base / f"nidverify-warm-{os.getuid()}"
    if len(str(folder)) > 60:
        folder = Path("/tmp") / f"nidverify-warm-{os.getuid()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
        raise _NoWarmWorker(f"{folder} is not private to this user")
    return folder


def _warm_key(folder: str, environment: dict[str, str], prefix: str) -> str:
    """Changes with the worker's settings and code, so a changed worker is started afresh."""
    settings = sorted((k, v) for k, v in environment.items() if k.startswith(prefix))
    code = sorted((f.name, f.stat().st_mtime_ns) for f in (ENGINES_DIR / folder / "app").glob("*.py"))
    return hashlib.sha256(repr((folder, settings, code)).encode()).hexdigest()[:12]


def _call_warm(
    folder: str, python: Path, request: dict[str, Any], environment: dict[str, str], prefix: str, timeout: int
) -> tuple[int, Any]:
    try:
        place = _warm_dir()
        key = _warm_key(folder, environment, prefix)
    except OSError as error:
        raise _NoWarmWorker(str(error)) from error
    path = place / f"{folder}-{key}.sock"

    connection = _connect(path)
    if connection is None:
        with open(place / f"{folder}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # one request starts the worker; the others wait for it
            connection = _connect(path)
            if connection is None:
                _stop_others(place, folder, key)
                _start(folder, python, path, environment, place / f"{folder}-{key}.log", place / f"{folder}-{key}.pid")
                connection = _wait_for(path)

    with connection:
        try:
            connection.settimeout(timeout)
            connection.sendall(json.dumps(request).encode())
            connection.shutdown(socket.SHUT_WR)
            chunks = []
            while chunk := connection.recv(1 << 20):
                chunks.append(chunk)
        except TimeoutError as error:
            raise WorkerError(f"The warm worker in services/{folder} did not finish within {timeout} s.") from error
        except OSError as error:
            raise _NoWarmWorker(f"the connection broke: {error}") from error
    try:
        reply = json.loads(b"".join(chunks).decode() or "null")
        return int(reply["code"]), reply["answer"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise _NoWarmWorker("it closed without an answer") from error


def _connect(path: Path) -> socket.socket | None:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.connect(str(path))
        return connection
    except OSError:
        connection.close()
        return None


def _start(folder: str, python: Path, path: Path, environment: dict[str, str], log_file: Path, pid_file: Path) -> None:
    with open(log_file, "ab") as output:
        process = subprocess.Popen(
            [str(python), "-m", "app.cli", "--serve", str(path), "--idle", str(IDLE_SECONDS)],
            cwd=ENGINES_DIR / folder,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            start_new_session=True,  # it outlives this command
        )
    pid_file.write_text(str(process.pid))
    log.info("Started a warm worker in services/%s (pid %d).", folder, process.pid)


def _wait_for(path: Path) -> socket.socket:
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        connection = _connect(path)
        if connection is not None:
            return connection
        time.sleep(0.2)
    raise _NoWarmWorker(f"it did not start listening within {START_SECONDS} s")


def _stop_others(place: Path, folder: str, key: str) -> None:
    """Stops the folder's warm workers started with other settings, which would hold a second model's memory."""
    for pid_file in place.glob(f"{folder}-*.pid"):
        if pid_file.stem == f"{folder}-{key}":
            continue
        with contextlib.suppress(ValueError, OSError):
            pid = int(pid_file.read_text())
            if _is_warm_worker(pid, folder):
                os.kill(pid, signal.SIGTERM)
                log.info("Stopped the warm worker %d in services/%s: its settings changed.", pid, folder)
        with contextlib.suppress(OSError):
            pid_file.unlink()
        for leftover in (pid_file.with_suffix(".sock"), pid_file.with_suffix(".log")):
            with contextlib.suppress(OSError):
                leftover.unlink()


def _is_warm_worker(pid: int, folder: str) -> bool:
    """Whether the process is still this folder's warm worker, and not another that took over its number."""
    try:
        command = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, check=False)
    except OSError:
        return False
    return "--serve" in command.stdout and f"nidverify-warm-{os.getuid()}/{folder}-" in command.stdout
