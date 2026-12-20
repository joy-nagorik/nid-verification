"""Tesseract, run in this process through the tesseract command. Answers like an OCR worker does.

Images are piped through stdin, so they never touch the disk.
"""

from __future__ import annotations

import os
import shutil
from base64 import b64decode
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psutil

from .config import ENGINES_DIR
from .inputs import load_card
from .workers import WorkerError

NAME = "Tesseract OCR"
TIMEOUT_SECONDS = int(os.getenv("TESSERACT_TIMEOUT_SECONDS", "60"))
TESSDATA_DIR = Path(os.getenv("TESSERACT_TESSDATA_DIR", ENGINES_DIR / "ocr-tesseract" / "tessdata"))
REQUIRED = ("ben", "eng")
CODES = {"en": "eng", "bn": "ben"}


def executable() -> str:
    configured = os.getenv("TESSERACT_PATH")
    if configured:
        return configured
    found = shutil.which("tesseract")
    if found:
        return found
    for folder in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", r"C:\Program Files\Tesseract-OCR"):
        candidate = Path(folder) / ("tesseract.exe" if os.name == "nt" else "tesseract")
        if candidate.exists():
            return str(candidate)
    return "tesseract"


def tessdata_args() -> list[str]:
    if TESSDATA_DIR.is_dir() and any(TESSDATA_DIR.glob("*.traineddata")):
        return ["--tessdata-dir", str(TESSDATA_DIR)]
    return []


def to_tesseract(languages: str) -> str:
    """"bn,en" -> "ben+eng". Tesseract's own codes pass through."""
    return "+".join(CODES.get(code.strip(), code.strip()) for code in languages.split(",") if code.strip())


def to_api(code: str) -> str:
    return next((api for api, tess in CODES.items() if tess == code), code)


def _run(args: list[str], stdin: bytes | None = None) -> tuple[str, float]:
    """Runs tesseract and returns its output and its peak memory in MB."""
    try:
        process = subprocess.Popen(
            [executable(), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # Several passes run in parallel; keep each process single-threaded.
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except OSError as error:
        raise WorkerError(f"Could not run tesseract. Install Tesseract or set TESSERACT_PATH. ({error})") from error

    peak = [0.0]
    stop = threading.Event()

    def sample() -> None:
        try:
            watched = psutil.Process(process.pid)
            while not stop.is_set():
                peak[0] = max(peak[0], watched.memory_info().rss / 1024**2)
                stop.wait(0.05)
        except psutil.Error:
            pass

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        out, err = process.communicate(stdin, timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as error:
        process.kill()
        raise WorkerError(f"Tesseract timed out after {TIMEOUT_SECONDS} s.") from error
    finally:
        stop.set()
        sampler.join()

    if process.returncode != 0:
        raise WorkerError(f"Tesseract failed (exit {process.returncode}): {err.decode(errors='replace').strip()}")
    return out.decode("utf-8", errors="replace"), peak[0]


def parse_tsv(tsv: str) -> list[dict[str, Any]]:
    """Groups Tesseract's word rows into text lines, top to bottom, then left to right."""
    # level page block par line word left top width height conf text
    words: dict[str, list[tuple[str, float, int, int, int, int]]] = defaultdict(list)
    for row in tsv.split("\n"):
        c = row.rstrip("\r").split("\t")
        if len(c) < 12 or c[0] != "5" or not c[11].strip():
            continue
        conf = float(c[10])
        if conf < 0:
            continue
        left, top, width, height = int(c[6]), int(c[7]), int(c[8]), int(c[9])
        words[f"{c[1]}.{c[2]}.{c[3]}.{c[4]}"].append((c[11], conf, left, top, left + width, top + height))

    lines = []
    for group in words.values():
        left = min(w[2] for w in group)
        top = min(w[3] for w in group)
        lines.append(
            {
                "text": " ".join(w[0] for w in group),
                "confidence": round(sum(w[1] for w in group) / len(group), 1),
                "left": left,
                "top": top,
                "width": max(w[4] for w in group) - left,
                "height": max(w[5] for w in group) - top,
            }
        )
    return sorted(lines, key=lambda line: (line["top"], line["left"]))


def version() -> str | None:
    try:
        first = _run(["--version"])[0].split("\n")[0].strip()
    except WorkerError:
        return None
    return first.replace("tesseract ", "")


def health() -> dict[str, Any]:
    try:
        out, _ = _run(["--list-langs", *tessdata_args()])
    except WorkerError as error:
        return {"ok": False, "engine": describe(None, []), "error": str(error)}
    installed = [line.strip() for line in out.split("\n") if line.strip() and not line.startswith("List of")]
    missing = [code for code in REQUIRED if code not in installed]
    error = f"Missing language data: {', '.join(missing)}" if missing else None
    return {
        "ok": error is None,
        "engine": describe(version(), [to_api(code) for code in installed if code != "osd"]),
        "error": error,
    }


def describe(engine_version: str | None, languages: list[str]) -> dict[str, Any]:
    return {"name": NAME, "version": engine_version, "model": "LSTM", "languages": languages, "device": "cpu"}


def recognize(images: list[dict[str, Any]]) -> dict[str, Any]:
    """Reads every image, in parallel, and answers like an OCR worker's "ocr" command."""

    def one(item: dict[str, Any]) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        psm = item.get("psm") or 3
        raw = b64decode(item["data"])
        picture = load_card(raw, "image")
        args = [
            "stdin",
            "stdout",
            *tessdata_args(),
            "-l",
            to_tesseract(item.get("languages") or "bn,en"),
            "--oem",
            "1",
            "--psm",
            str(psm),
            "--dpi",
            "300",
            "-c",
            "tessedit_create_tsv=1",
        ]
        out, peak = _run(args, raw)
        return (
            {
                "id": item.get("id"),
                "width": picture.width,
                "height": picture.height,
                "lines": parse_tsv(out),
                "elapsedMs": int((time.perf_counter() - started) * 1000),
                "warnings": [],
            },
            peak,
        )

    with ThreadPoolExecutor(max_workers=max(1, min(len(images), os.cpu_count() or 1))) as pool:
        done = list(pool.map(one, images))

    languages = sorted({to_api(code) for item in images for code in to_tesseract(item.get("languages") or "bn,en").split("+")})
    return {
        "engine": describe(version(), languages),
        "loadMs": 0,
        "results": [result for result, _ in done],
        # This process, and the tesseract processes, which ran at the same time.
        "memory": {
            "processPeakMb": round(psutil.Process().memory_info().rss / 1024**2, 1),
            "workersPeakMb": round(sum(peak for _, peak in done), 1),
            "gpuPeakMb": None,
        },
    }
