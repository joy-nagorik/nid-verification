"""Command-line worker for Qwen3-VL (2B by default, or 4B): one JSON request on stdin, one JSON answer on stdout. Logs go to stderr.

    echo '{"command": "health"}' | .venv/bin/python -m app.cli

Commands:
    health    whether the model files are downloaded (the model is not loaded)
    download  downloads the model files, then answers as health
    ocr       {"images": [{"id", "data": base64, "task": "ocr" | "table" | "formula" | "nid-front" | "nid-back" | null,
              ...}]}: loads the model once and reads every image; the answers are in the order of the request. The two
              NID tasks ask only for the card's fields, and their images are generated together in one batch

Exit codes: 0 success, 2 bad input ({"error"}), 1 anything else ({"error"}).
"""

import base64
import binascii
import contextlib
import io
import json
import os
import sys
import time
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple, TextIO

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from PIL import Image, ImageOps

from .engine import PROMPTS, OcrEngine
from .memory import MemorySampler
from .schemas import EngineInfo, Health, ImageResult, Line, MemoryUsage, OcrRun

SERVICE_DIR = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "15")) * 1024 * 1024
MAX_PIXELS = int(os.getenv("MAX_MEGAPIXELS", "50")) * 1_000_000
# How many images of the NID tasks are generated together. Each row adds its image to the memory in use.
BATCH_SIZE = max(1, int(os.getenv("QWEN3VL_BATCH", "4")))
# The model reads the script by itself, so there is nothing to choose.
LANGUAGES = ["multilingual"]
TRUNCATED = "The output was cut off at the token limit."
NOT_DOWNLOADED = "The model is not downloaded yet. Run the download command."
DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
# The commit of each supported model, pinned so an upstream change cannot alter behaviour unnoticed.
# QWEN3VL_MODEL chooses the model; QWEN3VL_REVISION, if set, replaces its pin.
REVISIONS = {
    "Qwen/Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203",
    "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
}


class InputError(Exception):
    """The request is wrong: answered with exit code 2."""


class Item(NamedTuple):
    id: str
    picture: Image.Image
    task: str


_engine: OcrEngine | None = None


def get_engine() -> OcrEngine:
    """Creating the engine does not load the model."""
    global _engine
    if _engine is None:
        model_id = os.getenv("QWEN3VL_MODEL") or DEFAULT_MODEL
        revision = os.getenv("QWEN3VL_REVISION") or REVISIONS.get(model_id)
        if revision is None:
            raise RuntimeError(
                f"No pinned revision for {model_id}. Set QWEN3VL_REVISION, or use one of: {', '.join(REVISIONS)}."
            )
        _engine = OcrEngine(
            model_id=model_id,
            revision=revision,
            model_dir=Path(os.getenv("QWEN3VL_MODEL_DIR", SERVICE_DIR / "models")),
            device=os.getenv("QWEN3VL_DEVICE", "cpu"),
            # bfloat16 halves the memory float32 needs (2B: about 4.5 GB instead of 9 GB; 4B: 9 GB instead of 18).
            dtype=os.getenv("QWEN3VL_DTYPE", "bfloat16"),
            max_new_tokens=int(os.getenv("QWEN3VL_MAX_TOKENS", "1024")),
        )
    return _engine


def describe(ocr: OcrEngine) -> EngineInfo:
    return EngineInfo(name="Qwen3-VL", version=ocr.version, model=ocr.model, languages=LANGUAGES, device=ocr.device)


def decode_image(data: Any) -> Image.Image:
    """Validates and decodes a base64 image in memory, applying EXIF orientation."""
    if not isinstance(data, str) or not data:
        raise InputError("The image is missing or empty.")
    limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    # Base64 is 4 characters for every 3 bytes.
    if len(data) > (MAX_UPLOAD_BYTES + 2) // 3 * 4:
        raise InputError(f"The image file is larger than {limit_mb} MB.")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise InputError("The image is not valid base64.") from error
    if not raw:
        raise InputError("The image file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise InputError(f"The image file is larger than {limit_mb} MB.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            # The size comes from the header, so this runs before the pixels are decoded.
            if image.width * image.height > MAX_PIXELS:
                raise InputError(f"The image exceeds {MAX_PIXELS // 1_000_000} megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise InputError("The file is not a supported image.") from error


def parse_item(index: int, item: Any) -> Item:
    if not isinstance(item, dict):
        raise InputError(f"images[{index}] must be an object.")
    # "languages" and "psm" are for other engines; this model reads the script by itself.
    task = item.get("task") or "ocr"
    if task not in PROMPTS:
        raise InputError(f"'task' must be one of: {', '.join(PROMPTS)}.")
    return Item(str(item.get("id", index)), decode_image(item.get("data")), task)


def health() -> dict:
    ocr = get_engine()
    ready = ocr.downloaded()
    return Health(ok=ready, engine=describe(ocr), error=None if ready else NOT_DOWNLOADED).model_dump(by_alias=True)


def download() -> dict:
    get_engine().download()
    return health()


def recognize(request: dict) -> dict:
    images = request.get("images")
    if not isinstance(images, list) or not images:
        raise InputError("'images' must be a non-empty list.")
    # Every image is checked before the model is loaded, so bad input fails fast.
    items = [parse_item(index, item) for index, item in enumerate(images)]

    ocr = get_engine()
    if not ocr.downloaded():
        raise RuntimeError(NOT_DOWNLOADED)
    results = []
    with MemorySampler() as memory:
        started = time.perf_counter()
        ocr.load()
        load_ms = int((time.perf_counter() - started) * 1000)
        readings = ocr.read_many([(item.picture, item.task) for item in items], BATCH_SIZE)
        for item, reading in zip(items, readings, strict=True):
            results.append(
                ImageResult(
                    id=item.id,
                    width=item.picture.width,
                    height=item.picture.height,
                    lines=[Line(**line._asdict()) for line in reading.lines],
                    elapsed_ms=int(reading.seconds * 1000),
                    warnings=[TRUNCATED] if reading.truncated else [],
                )
            )
        usage = MemoryUsage(process_peak_mb=memory.peak_mb, gpu_peak_mb=memory.gpu_peak_mb)

    return OcrRun(engine=describe(ocr), load_ms=load_ms, results=results, memory=usage).model_dump(by_alias=True)


def handle(request: dict) -> dict:
    command = request.get("command")
    if command == "health":
        return health()
    if command == "download":
        return download()
    if command == "ocr":
        return recognize(request)
    raise InputError(f"Unknown command {command!r}. Use health, download or ocr.")


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[TextIO]:
    """Sends anything printed meanwhile to stderr, also from native code, and yields the real stdout."""
    answer = sys.stdout
    try:
        out_fd, err_fd = answer.fileno(), sys.stderr.fileno()
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        with contextlib.redirect_stdout(sys.stderr):
            yield answer
        return
    answer.flush()
    saved = os.dup(out_fd)
    os.dup2(err_fd, out_fd)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield answer
    finally:
        sys.stderr.flush()
        os.dup2(saved, out_fd)
        os.close(saved)


def run(text: str) -> tuple[dict, int]:
    """The answer and exit code for one request."""
    try:
        request = json.loads(text)
        if not isinstance(request, dict):
            raise InputError("The request must be a JSON object.")
        return handle(request), 0
    except json.JSONDecodeError as error:
        return {"error": f"The request is not valid JSON: {error}"}, 2
    except InputError as error:
        return {"error": str(error)}, 2
    except Exception as error:  # noqa: BLE001 - every failure must still give one JSON answer
        traceback.print_exc(file=sys.stderr)
        return {"error": str(error) or type(error).__name__}, 1


def main() -> int:
    text = sys.stdin.read()
    with _stdout_to_stderr() as stdout:
        answer, code = run(text)
    stdout.write(json.dumps(answer, ensure_ascii=False) + "\n")
    stdout.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
