"""Command-line worker: one JSON request on stdin, one JSON answer on stdout. Logs go to stderr.

    echo '{"command": "health"}' | .venv/bin/python -m app.cli

Commands:
    health   the upscalers offered
    download fetches any missing upscaling model files, then answers as health
    enhance  {"images": [{"id", "data": base64, "model": "fsrcnn", "targetWidth": 1600, "minWidth": 1000}]}

Exit codes: 0 success, 2 bad input ({"error"}), 1 anything else ({"error"}).
"""

import base64
import binascii
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any, TextIO

import cv2
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from . import model_files, quality
from .memory import MemorySampler
from .upscale import MODELS, Upscaler

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_SIDE = 4000
CACHE_SIZE = 8
DEFAULT_MIN_WIDTH = 1000
DEFAULT_TARGET_WIDTH = 1600
# EDSR takes 10 to 20 seconds for a small card on a CPU, so the fast model is the default.
DEFAULT_MODEL = "fsrcnn"
WIDTH_RANGE = (100, 4000)


class InputError(Exception):
    """The request is wrong: answered with exit code 2."""


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class EngineInfo(ApiModel):
    name: str
    version: str
    models: list[str]


class Health(ApiModel):
    ok: bool
    engine: EngineInfo


class MemoryUsage(ApiModel):
    process_peak_mb: float
    workers_peak_mb: float | None = None


class AssessmentOut(ApiModel):
    width: int
    height: int
    sharpness: float
    brightness: float
    contrast: float
    issues: list[str]


class EnhanceResult(ApiModel):
    id: str
    before: AssessmentOut
    after: AssessmentOut | None
    """Null when the picture was not changed."""
    scale: int
    model: str | None
    reason: str
    image: str | None
    """The enlarged picture as a PNG data URL; null when it was not changed."""
    elapsed_ms: int
    memory: MemoryUsage


upscaler = Upscaler()
# A request may hold the same picture more than once, e.g. once per OCR engine.
_cache: OrderedDict[str, EnhanceResult] = OrderedDict()


def decode_base64(data: Any) -> bytes:
    if not isinstance(data, str) or not data:
        raise InputError("The image is missing or empty.")
    # Base64 is 4 characters for every 3 bytes.
    if len(data) > (MAX_FILE_BYTES + 2) // 3 * 4:
        raise InputError("The image file is larger than 15 MB.")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise InputError("The image is not valid base64.") from error
    if not raw:
        raise InputError("The image file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise InputError("The image file is larger than 15 MB.")
    return raw


def decode_image(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as image:
            # The size comes from the header, so this runs before the pixels are decoded.
            if image.width * image.height > MAX_PIXELS:
                raise InputError("The image exceeds 50 megapixels.")
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise InputError("The file is not a supported image.") from error
    upright.thumbnail((MAX_SIDE, MAX_SIDE))
    return cv2.cvtColor(np.asarray(upright), cv2.COLOR_RGB2BGR)


def _width(item: dict, key: str, default: int) -> int:
    value = item.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not WIDTH_RANGE[0] <= value <= WIDTH_RANGE[1]:
        raise InputError(f"'{key}' must be a whole number from {WIDTH_RANGE[0]} to {WIDTH_RANGE[1]}.")
    return value


def _out(assessment: quality.Assessment) -> AssessmentOut:
    return AssessmentOut(**assessment.__dict__)


def health() -> dict:
    version = importlib.metadata.version("opencv-contrib-python-headless")
    info = EngineInfo(name="OpenCV dnn_superres", version=version, models=list(MODELS))
    return Health(ok=True, engine=info).model_dump(by_alias=True)


def download() -> dict:
    """Fetches every upscaling model file that is not on disk yet (each is checked against its known hash)."""
    for model in model_files.MODELS.values():
        model_files.fetch(model)
    return health()


def enhance_one(
    item_id: str, data: bytes, picture: np.ndarray, model: str, min_width: int, target_width: int
) -> EnhanceResult:
    key = hashlib.sha256(data + f"|{min_width}|{target_width}|{model}".encode()).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key].model_copy(update={"id": item_id})

    started = time.perf_counter()
    with MemorySampler() as memory:
        before = quality.assess(picture, min_width)
        steps = quality.plan(before.width, min_width, target_width)
        after = used = encoded = None
        if steps.scale > 1:
            used = upscaler.choose(model, picture)
            larger = upscaler.enlarge(picture, steps.scale, used)
            after = _out(quality.assess(larger, min_width))
            _, png = cv2.imencode(".png", larger)
            encoded = "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")

    result = EnhanceResult(
        id=item_id,
        before=_out(before),
        after=after,
        scale=steps.scale,
        model=used,
        reason=steps.reason,
        image=encoded,
        elapsed_ms=round((time.perf_counter() - started) * 1000),
        memory=MemoryUsage(process_peak_mb=memory.peak_mb),
    )
    _cache[key] = result
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return result


def enhance(request: dict) -> dict:
    images = request.get("images")
    if not isinstance(images, list) or not images:
        raise InputError("'images' must be a non-empty list.")

    # Check every item first, so a bad one fails the request before any work is done.
    items = []
    for index, item in enumerate(images):
        if not isinstance(item, dict):
            raise InputError(f"images[{index}] must be an object.")
        model = item.get("model") or DEFAULT_MODEL
        if model not in MODELS:
            raise InputError(f"'model' must be one of: {', '.join(MODELS)}.")
        data = decode_base64(item.get("data"))
        items.append(
            (
                str(item.get("id", index)),
                data,
                decode_image(data),
                model,
                _width(item, "minWidth", DEFAULT_MIN_WIDTH),
                _width(item, "targetWidth", DEFAULT_TARGET_WIDTH),
            )
        )

    return {"results": [enhance_one(*item).model_dump(by_alias=True) for item in items]}


def handle(request: dict) -> dict:
    command = request.get("command")
    if command == "health":
        return health()
    if command == "download":
        return download()
    if command == "enhance":
        return enhance(request)
    raise InputError(f"Unknown command {command!r}. Use health, download or enhance.")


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
