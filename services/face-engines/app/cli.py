"""Face engines worker: one JSON request on stdin, one JSON object on stdout, logs on stderr.

    echo '{"command": "health"}' | .venv/bin/python -m app.cli

Commands: "health" (no model is loaded), "download" (fetches missing model files, then answers as health) and
"run" (ops detect, compare, passive and active, in order; each op's failure is reported in its own result).
Exit code 0 when the request itself was valid, 2 for a malformed request and 1 for anything else; with 1 and 2
the answer is {"error": "..."}.
"""

import base64
import binascii
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Iterable

import numpy as np

from . import catalog
from .images import Face, ImageError, decode, face_thumbnail, jpeg_data_url, resize
from .match_score import percentage, verdict
from .memory import MemorySampler
from .rotation import FIVE_POINTS, find_upright_rotation, rotate
from .schemas import (
    ActiveResult,
    ActiveStep,
    Box,
    CompareResult,
    DetectedFace,
    DetectResult,
    EngineInfo,
    FaceInfo,
    Health,
    MemoryUsage,
    PassiveResult,
    Point,
)

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "15")) * 1024 * 1024
MAX_PIXELS = int(os.getenv("MAX_MEGAPIXELS", "50")) * 1_000_000
# Pictures are analysed at most this large; detection boxes are reported for the full size.
MAX_WORKING_SIDE = 3000
SMALL_FACE_PX = 80
MAX_FRAMES = 200
MAX_FRAME_BYTES = 1024 * 1024
MAX_NAME_LENGTH = 40
STEPS = ("straight", "blink", "turn_left", "turn_right")
OPS = ("detect", "compare", "passive", "active")

log = logging.getLogger("face-engines")


class RequestError(ValueError):
    """The request itself is malformed (exit code 2)."""


class OpError(Exception):
    """One op failed; reported in its result without stopping the others."""

    def __init__(self, message: str, kind: str = "input") -> None:
        super().__init__(message)
        self.kind = kind


class Engines:
    """Engines of this process, each loaded once, when an op first needs it."""

    def __init__(self, specs: Iterable[catalog.EngineSpec] = catalog.CATALOG, create: Callable | None = None) -> None:
        self.specs = {spec.id: spec for spec in specs}
        self._create = create or (lambda spec: spec.create())
        self._loaded: dict[str, object] = {}
        self._errors: dict[str, str] = {}
        self.load_ms: dict[str, int] = {}

    def get(self, engine_id: object, capability: str):
        spec = self.specs.get(engine_id) if isinstance(engine_id, str) else None
        if spec is None or capability not in spec.capabilities:
            offered = ", ".join(s.id for s in self.specs.values() if capability in s.capabilities)
            raise OpError(f"Unknown engine. Use one of: {offered}.")
        if spec.id in self._errors:
            raise OpError(self._errors[spec.id], "engine")
        if spec.id not in self._loaded:
            started = time.perf_counter()
            try:
                engine = self._create(spec)
                engine.load()
            except Exception as error:
                log.exception("Could not load %s", spec.name)
                self._errors[spec.id] = f"{spec.name} could not be loaded: {error}"
                raise OpError(self._errors[spec.id], "engine") from error
            self._loaded[spec.id] = engine
            self.load_ms[spec.id] = elapsed_ms(started)
            log.info("Loaded %s in %d ms", spec.name, self.load_ms[spec.id])
        return self._loaded[spec.id]


def elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def away_from_zero(value: float) -> int:
    """Rounding as .NET's "0" format does (halves away from zero), for the messages ported from it."""
    return int(np.copysign(np.floor(abs(value) + 0.5), value))


def memory_usage(peak: float) -> MemoryUsage:
    return MemoryUsage(process_peak_mb=peak)


# --- Inputs ----------------------------------------------------------------------------------------------


def image_bytes(op: dict, key: str, name: str, limit: int = MAX_UPLOAD_BYTES) -> bytes:
    data = op.get(key)
    if not isinstance(data, str) or not data:
        raise OpError(f'Send the {name} as base64 in "{key}".')
    if data.startswith("data:") and "," in data:
        data = data.split(",", 1)[1]
    if len(data) > (limit + 2) // 3 * 4 + 4:
        raise OpError(f"The {name} file is larger than {limit // (1024 * 1024)} MB.")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise OpError(f"The {name} is not valid base64.") from error
    if len(raw) > limit:
        raise OpError(f"The {name} file is larger than {limit // (1024 * 1024)} MB.")
    return raw


def read_image(op: dict, key: str, name: str, max_side: int | None = MAX_WORKING_SIDE) -> np.ndarray:
    try:
        return decode(image_bytes(op, key, name), MAX_PIXELS, max_side)
    except ImageError as error:
        raise OpError(f"{name}: {error}") from error


def label(value: object, fallback: str) -> str:
    """A name used in warnings and errors: the fallback when blank, at most 40 characters."""
    if not isinstance(value, str) or not value.strip():
        return fallback
    return value[:MAX_NAME_LENGTH]


def describe(picture: np.ndarray, face: Face, count: int, margin: float) -> FaceInfo:
    return FaceInfo(
        data_url=face_thumbnail(picture, face, margin),
        detection_confidence=round(face.confidence, 3),
        face_width_px=round(face.width),
        faces_detected=count,
    )


# --- Ops -------------------------------------------------------------------------------------------------


def detect(op: dict, engines: Engines) -> dict:
    detector = engines.get(op.get("engine"), "detect")
    auto_rotate = op.get("autoRotate", False)
    if auto_rotate is None:
        auto_rotate = False
    if not isinstance(auto_rotate, bool):
        raise OpError("autoRotate must be true or false.")

    started = time.perf_counter()
    with MemorySampler() as memory:
        picture = read_image(op, "image", "image", max_side=None)
        height, width = picture.shape[:2]
        # Detect on a bounded copy, then report coordinates for the full-size picture.
        scale = max(1.0, max(width, height) / MAX_WORKING_SIDE)
        working = picture if scale == 1 else resize(picture, round(width / scale), round(height / scale))
        del picture

        points = getattr(detector, "upright_points", FIVE_POINTS)
        rotation = find_upright_rotation(working, detector.detect, points) if auto_rotate else 0
        working = rotate(working, rotation)
        faces = detector.detect(working)
        if not faces and hasattr(detector, "close_up"):
            # A face that fills the frame is found once a border is added.
            close_up = detector.close_up(working)
            faces = [close_up] if close_up is not None else []
        peak = memory.peak_mb

    turned = rotation in (90, 270)
    return DetectResult(
        width=height if turned else width,
        height=width if turned else height,
        rotation=rotation,
        faces=[
            DetectedFace(
                box=Box(left=f.left * scale, top=f.top * scale, width=f.width * scale, height=f.height * scale),
                confidence=round(f.confidence, 3),
                landmarks=[Point(x=x * scale, y=y * scale) for x, y in f.landmarks],
            )
            for f in faces
        ],
        elapsed_ms=elapsed_ms(started),
        memory=memory_usage(peak),
    ).model_dump(by_alias=True)


def compare(op: dict, engines: Engines) -> dict:
    recognizer = engines.get(op.get("engine", "insightface"), "match")
    names = (label(op.get("name1"), "first image"), label(op.get("name2"), "second image"))
    margin = getattr(recognizer, "thumbnail_margin", 0.125)
    started = time.perf_counter()
    warnings: list[str] = []
    with MemorySampler() as memory:
        pictures = [read_image(op, key, name) for key, name in zip(("image1", "image2"), names, strict=True)]
        analyses = []
        for picture, name in zip(pictures, names, strict=True):
            # Each engine turns the picture so the face is upright before analysing it.
            found = recognizer.analyze(picture)
            if found is None:
                raise OpError(f"No face was found in the {name}. Use a sharp, well-lit, front-facing picture.")
            if found.faces_detected > 1:
                warnings.append(f"{found.faces_detected} faces are in the {name}; the largest one was compared.")
            if found.face.width < SMALL_FACE_PX:
                warnings.append(
                    f"The face in the {name} is only {away_from_zero(found.face.width)} px wide; "
                    "the score may be unreliable."
                )
            analyses.append(found)
        a, b = analyses
        similarity = float(np.dot(a.embedding, b.embedding))
        peak = memory.peak_mb

    match, no_match = recognizer.match_threshold, recognizer.no_match_threshold
    return CompareResult(
        similarity=round(similarity, 4),
        match_percentage=percentage(similarity, no_match, match),
        verdict=verdict(similarity, no_match, match),
        match_threshold=match,
        no_match_threshold=no_match,
        face1=describe(a.picture, a.face, a.faces_detected, margin),
        face2=describe(b.picture, b.face, b.faces_detected, margin),
        warnings=warnings,
        elapsed_ms=elapsed_ms(started),
        memory=memory_usage(peak),
    ).model_dump(by_alias=True)


def passive(op: dict, engines: Engines) -> dict:
    classifier = engines.get(op.get("engine", "minifasnet"), "passive")
    # The face is found by YuNet, whatever the classifier.
    detector = engines.get("yunet", "detect")
    started = time.perf_counter()
    warnings: list[str] = []
    with MemorySampler() as memory:
        picture = read_image(op, "image", "image")
        faces = detector.detect(picture)
        if not faces:
            raise OpError("No face was found in the picture.")
        face = faces[0]
        probability, live = classifier.real_probability(picture, face)
        peak = memory.peak_mb

    height, width = picture.shape[:2]
    if len(faces) > 1:
        warnings.append(f"{len(faces)} faces are in the picture; the largest one was checked.")
    if min(width / face.width, height / face.height) < 2.7:
        warnings.append(
            "The face fills much of the picture. The models also judge the surroundings, "
            "so the result is less reliable; take the picture from a bit further away."
        )
    if face.width < SMALL_FACE_PX:
        warnings.append(f"The face is only {face.width:.0f} px wide; the result may be unreliable.")

    return PassiveResult(
        live=live,
        real_probability=round(probability, 4),
        face=describe(picture, face, len(faces), 0.125),
        warnings=warnings,
        elapsed_ms=elapsed_ms(started),
        memory=memory_usage(peak),
    ).model_dump(by_alias=True)


def active(op: dict, engines: Engines) -> dict:
    checker = engines.get(op.get("engine", "face-landmarker"), "active")
    frames, labels = op.get("frames"), op.get("steps")
    if isinstance(labels, str):
        labels = labels.split(",")
    if not isinstance(frames, list) or not all(isinstance(f, str) for f in frames):
        raise OpError('Send the camera frames as a list of base64 strings in "frames".')
    if not isinstance(labels, list) or not all(isinstance(s, str) for s in labels):
        raise OpError('Send the step of each frame as a list in "steps".')
    if len(frames) > MAX_FRAMES:
        raise OpError(f"Send at most {MAX_FRAMES} frames.")
    if len(labels) != len(frames):
        raise OpError("Send one step name for each frame.")
    if set(labels) != set(STEPS):
        raise OpError(f"Send frames for each of these steps: {', '.join(STEPS)}.")

    quality = getattr(checker, "thumbnail_quality", 88)
    started = time.perf_counter()
    with MemorySampler() as memory:
        # Steps are judged in the order they were performed.
        grouped: dict[str, list] = {step: [] for step in dict.fromkeys(labels)}
        for number, (data, step) in enumerate(zip(frames, labels, strict=True), start=1):
            raw = image_bytes({"frame": data}, "frame", f"camera frame {number}", MAX_FRAME_BYTES)
            try:
                picture = decode(raw, max_pixels=2_100_000, max_side=960)
            except ImageError as error:
                raise OpError(f"camera frame {number}: {error}") from error
            grouped[step].append((picture, checker.read(picture)))

        steps = []
        for step, captured in grouped.items():
            outcome = checker.judge(step, [signals for _, signals in captured])
            best = outcome.best_frame
            steps.append(
                ActiveStep(
                    id=outcome.id,
                    passed=outcome.passed,
                    detail=outcome.detail,
                    frames=outcome.frames,
                    frames_with_face=outcome.frames_with_face,
                    data_url=None if best is None else jpeg_data_url(captured[best][0], 240, quality),
                )
            )
        peak = memory.peak_mb

    return ActiveResult(
        passed=all(step.passed for step in steps),
        steps=steps,
        elapsed_ms=elapsed_ms(started),
        memory=memory_usage(peak),
    ).model_dump(by_alias=True)


RUNNERS: dict[str, Callable[[dict, Engines], dict]] = {
    "detect": detect,
    "compare": compare,
    "passive": passive,
    "active": active,
}


def run_op(op: object, engines: Engines) -> dict:
    started = time.perf_counter()
    name = op.get("op") if isinstance(op, dict) else None
    try:
        if not isinstance(op, dict):
            raise OpError("Each op must be a JSON object.")
        runner = RUNNERS.get(name) if isinstance(name, str) else None
        if runner is None:
            raise OpError(f"Unknown op. Use one of: {', '.join(OPS)}.")
        result = {"ok": True, "result": runner(op, engines)}
    except OpError as error:
        result = {"ok": False, "error": str(error), "kind": error.kind}
    except ImageError as error:
        result = {"ok": False, "error": str(error), "kind": "input"}
    except Exception as error:
        log.exception("The %s op failed", name)
        result = {"ok": False, "error": f"The engine failed: {error}", "kind": "engine"}
    log.info(
        "op %s engine %s: %s in %d ms",
        name,
        op.get("engine") if isinstance(op, dict) else None,
        "ok" if result["ok"] else result["error"],
        elapsed_ms(started),
    )
    return result


# --- Commands --------------------------------------------------------------------------------------------


def health(specs: Iterable[catalog.EngineSpec] = catalog.CATALOG, errors: dict[str, str] | None = None) -> dict:
    """Whether each engine could run: library installed and model files present. No model is loaded."""
    errors = errors or {}
    infos = []
    for spec in specs:
        error = errors.get(spec.id) or catalog.status(spec)
        infos.append(
            EngineInfo(
                id=spec.id,
                name=spec.name,
                capabilities=list(spec.capabilities),
                version=spec.version(),
                model=spec.model,
                runtime=spec.runtime(),
                available=error is None,
                error=error,
            )
        )
    return Health(ok=all(info.available for info in infos), engines=infos).model_dump(by_alias=True)


def download(specs: Iterable[catalog.EngineSpec] = catalog.CATALOG) -> dict:
    specs = list(specs)
    errors = {}
    for spec in specs:
        try:
            spec.download()
        except Exception as error:
            log.exception("Could not download the models of %s", spec.name)
            errors[spec.id] = f"The model download failed: {error}"
    return health(specs, errors)


def handle(request: dict, engines: Engines | None = None) -> dict:
    """Answers one request. Raises RequestError when the request itself is malformed."""
    if not isinstance(request, dict):
        raise RequestError("The request must be a JSON object.")
    command = request.get("command")
    if command == "health":
        return health(engines.specs.values() if engines else catalog.CATALOG)
    if command == "download":
        return download(engines.specs.values() if engines else catalog.CATALOG)
    if command != "run":
        raise RequestError("Unknown command. Use one of: health, download, run.")

    ops = request.get("ops")
    if not isinstance(ops, list) or not ops:
        raise RequestError('"ops" must be a non-empty list.')
    engines = engines or Engines()
    results = [run_op(op, engines) for op in ops]
    return {"results": results, "loadMs": dict(engines.load_ms)}


def main() -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Libraries print to stdout (some from C++), which would spoil the answer. Point file descriptor 1 at
    # stderr while working, and write the answer to the real stdout at the end.
    sys.stdout.flush()
    answer_to = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    code = 0
    try:
        try:
            request = json.loads(sys.stdin.buffer.read() or b"null")
        except ValueError as error:
            raise RequestError("The request is not valid JSON.") from error
        response = handle(request)
    except RequestError as error:
        code, response = 2, {"error": str(error)}
    except Exception as error:
        log.exception("The request failed")
        code, response = 1, {"error": f"Unexpected error: {error}"}

    answer_to.write(json.dumps(response, ensure_ascii=False))
    answer_to.write("\n")
    answer_to.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
