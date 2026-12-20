"""The face and liveness commands. Every selected library runs in one face-engines worker, one after another, so
they do not compete for the CPU and their timings stay comparable. Then they are ranked (verification).
"""

from __future__ import annotations

import time
from typing import Any

from . import verification, workers
from .config import FACE_FOLDER, FaceEngine, InputError
from .inputs import b64
from .models import (
    ActiveLivenessResponse,
    ActiveLivenessStep,
    BestPick,
    DetectionResult,
    FaceDetectResponse,
    FaceInfo,
    FaceMatchResponse,
    FaceRegion,
    FaceResponse,
    LivenessResponse,
    MemoryUsage,
    ModelRun,
    NormalizedBox,
    NormalizedPoint,
    PassiveLivenessResponse,
)
from .workers import WorkerError

MAX_FRAMES = 200
MAX_FRAME_BYTES = 1024 * 1024


class Outcome:
    """One op's answer: its result, or why it failed."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.ok = bool(data.get("ok"))
        self.result: dict[str, Any] = data.get("result") or {}
        self.error: str = data.get("error") or "The face engine failed."


def run_ops(ops: list[dict[str, Any]]) -> list[Outcome]:
    """Runs the ops in one worker. If the worker itself fails, every op fails with its error."""
    if not ops:
        return []
    try:
        answer = workers.call(FACE_FOLDER, {"command": "run", "ops": ops}, "The face engines")
    except WorkerError as error:
        if error.input_error:
            raise InputError(str(error)) from error
        return [Outcome({"ok": False, "error": str(error)})] * len(ops)
    outcomes = [Outcome(r) for r in answer.get("results", [])]
    if len(outcomes) != len(ops):
        return [Outcome({"ok": False, "error": "The face engines sent an incomplete answer."})] * len(ops)
    return outcomes


def memory(data: dict[str, Any] | None) -> MemoryUsage:
    m = data or {}
    return MemoryUsage(float(m.get("processPeakMb") or 0), m.get("workersPeakMb"), m.get("gpuPeakMb"))


def face_info(data: dict[str, Any]) -> FaceInfo:
    return FaceInfo(
        data["dataUrl"], float(data["detectionConfidence"]), int(data["faceWidthPx"]), int(data["facesDetected"])
    )


def detect_response(result: dict[str, Any]) -> FaceDetectResponse:
    """Positions as fractions of the image, so the browser can draw them at any size."""
    width, height = result["width"], result["height"]
    return FaceDetectResponse(
        [
            FaceRegion(
                NormalizedBox(
                    f["box"]["left"] / width,
                    f["box"]["top"] / height,
                    f["box"]["width"] / width,
                    f["box"]["height"] / height,
                ),
                float(f["confidence"]),
                round(f["box"]["width"]),
                [NormalizedPoint(p["x"] / width, p["y"] / height) for p in f.get("landmarks") or []],
            )
            for f in result.get("faces", [])
        ],
        int(result.get("elapsedMs") or 0),
        memory(result.get("memory")),
    )


def match_response(r: dict[str, Any]) -> FaceMatchResponse:
    return FaceMatchResponse(
        float(r["similarity"]),
        float(r["matchPercentage"]),
        r["verdict"],
        float(r["matchThreshold"]),
        float(r["noMatchThreshold"]),
        face_info(r["face1"]),
        face_info(r["face2"]),
        list(r.get("warnings") or []),
        int(r.get("elapsedMs") or 0),
        memory(r.get("memory")),
    )


def passive_response(r: dict[str, Any]) -> PassiveLivenessResponse:
    return PassiveLivenessResponse(
        bool(r["live"]),
        float(r["realProbability"]),
        face_info(r["face"]),
        list(r.get("warnings") or []),
        int(r.get("elapsedMs") or 0),
        memory(r.get("memory")),
    )


def active_response(r: dict[str, Any]) -> ActiveLivenessResponse:
    return ActiveLivenessResponse(
        bool(r["passed"]),
        [
            ActiveLivenessStep(
                s["id"], bool(s["passed"]), s["detail"], int(s["frames"]), int(s["framesWithFace"]), s.get("dataUrl")
            )
            for s in r.get("steps", [])
        ],
        int(r.get("elapsedMs") or 0),
        memory(r.get("memory")),
    )


def pick(engine_id: str | None, why: str) -> BestPick | None:
    return None if engine_id is None else BestPick(engine_id, why)


def check_pictures(
    id_image: bytes | None,
    selfie: bytes | None,
    detectors: list[FaceEngine],
    matchers: list[FaceEngine],
    passive: FaceEngine | None,
    same_person: bool | None,
) -> FaceResponse:
    started = time.perf_counter()
    if id_image is None and selfie is None:
        raise InputError("Send the NID image, your picture or both.")
    if not detectors and not matchers and passive is None:
        raise InputError("No face library is selected. Set the FACE_* models in the API's .env.")

    pictures = [("idImage", id_image), ("selfie", selfie)]
    ops: list[dict[str, Any]] = []
    plan: list[tuple[str, FaceEngine, list[int]]] = []

    for engine in detectors:
        slots = []
        for _, picture in pictures:
            if picture is not None:
                slots.append(len(ops))
                ops.append({"op": "detect", "engine": engine.id, "image": b64(picture), "autoRotate": False})
            else:
                slots.append(-1)
        plan.append(("detect", engine, slots))

    if id_image is not None and selfie is not None:
        for engine in matchers:
            plan.append(("match", engine, [len(ops)]))
            ops.append(
                {
                    "op": "compare",
                    "engine": engine.id,
                    "image1": b64(id_image),
                    "image2": b64(selfie),
                    "name1": "NID image",
                    "name2": "selfie",
                }
            )

    if passive is not None and selfie is not None:
        plan.append(("passive", passive, [len(ops)]))
        ops.append({"op": "passive", "engine": passive.id, "image": b64(selfie)})

    outcomes = run_ops(ops)

    detection: list[ModelRun[DetectionResult]] = []
    matching: list[ModelRun[FaceMatchResponse]] = []
    passive_run: ModelRun[PassiveLivenessResponse] | None = None
    for task, engine, slots in plan:
        used = [outcomes[s] for s in slots if s >= 0]
        failed = next((o for o in used if not o.ok), None)
        if failed is not None:
            run: ModelRun[Any] = ModelRun.failed(engine.id, engine.name, failed.error)
        elif task == "detect":
            found = [detect_response(outcomes[s].result) if s >= 0 else None for s in slots]
            run = ModelRun.done(engine.id, engine.name, DetectionResult(found[0], found[1]))
        elif task == "match":
            run = ModelRun.done(engine.id, engine.name, match_response(used[0].result))
        else:
            run = ModelRun.done(engine.id, engine.name, passive_response(used[0].result))

        if task == "detect":
            detection.append(run)
        elif task == "match":
            matching.append(run)
        else:
            passive_run = run

    detected = [(r.id, verification.detection_rank(r.result)) for r in detection if r.result is not None]
    matched = [r for r in matching if r.result is not None]
    all_matches = [r.result for r in matched]
    match_ranks = [(r.id, verification.match_rank(r.result, all_matches, same_person)) for r in matched]
    top_id = verification.top(match_ranks)
    top_match = next((r for r in matched if r.id == top_id), None) if top_id is not None else None

    return FaceResponse(
        detection,
        matching,
        passive_run,
        pick(verification.leader(detected), verification.DETECTION_WHY),
        pick(verification.leader(match_ranks), verification.match_why(same_person)),
        verification.face_match(top_match),
        verification.real_picture(passive_run),
        int((time.perf_counter() - started) * 1000),
    )


def check_live(
    frames: list[bytes], steps: list[str], checkers: list[FaceEngine], camera_live: bool | None
) -> LivenessResponse:
    started = time.perf_counter()
    if not checkers:
        raise InputError("No liveness library is selected. Set FACE_LIVENESS_CHECKERS in the API's .env.")
    if not 1 <= len(frames) <= MAX_FRAMES:
        raise InputError(f"Send between 1 and {MAX_FRAMES} camera frames.")
    if any(len(f) > MAX_FRAME_BYTES for f in frames):
        raise InputError("A camera frame is larger than 1 MB.")

    encoded = [b64(f) for f in frames]
    ops = [{"op": "active", "engine": e.id, "frames": encoded, "steps": steps} for e in checkers]
    outcomes = run_ops(ops)

    runs: list[ModelRun[ActiveLivenessResponse]] = [
        ModelRun.done(e.id, e.name, active_response(o.result)) if o.ok else ModelRun.failed(e.id, e.name, o.error)
        for e, o in zip(checkers, outcomes, strict=True)
    ]
    ranks = [(r.id, verification.active_rank(r.result, camera_live)) for r in runs if r.result is not None]
    return LivenessResponse(
        runs,
        pick(verification.leader(ranks), verification.active_why(camera_live)),
        verification.live_person(runs),
        int((time.perf_counter() - started) * 1000),
    )
