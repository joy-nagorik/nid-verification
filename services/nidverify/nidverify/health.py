"""The health command: whether each offered engine is installed and has its model files. Loads no model."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import tesseract, workers
from .config import FACE_FOLDER, QUALITY_FOLDER, FaceEngine, OcrEngine, gpu_allowed, ocr_skip_reason
from .models import FaceEngineHealth, HealthResponse, OcrEngineHealth, QualityServiceHealth
from .workers import WorkerError

TIMEOUT_SECONDS = 120


def ocr_health(engine: OcrEngine) -> OcrEngineHealth:
    not_installed = ocr_skip_reason(engine) if engine.folder is not None else None
    if not_installed is not None and "not installed" in not_installed:
        return OcrEngineHealth(engine.id, engine.name, False, None, None, [], not_installed, skip_reason=not_installed)
    try:
        if engine.folder is None:
            answer = tesseract.health()
        else:
            answer = workers.call(
                engine.folder, {"command": "health"}, engine.name, TIMEOUT_SECONDS, env=engine.worker_env
            )
    except WorkerError as error:
        return OcrEngineHealth(engine.id, engine.name, False, None, None, [], str(error), skip_reason=str(error))

    info = answer.get("engine") or {}
    ok = bool(answer.get("ok"))
    error = answer.get("error")
    device = info.get("device") or "cpu"
    if not ok:
        skip = error or f"{engine.name} is not ready."
    elif device.lower() != "cpu" and not gpu_allowed():
        skip = (
            f"{engine.name} is set to run on the GPU ({device}); only CPU engines are run "
            "(set NIDVERIFY_ALLOW_GPU=true to run it)."
        )
    else:
        skip = ocr_skip_reason(engine)
    return OcrEngineHealth(
        engine.id,
        engine.name,
        ok,
        info.get("version"),
        info.get("model"),
        list(info.get("languages") or []),
        error,
        device,
        skip is None,
        skip,
    )


def face_health(engines: list[FaceEngine]) -> list[FaceEngineHealth]:
    if not engines:
        return []
    try:
        answer = workers.call(FACE_FOLDER, {"command": "health"}, "The face engines", TIMEOUT_SECONDS)
    except WorkerError as error:
        return [FaceEngineHealth(e.id, e.name, False, None, None, None, str(error)) for e in engines]

    states = {s.get("id"): s for s in answer.get("engines", [])}
    found = []
    for engine in engines:
        state = states.get(engine.id)
        if state is None:
            found.append(
                FaceEngineHealth(engine.id, engine.name, False, None, None, None, f"The face engines do not offer {engine.name}.")
            )
        else:
            found.append(
                FaceEngineHealth(
                    engine.id,
                    engine.name,
                    bool(state.get("available")),
                    state.get("version"),
                    state.get("model"),
                    state.get("runtime"),
                    state.get("error"),
                )
            )
    return found


def quality_health(upscaler: str) -> QualityServiceHealth:
    if upscaler == "off":
        return QualityServiceHealth(True, None, None, [], None)
    try:
        answer = workers.call(QUALITY_FOLDER, {"command": "health"}, "The image quality check", TIMEOUT_SECONDS)
    except WorkerError as error:
        return QualityServiceHealth(False, None, None, [], str(error))
    info = answer.get("engine") or {}
    return QualityServiceHealth(
        bool(answer.get("ok")), info.get("name"), info.get("version"), list(info.get("models") or []), answer.get("error")
    )


def check(
    ocr: list[OcrEngine],
    default_ocr: list[OcrEngine],
    upscaler: str,
    detectors: list[FaceEngine],
    matchers: list[FaceEngine],
    passive: FaceEngine | None,
    checkers: list[FaceEngine],
) -> HealthResponse:
    face_engines = list({e.id: e for e in [*detectors, *matchers, *([passive] if passive else []), *checkers]}.values())
    # Every check starts a process; run them side by side.
    with ThreadPoolExecutor(max_workers=len(ocr) + 2) as pool:
        ocr_jobs = [pool.submit(ocr_health, e) for e in ocr]
        face_job = pool.submit(face_health, face_engines)
        quality_job = pool.submit(quality_health, upscaler)
        ocr_states = [job.result() for job in ocr_jobs]
        face_states = face_job.result()
        quality = quality_job.result()

    # `ocr` lists every engine the web app may choose from; `selected.ocr` those ticked at first. Only those count
    # towards `ok`: an offered engine that is not installed is reported, not an error, until someone chooses it.
    defaults = {e.id for e in default_ocr}
    selected: dict[str, Any] = {
        "ocr": [e.id for e in default_ocr],
        "upscaler": upscaler,
        "detectors": [e.id for e in detectors],
        "matchers": [e.id for e in matchers],
        "passive": passive.id if passive else None,
        "checkers": [e.id for e in checkers],
    }
    return HealthResponse(
        all(s.available for s in ocr_states if s.id in defaults)
        and all(s.available for s in face_states)
        and quality.available,
        ocr_states,
        face_states,
        quality,
        selected,
    )
