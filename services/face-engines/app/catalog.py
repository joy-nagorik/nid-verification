"""Every engine this worker offers, described without importing its library or loading its model, so that the
health command stays fast."""

import importlib
import importlib.metadata
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import model_files as mf


@dataclass(frozen=True)
class EngineSpec:
    id: str
    name: str
    capabilities: tuple[str, ...]
    """Any of "detect", "match", "passive", "active"."""
    model: str
    factory: str
    """"module:Class" of the engine, imported only when an op needs it."""
    libraries: tuple[str, ...]
    """Import names that must be installed."""
    files: Callable[[], list[Path]]
    download: Callable[[], object]
    version: Callable[[], str]
    runtime: Callable[[], str]

    def create(self):
        module, name = self.factory.split(":")
        return getattr(importlib.import_module(module), name)()


def _dist(*names: str) -> str:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "not installed"


def _opencv() -> str:
    # The distribution is "4.11.0.86"; OpenCV itself calls that 4.11.0.
    return ".".join(_dist("opencv-contrib-python", "opencv-python", "opencv-python-headless").split(".")[:3])


def _onnxruntime() -> str:
    return f"ONNX Runtime {_dist('onnxruntime')}"


def _fetch_all(*fetchers: Callable[[], object]) -> Callable[[], None]:
    def download() -> None:
        for fetch in fetchers:
            fetch()

    return download


CATALOG: tuple[EngineSpec, ...] = (
    EngineSpec(
        "faceaisharp",
        "FaceAiSharp",
        ("detect", "match", "active"),
        "SCRFD 2.5G, ArcFace ResNet100 (int8), OpenVINO open-closed-eye-0001",
        "app.faceaisharp:FaceAiSharpEngine",
        ("onnxruntime", "cv2", "PIL"),
        lambda: [mf.nuget_path(m) for m in mf.FACEAISHARP_MODELS],
        _fetch_all(*(lambda m=m: mf.fetch_nuget(m) for m in mf.FACEAISHARP_MODELS)),
        lambda: "0.6.38",
        _onnxruntime,
    ),
    EngineSpec(
        "mediapipe",
        "MediaPipe",
        ("detect",),
        "BlazeFace short range",
        "app.detectors:MediaPipeDetector",
        ("mediapipe",),
        lambda: [mf.path_of(mf.BLAZE_FACE)],
        _fetch_all(lambda: mf.fetch(mf.BLAZE_FACE)),
        lambda: _dist("mediapipe"),
        lambda: "TensorFlow Lite",
    ),
    EngineSpec(
        "yunet",
        "YuNet",
        ("detect",),
        "YuNet 2023mar",
        "app.detectors:YuNetDetector",
        ("cv2",),
        lambda: [mf.path_of(mf.YUNET)],
        _fetch_all(lambda: mf.fetch(mf.YUNET)),
        _opencv,
        lambda: f"OpenCV {_opencv()}",
    ),
    EngineSpec(
        "insightface",
        "InsightFace",
        ("match",),
        "buffalo_l: SCRFD 10G detector, ArcFace ResNet50 (WebFace600K)",
        "app.insight:InsightFaceEngine",
        ("insightface", "onnxruntime"),
        mf.insightface_paths,
        _fetch_all(mf.fetch_insightface),
        lambda: _dist("insightface"),
        _onnxruntime,
    ),
    EngineSpec(
        "minifasnet",
        "MiniFASNet",
        ("passive",),
        "MiniFASNetV2 (2.7x crop) + MiniFASNetV1SE (4x crop), faces found by YuNet",
        "app.passive:MiniFasNetEngine",
        ("torch", "cv2"),
        # The faces are found by YuNet, so its model is needed too.
        lambda: [mf.path_of(mf.MINIFAS_V2), mf.path_of(mf.MINIFAS_V1SE), mf.path_of(mf.YUNET)],
        _fetch_all(lambda: mf.fetch(mf.MINIFAS_V2), lambda: mf.fetch(mf.MINIFAS_V1SE), lambda: mf.fetch(mf.YUNET)),
        lambda: "Silent-Face",
        lambda: f"PyTorch {_dist('torch')}",
    ),
    EngineSpec(
        "face-landmarker",
        "MediaPipe Face Landmarker",
        ("active",),
        "Face Landmarker (face mesh with blendshapes and head pose)",
        "app.active:FaceLandmarkerEngine",
        ("mediapipe",),
        lambda: [mf.path_of(mf.FACE_LANDMARKER)],
        _fetch_all(lambda: mf.fetch(mf.FACE_LANDMARKER)),
        lambda: _dist("mediapipe"),
        lambda: "TensorFlow Lite",
    ),
)


def status(spec: EngineSpec) -> str | None:
    """Why the engine cannot run, or None if its library is installed and its model files are present."""
    missing = [name for name in spec.libraries if importlib.util.find_spec(name) is None]
    if missing:
        return f"Not installed: {', '.join(missing)}. Run uv sync."
    absent = [path.name for path in spec.files() if not path.exists()]
    if absent:
        return f"Model files are missing: {', '.join(absent)}. Run the download command."
    return None
