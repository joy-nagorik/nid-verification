"""Result shapes (camelCase in JSON). Every comparison engine answers in the same shape."""

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class EngineInfo(ApiModel):
    id: str
    name: str
    capabilities: list[str]
    """Any of "detect", "match", "passive", "active"."""
    version: str
    model: str
    runtime: str
    available: bool
    error: str | None = None


class Health(ApiModel):
    ok: bool
    engines: list[EngineInfo]


class MemoryUsage(ApiModel):
    process_peak_mb: float
    workers_peak_mb: float | None = None


class Box(ApiModel):
    left: float
    top: float
    width: float
    height: float


class Point(ApiModel):
    x: float
    y: float


class DetectedFace(ApiModel):
    box: Box
    confidence: float
    landmarks: list[Point]


class DetectResult(ApiModel):
    width: int
    height: int
    rotation: int = 0
    faces: list[DetectedFace]
    elapsed_ms: int
    memory: MemoryUsage


class FaceInfo(ApiModel):
    data_url: str
    detection_confidence: float
    face_width_px: int
    faces_detected: int


class CompareResult(ApiModel):
    similarity: float
    match_percentage: float
    verdict: str
    match_threshold: float
    no_match_threshold: float
    face1: FaceInfo
    face2: FaceInfo
    warnings: list[str]
    elapsed_ms: int
    memory: MemoryUsage


class PassiveResult(ApiModel):
    live: bool
    real_probability: float
    face: FaceInfo
    warnings: list[str]
    elapsed_ms: int
    memory: MemoryUsage


class ActiveStep(ApiModel):
    id: str
    passed: bool
    detail: str
    frames: int
    frames_with_face: int
    data_url: str | None = None


class ActiveResult(ApiModel):
    passed: bool
    steps: list[ActiveStep]
    elapsed_ms: int
    memory: MemoryUsage
