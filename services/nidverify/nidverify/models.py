"""Records the commands answer with. Their JSON has the same shape and camelCase keys the web app reads.

Field names are snake_case here; `to_json` turns them into camelCase. Dictionary keys (field keys, engine ids)
are left as they are.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")


def camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in rest)


def to_json(value: Any) -> Any:
    """A record, list or dict as plain JSON values, with record fields in camelCase."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {camel(f.name): to_json(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {key: to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    return value


# ---------------------------------------------------------------- geometry (internal, in pixels)


@dataclass(frozen=True)
class Rect:
    """A rectangle in whole pixels, like ImageSharp's Rectangle."""

    x: int
    y: int
    width: int
    height: int

    @property
    def left(self) -> int:
        return self.x

    @property
    def top(self) -> int:
        return self.y

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @staticmethod
    def from_ltrb(left: int, top: int, right: int, bottom: int) -> Rect:
        return Rect(left, top, right - left, bottom - top)

    def contains(self, x: float, y: float) -> bool:
        """Like ImageSharp's Rectangle.Contains: the right and bottom edges are outside."""
        return self.x <= x < self.right and self.y <= y < self.bottom


@dataclass(frozen=True)
class RectF:
    """A rectangle in fractional pixels, like ImageSharp's RectangleF."""

    x: float
    y: float
    width: float
    height: float

    @property
    def left(self) -> float:
        return self.x

    @property
    def top(self) -> float:
        return self.y

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height


# ---------------------------------------------------------------- OCR engine output (internal)


@dataclass(frozen=True)
class OcrLine:
    """One line an OCR engine read. Confidence is 0..100, or None if the engine gives none."""

    text: str
    confidence: float | None
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class OcrPass:
    name: str
    lines: list[OcrLine]


@dataclass(frozen=True)
class PortraitRegions:
    photo: Rect
    signature: Rect | None


# ---------------------------------------------------------------- shared response parts


@dataclass(frozen=True)
class NormalizedBox:
    """A rectangle as fractions (0..1) of the image."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class NormalizedPoint:
    x: float
    y: float


@dataclass(frozen=True)
class MemoryUsage:
    process_peak_mb: float
    workers_peak_mb: float | None = None
    gpu_peak_mb: float | None = None


@dataclass(frozen=True)
class NidField:
    key: str
    label: str
    value: str | None
    confidence: float | None
    valid: bool
    # A person should compare the value with the card: the readings disagreed, or a check failed. The value
    # still has the right form (valid), so this does not change which reading is chosen.
    needs_review: bool = False
    review_reason: str | None = None


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float | None
    box: NormalizedBox


@dataclass(frozen=True)
class CardImage:
    data_url: str
    width: int
    height: int


@dataclass(frozen=True)
class ExtractedImage:
    data_url: str
    box: NormalizedBox


@dataclass(frozen=True)
class EngineRef:
    id: str
    name: str
    version: str | None


@dataclass(frozen=True)
class BackSide:
    card: CardImage
    raw_text: str
    lines: list[TextLine]


@dataclass(frozen=True)
class ImageQuality:
    width: int
    height: int
    sharpness: float
    brightness: float
    contrast: float
    issues: list[str]


@dataclass(frozen=True)
class SideQuality:
    before: ImageQuality
    after: ImageQuality | None
    scale: int
    model: str | None
    reason: str
    elapsed_ms: int


@dataclass(frozen=True)
class QualityReport:
    upscaler: str
    front: SideQuality | None
    back: SideQuality | None


@dataclass(frozen=True)
class NidExtractionResponse:
    engine: EngineRef
    fields: list[NidField]
    raw_text: str
    lines: list[TextLine]
    card: CardImage
    photo: ExtractedImage | None
    signature: ExtractedImage | None
    back: BackSide | None
    warnings: list[str]
    elapsed_ms: int
    ocr_elapsed_ms: int
    memory: MemoryUsage
    quality: QualityReport
    # Time spent loading the model, which is not part of ocr_elapsed_ms.
    load_ms: int = 0


# ---------------------------------------------------------------- faces


@dataclass(frozen=True)
class FaceInfo:
    data_url: str
    detection_confidence: float
    face_width_px: int
    faces_detected: int


@dataclass(frozen=True)
class FaceMatchResponse:
    similarity: float
    match_percentage: float
    verdict: str
    match_threshold: float
    no_match_threshold: float
    id_face: FaceInfo
    selfie_face: FaceInfo
    warnings: list[str]
    elapsed_ms: int
    memory: MemoryUsage


@dataclass(frozen=True)
class FaceRegion:
    box: NormalizedBox
    confidence: float
    width_px: float
    landmarks: list[NormalizedPoint]


@dataclass(frozen=True)
class FaceDetectResponse:
    faces: list[FaceRegion]
    elapsed_ms: int
    memory: MemoryUsage


@dataclass(frozen=True)
class DetectionResult:
    """One detector's results for both pictures; None for a picture that was not sent."""

    id_image: FaceDetectResponse | None
    selfie: FaceDetectResponse | None


@dataclass(frozen=True)
class PassiveLivenessResponse:
    live: bool
    real_probability: float
    face: FaceInfo
    warnings: list[str]
    elapsed_ms: int
    memory: MemoryUsage


@dataclass(frozen=True)
class ActiveLivenessStep:
    id: str
    passed: bool
    detail: str
    frames: int
    frames_with_face: int
    data_url: str | None


@dataclass(frozen=True)
class ActiveLivenessResponse:
    passed: bool
    steps: list[ActiveLivenessStep]
    elapsed_ms: int
    memory: MemoryUsage


# ---------------------------------------------------------------- picks and checks


@dataclass(frozen=True)
class ModelRun(Generic[T]):
    """What one selected model did: status is "done", "skipped" (it cannot run here) or "error"."""

    id: str
    name: str
    status: str
    result: T | None
    message: str | None

    @staticmethod
    def done(id: str, name: str, result: T) -> ModelRun[T]:
        return ModelRun(id, name, "done", result, None)

    @staticmethod
    def skipped(id: str, name: str, reason: str | None) -> ModelRun[T]:
        return ModelRun(id, name, "skipped", None, reason)

    @staticmethod
    def failed(id: str, name: str, message: str) -> ModelRun[T]:
        return ModelRun(id, name, "error", None, message)


@dataclass(frozen=True)
class BestReading:
    value: str
    engines: list[str]
    read_by: int
    checked: bool


@dataclass(frozen=True)
class BestResult:
    fields: dict[str, BestReading]
    engine: str | None
    counts: dict[str, int]


@dataclass(frozen=True)
class EngineReading:
    """One engine's fields, as the best pick needs them."""

    engine: str
    fields: list[NidField]
    ocr_elapsed_ms: int


@dataclass(frozen=True)
class VerificationCheck:
    """status is "pass", "fail", "review" or "pending"."""

    label: str
    status: str
    detail: str
    engine: str | None = None
    notes: list[str] | None = None


@dataclass(frozen=True)
class BestPick:
    id: str
    why: str


@dataclass(frozen=True)
class ChosenField:
    key: str
    label: str
    value: str | None
    source: str
    why: str


# ---------------------------------------------------------------- command answers


@dataclass(frozen=True)
class OcrResponse:
    engines: list[ModelRun[NidExtractionResponse]]
    best: BestResult
    fields: list[ChosenField]
    nid_read: VerificationCheck
    elapsed_ms: int


@dataclass(frozen=True)
class FaceResponse:
    detection: list[ModelRun[DetectionResult]]
    matching: list[ModelRun[FaceMatchResponse]]
    passive: ModelRun[PassiveLivenessResponse] | None
    best_detector: BestPick | None
    best_matcher: BestPick | None
    face_match: VerificationCheck
    real_picture: VerificationCheck
    elapsed_ms: int


@dataclass(frozen=True)
class LivenessResponse:
    checkers: list[ModelRun[ActiveLivenessResponse]]
    best: BestPick | None
    live_person: VerificationCheck
    elapsed_ms: int


@dataclass(frozen=True)
class OcrEngineHealth:
    id: str
    name: str
    available: bool
    version: str | None
    model: str | None
    languages: list[str]
    error: str | None
    device: str = "cpu"
    runnable: bool = False
    skip_reason: str | None = None


@dataclass(frozen=True)
class FaceEngineHealth:
    id: str
    name: str
    available: bool
    version: str | None
    model: str | None
    runtime: str | None
    error: str | None


@dataclass(frozen=True)
class QualityServiceHealth:
    available: bool
    name: str | None
    version: str | None
    models: list[str]
    error: str | None


@dataclass(frozen=True)
class HealthResponse:
    ok: bool
    ocr: list[OcrEngineHealth]
    face: list[FaceEngineHealth]
    quality: QualityServiceHealth
    # The models the API's .env selects, by task.
    selected: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- documents (e-TIN, bank, income)


@dataclass(frozen=True)
class DocumentPage:
    """One page as an engine read it: the image it was given, its text, and the page's quality check."""

    image: CardImage
    raw_text: str
    lines: list[TextLine]
    quality: SideQuality | None


@dataclass(frozen=True)
class DocumentExtraction:
    engine: EngineRef
    document_type: str
    fields: list[NidField]
    pages: list[DocumentPage]
    # The document type's phrases found in the text: evidence that the pages are that document.
    recognized: list[str]
    warnings: list[str]
    elapsed_ms: int
    ocr_elapsed_ms: int
    memory: MemoryUsage
    load_ms: int = 0


@dataclass(frozen=True)
class DocumentResponse:
    document_type: str
    title: str
    engines: list[ModelRun[DocumentExtraction]]
    best: BestResult
    fields: list[ChosenField]
    document_read: VerificationCheck
    name_match: VerificationCheck
    elapsed_ms: int
