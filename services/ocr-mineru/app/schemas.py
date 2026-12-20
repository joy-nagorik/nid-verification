"""The response shape shared with the other OCR services, so clients can swap engines."""

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class EngineInfo(ApiModel):
    name: str
    version: str
    model: str
    languages: list[str]
    # Where the model runs: "cpu", or the GPU it uses ("cuda", "mps", "gpu").
    device: str = "cpu"


class Health(ApiModel):
    ok: bool
    engine: EngineInfo
    error: str | None = None


class Line(ApiModel):
    text: str
    # None when the engine does not report one.
    confidence: float | None
    left: int
    top: int
    width: int
    height: int


class MemoryUsage(ApiModel):
    process_peak_mb: float
    workers_peak_mb: float | None = None
    gpu_peak_mb: float | None = None


class ImageResult(ApiModel):
    """The reading of one image."""

    id: str
    width: int
    height: int
    lines: list[Line]
    elapsed_ms: int
    warnings: list[str] = []


class OcrRun(ApiModel):
    """The answer to the ocr command: the model is loaded once (load_ms), then every image is read."""

    engine: EngineInfo
    load_ms: int
    results: list[ImageResult]
    memory: MemoryUsage
