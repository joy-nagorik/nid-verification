"""Model selection: the engines this package can run, how the NID pipeline uses each one, and which can run here.

The caller (the NID API, from its .env) chooses the models; this module only checks the choice and describes them.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path

import psutil

PACKAGE_DIR = Path(__file__).resolve().parent.parent
# The engine folders sit next to this package, each with its own environment.
ENGINES_DIR = Path(os.getenv("NIDVERIFY_ENGINES_DIR", PACKAGE_DIR.parent)).resolve()


class InputError(Exception):
    """A problem with the request or the images; the caller should fix it (exit code 2)."""


# ---------------------------------------------------------------- OCR


@dataclass(frozen=True)
class PassPlan:
    """
    One reading of the card. variant: "color", "enhanced", "binary", "beside-photo" (the column of fields right of
    the portrait, cut from the resized card) or "fields" (that column cut from the card at its full size and
    enlarged, so the letters are larger than on the whole card).
    """

    name: str
    variant: str
    languages: str
    psm: int | None = None  # Tesseract only
    task: str | None = None  # vision-language models only


@dataclass(frozen=True)
class OcrEngine:
    id: str
    name: str
    # Width, in pixels, the card is resized to before this engine reads it.
    card_width: int
    passes: tuple[PassPlan, ...]
    # The worker folder under ENGINES_DIR; None for Tesseract, which runs in this process.
    folder: str | None
    # Memory, in GB, the computer needs to run it on the CPU: its measured peak plus room for the rest.
    min_memory_gb: float = 0
    # Environment variables for its worker, when several engines share one worker folder.
    worker_env: tuple[tuple[str, str], ...] = ()
    # Whether a card narrower than the quality check's minimum is enlarged (IMAGE_UPSCALER) before this engine reads
    # it. False: it gets the card only resized to card_width.
    upscale: bool = True
    # (variable, value, GB): with that environment variable set to that value the worker runs on a GPU, and the
    # computer needs this much memory instead (an Apple GPU shares the computer's memory).
    gpu_setting: tuple[str, str, float] | None = None
    # The readings of the back side, when they differ from the front's Bangla passes (see back_passes).
    back: tuple[PassPlan, ...] | None = None
    # The readings of a whole page for the documents command, when `passes` only suit an NID card.
    pages: tuple[PassPlan, ...] | None = None
    # A field read with a lower confidence than this is marked for a person to check. None: no such mark,
    # because the engine's confidence was not measured against right and wrong readings.
    review_below: float | None = None
    # The first pass is the sharpest view of the Bangla names: its reading is kept where the passes differ.
    first_pass_best: bool = False
    # Keep its worker running with the model loaded between requests (workers.py). The value is the prefix of the
    # environment variables that configure the worker: a worker started with other values is replaced.
    warm: str | None = None
    # Runs only on an Apple Silicon Mac (MLX).
    apple_silicon: bool = False

    @property
    def on_gpu(self) -> bool:
        return self.gpu_setting is not None and os.getenv(self.gpu_setting[0], "").strip().lower() == self.gpu_setting[1]

    @property
    def memory_gb(self) -> float:
        """Memory the computer needs to run it, where it is set to run."""
        return self.gpu_setting[2] if self.gpu_setting is not None and self.on_gpu else self.min_memory_gb

    @property
    def back_passes(self) -> tuple[PassPlan, ...]:
        """The back's address is in Bangla, and it has no portrait to read beside."""
        if self.back is not None:
            return self.back
        return tuple(p for p in self.passes if p.variant not in ("beside-photo", "fields") and "bn" in p.languages.split(","))


OCR_ENGINES: dict[str, OcrEngine] = {
    e.id: e
    for e in [
        # Several passes, because each one reads some fields better than the others.
        # The first pass also supplies the raw text and boxes shown to the user.
        OcrEngine(
            "tesseract",
            "Tesseract OCR",
            2000,
            (
                PassPlan("mixed", "enhanced", "bn,en", psm=3),
                PassPlan("mixed-binary", "binary", "bn,en", psm=6),
                PassPlan("english", "enhanced", "en", psm=3),
                PassPlan("english-sparse", "enhanced", "en", psm=11),
            ),
            folder=None,
            min_memory_gb=2,
        ),
        # Line detector plus a small Bangla recognizer (Latin letters and digits too). The detector finds every
        # line, so one pass of the colour card is enough. 1280 px is the detector's input size.
        OcrEngine("jonaki", "Jonaki 3", 1280, (PassPlan("card", "color", "bn,en"),), folder="ocr-jonaki", min_memory_gb=2),
        # Like Jonaki: a line detector and one recognizer for Bangla, English and mixed lines, in ONNX Runtime.
        OcrEngine("orus", "Orus OCR", 1280, (PassPlan("card", "color", "bn,en"),), folder="ocr-orus", min_memory_gb=1),
        # A line detector and recognizers per script (Bangla is in its "world" one), in ONNX Runtime.
        OcrEngine("indra", "Indra OCR", 1280, (PassPlan("card", "color", "bn,en"),), folder="ocr-indra", min_memory_gb=2),
        # The same shape, run by LiteParse with the OCRia-nano models.
        OcrEngine(
            "ocrianano1", "OCRia-nano", 1280, (PassPlan("card", "color", "bn,en"),), folder="ocr-ocrianano",
            min_memory_gb=2,
        ),
        # A neural model: it gets the colour image, with no binarising or sharpening.
        OcrEngine(
            "easyocr",
            "EasyOCR",
            1600,
            (PassPlan("mixed", "color", "bn,en"), PassPlan("english", "color", "en")),
            folder="ocr-easyocr",
            min_memory_gb=14,
        ),
        # The model decides the script itself. On whole cards it sometimes skips the column of fields next to
        # the portrait, so that region is also read on its own. 1200 px is about its 1M pixel limit.
        OcrEngine(
            "paddleocr-vl",
            "PaddleOCR-VL",
            1200,
            (
                PassPlan("card", "color", "bn,en", task="ocr"),
                PassPlan("beside-photo", "beside-photo", "bn,en", task="ocr"),
            ),
            folder="ocr-paddleocr-vl",
            min_memory_gb=7,
        ),
        # Like PaddleOCR-VL, a text-only vision-language model, so it gets the same two views.
        OcrEngine(
            "glm-ocr",
            "GLM-OCR",
            1200,
            (
                PassPlan("card", "color", "bn,en", task="ocr"),
                PassPlan("beside-photo", "beside-photo", "bn,en", task="ocr"),
            ),
            folder="ocr-glm",
            min_memory_gb=8,
        ),
        # The same worker and plan as the 4B model below, with the 2B model: faster and about half the memory
        # (measured peak about 5 GB in bfloat16 on a CPU), less accurate.
        OcrEngine(
            "qwen3-vl",
            "Qwen3-VL-2B",
            1200,
            (
                PassPlan("fields", "fields", "bn,en", task="nid-front"),
                PassPlan("card", "color", "bn,en", task="nid-front"),
            ),
            folder="ocr-qwen3vl",
            min_memory_gb=6,
            worker_env=(("QWEN3VL_MODEL", "Qwen/Qwen3-VL-2B-Instruct"),),
            # A card narrower than the quality check's minimum is enlarged (IMAGE_UPSCALER) before it is read, as
            # for the other engines. Measured with FSRCNN on six small cards, the 4B model read 5 fields wrong on
            # one card instead of 3; set IMAGE_UPSCALER=lanczos or off to compare.
            back=(PassPlan("address", "color", "bn,en", task="nid-back"),),
            pages=(PassPlan("page", "color", "bn,en", task="ocr"),),
            review_below=95,
            first_pass_best=True,
            warm="QWEN3VL_",
        ),
        # The same worker with the 4B model: about twice the memory (9 GB of weights in bfloat16). It is asked only
        # for the card's fields ("nid-front", "nid-back"), which takes a fifth of the tokens of the whole text, and
        # the worker generates the images of one request together. The enlarged column of fields is read first:
        # on 19 test cards it had 42 of 50 Bangla names right, against 35 for the whole card at 1200 px. The whole
        # card is the second opinion: where the two differ, the field is marked for checking.
        OcrEngine(
            "qwen3-vl-4b",
            "Qwen3-VL-4B",
            1200,
            (
                PassPlan("fields", "fields", "bn,en", task="nid-front"),
                PassPlan("card", "color", "bn,en", task="nid-front"),
            ),
            folder="ocr-qwen3vl",
            min_memory_gb=11,
            worker_env=(("QWEN3VL_MODEL", "Qwen/Qwen3-VL-4B-Instruct"),),
            back=(PassPlan("address", "color", "bn,en", task="nid-back"),),
            pages=(PassPlan("page", "color", "bn,en", task="ocr"),),
            # Measured on those cards: every Bangla reading under 95 was wrong.
            review_below=95,
            first_pass_best=True,
            warm="QWEN3VL_",
        ),
        # The 4B model again, as 8-bit MLX weights (ocr-qwen3vl/app/engine_mlx.py): about 5 GB instead of 9, and
        # faster, on an Apple Silicon Mac only. The same plan as qwen3-vl-4b.
        OcrEngine(
            "qwen3-vl-4b-mlx",
            "Qwen3-VL-4B MLX",
            1200,
            (
                PassPlan("fields", "fields", "bn,en", task="nid-front"),
                PassPlan("card", "color", "bn,en", task="nid-front"),
            ),
            folder="ocr-qwen3vl",
            min_memory_gb=8,
            worker_env=(("QWEN3VL_MODEL", "mlx-community/Qwen3-VL-4B-Instruct-8bit"),),
            back=(PassPlan("address", "color", "bn,en", task="nid-back"),),
            pages=(PassPlan("page", "color", "bn,en", task="ocr"),),
            review_below=95,
            first_pass_best=True,
            warm="QWEN3VL_",
            apple_silicon=True,
        ),
        # MinerU finds the layout itself.
        OcrEngine("mineru", "MinerU", 1200, (PassPlan("card", "color", "bn,en"),), folder="ocr-mineru", min_memory_gb=5),
        # One pass only: the model is large and slow. On an Apple GPU (CHANDRA_BACKEND=mlx) it is an 8-bit
        # conversion of 5.2 GB.
        OcrEngine(
            "chandra",
            "Chandra OCR",
            1200,
            (PassPlan("card", "color", "bn,en"),),
            folder="ocr-chandra",
            min_memory_gb=24,
            gpu_setting=("CHANDRA_BACKEND", "mlx", 10),
        ),
    ]
}

UPSCALERS = ("off", "fsrcnn", "edsr", "lanczos")
QUALITY_FOLDER = "image-quality"


# ---------------------------------------------------------------- faces

FACE_FOLDER = "face-engines"


@dataclass(frozen=True)
class FaceEngine:
    id: str
    name: str
    # Any of "detect", "match", "passive", "active".
    tasks: tuple[str, ...] = field(default_factory=tuple)


FACE_ENGINES: dict[str, FaceEngine] = {
    e.id: e
    for e in [
        FaceEngine("faceaisharp", "FaceAiSharp", ("detect", "match", "active")),
        FaceEngine("mediapipe", "MediaPipe", ("detect",)),
        FaceEngine("yunet", "YuNet", ("detect",)),
        FaceEngine("insightface", "InsightFace", ("match",)),
        FaceEngine("minifasnet", "MiniFASNet", ("passive",)),
        FaceEngine("face-landmarker", "MediaPipe Face Landmarker", ("active",)),
    ]
}

# Finds and turns the card upright before OCR, and locates the portrait.
CARD_FACE_DETECTOR = "faceaisharp"


# ---------------------------------------------------------------- selection


def ids(text: str | None) -> list[str]:
    """Ids separated by commas, without blanks or repeats, in order."""
    return list(dict.fromkeys(part.strip().lower() for part in (text or "").split(",") if part.strip()))


def select_ocr(text: str | None) -> list[OcrEngine]:
    """The engines named, in order; `all` names every engine in the catalog (the health check lists them so)."""
    chosen = ids(text)
    if chosen == ["all"]:
        return list(OCR_ENGINES.values())
    if not chosen:
        raise InputError("No OCR engine is selected. Set OCR_ENGINES in the API's .env.")
    unknown = [i for i in chosen if i not in OCR_ENGINES]
    if unknown:
        raise InputError(f"Unknown OCR engine '{unknown[0]}'. Use one of: {', '.join(OCR_ENGINES)}.")
    return [OCR_ENGINES[i] for i in chosen]


def select_face(text: str | None, task: str) -> list[FaceEngine]:
    offered = [e for e in FACE_ENGINES.values() if task in e.tasks]
    chosen = []
    for engine_id in ids(text):
        engine = FACE_ENGINES.get(engine_id)
        if engine is None or task not in engine.tasks:
            raise InputError(
                f"'{engine_id}' cannot do the {task} task. Use one of: {', '.join(e.id for e in offered)}."
            )
        chosen.append(engine)
    return chosen


def select_upscaler(text: str | None) -> str:
    value = (text or "fsrcnn").strip().lower()
    if value not in UPSCALERS:
        raise InputError(f"Unknown upscaler '{value}'. Use one of: {', '.join(UPSCALERS)}.")
    return value


# ---------------------------------------------------------------- where things run


def worker_python(folder: str) -> Path:
    """The Python of an engine folder's own environment."""
    venv = ENGINES_DIR / folder / ".venv"
    return venv / "Scripts" / "python.exe" if sys.platform == "win32" else venv / "bin" / "python"


def machine_memory_gb() -> float:
    """Physical memory, or NIDVERIFY_MACHINE_MEMORY_GB for a container whose limit is not detected."""
    configured = os.getenv("NIDVERIFY_MACHINE_MEMORY_GB")
    if configured:
        return float(configured)
    return psutil.virtual_memory().total / 1024**3


def gpu_allowed() -> bool:
    """Whether engines set to run on a GPU are run: NIDVERIFY_ALLOW_GPU. Off by default; the target servers have none."""
    return os.getenv("NIDVERIFY_ALLOW_GPU", "").strip().lower() in ("1", "true", "yes")


def ocr_skip_reason(engine: OcrEngine) -> str | None:
    """Why this computer cannot run the engine where it is set to run, or None if it can."""
    if engine.apple_silicon and not (sys.platform == "darwin" and platform.machine() == "arm64"):
        return f"{engine.name} runs only on an Apple Silicon Mac (MLX)."
    if engine.folder is not None and not worker_python(engine.folder).exists():
        return f"{engine.name} is not installed: run 'uv sync' in services/{engine.folder}."
    memory = machine_memory_gb()
    if memory < engine.memory_gb:
        where = "on the GPU" if engine.on_gpu else "on a CPU"
        return f"{engine.name} needs about {engine.memory_gb:.0f} GB of memory {where}; this computer has {memory:.1f} GB."
    return None
