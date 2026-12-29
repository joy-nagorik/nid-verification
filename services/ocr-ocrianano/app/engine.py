"""OCRia-nano (LlamaIndex): a line detector and small recognizers per script, in ONNX Runtime, run by LiteParse."""

import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import NamedTuple

from PIL import Image

from .lines import TextLine, reading_order

# The model package this LiteParse version installs, checking every file's sha256.
MODEL_VERSION = "1.5.2"
# The resolution of the in-memory page, the same as LiteParse renders it at, so the model sees the picture's pixels.
PAGE_DPI = 250
# What an ID card needs: detection, the script router, the recognizers for Latin and for Bangla ("world"), and the
# ONNX Runtime library LiteParse loads.
MODEL_FILES = ("det.onnx", "router.onnx", "rec_latin.onnx", "rec_world.onnx", "rec_world.charset.json")


class Reading(NamedTuple):
    lines: list[TextLine]


class OcrEngine:
    """Runs OCRia-nano on the CPU, one request at a time."""

    def __init__(self, model_dir: Path) -> None:
        self._model_dir = model_dir
        self._parser = None
        self._lock = threading.Lock()
        self.device = "cpu"
        self.version = MODEL_VERSION
        # LiteParse reads this to find its models; without it they go to ~/.cache/liteparse.
        os.environ["LITEPARSE_MODEL_DIR"] = str(model_dir)

    @property
    def model(self) -> str:
        return f"OCRia-nano {MODEL_VERSION} line detector and recognizers, ONNX Runtime on CPU"

    def downloaded(self) -> bool:
        """Whether the models are on disk. Never uses the network and does not load them."""
        package = self._model_dir / "ocria-nano"
        runtime = list(package.glob("runtime*/**/*onnxruntime*"))
        return bool(runtime) and all((package / name).is_file() for name in MODEL_FILES)

    def download(self) -> None:
        with self._lock:
            if self.downloaded():
                return
            lit = Path(sys.executable).parent / ("lit.exe" if sys.platform == "win32" else "lit")
            subprocess.run(
                [str(lit), "models", "pull", f"ocria-nano@{MODEL_VERSION}"], check=True, stdout=sys.stderr
            )

    def load(self) -> None:
        with self._lock:
            self._load()

    def read(self, image: Image.Image) -> Reading:
        with self._lock:
            self._load()
            buffer = io.BytesIO()
            # A one-page PDF, not a picture file: LiteParse writes a picture it is given to a temporary file, and an
            # ID card must stay in memory.
            image.save(buffer, "PDF", resolution=PAGE_DPI, quality=95)
            result = self._parser.parse(buffer.getvalue())
            lines = []
            for page in result.pages:
                # Boxes come in the page's points, not in the picture's pixels.
                scale = image.width / page.width
                for item in page.text_items:
                    text = item.text.strip()
                    if not text:
                        continue
                    lines.append(
                        TextLine(
                            text,
                            round(100 * float(item.confidence or 0), 1),
                            round(item.x * scale),
                            round(item.y * scale),
                            round(item.width * scale),
                            round(item.height * scale),
                        )
                    )
            return Reading(reading_order(lines))

    def _load(self) -> None:
        if self._parser is not None:
            return
        from liteparse import LiteParse

        # Named, so that a missing model is an error and never a silent fall back to Tesseract.
        self._parser = LiteParse(ocr_backend="ocria-nano", output_format="json", quiet=True, ocr_failure_fatal=True, dpi=PAGE_DPI)
