"""Indra OCR (Datalab): its own line detector and recognizers (Latin, and a "world" one with Bengali), ONNX Runtime."""

import threading
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

from .lines import TextLine, reading_order

# The files an ID card needs: detection, both recognizers, the line's script, and their settings. A download can
# leave a partial snapshot folder, so their presence is checked.
MODEL_FILES = ("det.onnx", "rec.onnx", "rec_world.onnx", "script.onnx", "meta.json")


class Reading(NamedTuple):
    lines: list[TextLine]


def _complete(path: str) -> str:
    """The snapshot folder, if it has every file the reading needs."""
    missing = [name for name in MODEL_FILES if not (Path(path) / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path} has no {', '.join(missing)}.")
    return path


class OcrEngine:
    """Runs Indra OCR on the CPU, one request at a time."""

    def __init__(self, model_dir: Path, threads: int) -> None:
        self._model_dir = model_dir
        self._threads = threads
        self._ocr = None
        self._lock = threading.Lock()
        self.device = "cpu"
        self.version = version("indra-ocr")

    @property
    def model(self) -> str:
        return "Indra OCR line detector and multilingual recognizers, ONNX Runtime on CPU"

    def downloaded(self) -> bool:
        """Whether the models are on disk. Never uses the network and does not load them."""
        try:
            self._fetch(offline=True)
        except OSError:
            return False
        return True

    def download(self) -> None:
        """Fetches the tag this package version pins, once; afterwards no network access is needed."""
        with self._lock:
            self._fetch(offline=False)

    def load(self) -> None:
        with self._lock:
            self._load()

    def read(self, image: Image.Image) -> Reading:
        with self._lock:
            self._load()
            page = self._ocr.ocr(np.asarray(image.convert("L"), dtype=np.uint8))
            lines = []
            for line in page.lines:
                text = line.text.strip()
                if not text:
                    continue
                left, top, right, bottom = (int(v) for v in line.box)
                lines.append(TextLine(text, round(100 * float(line.conf), 1), left, top, right - left, bottom - top))
            return Reading(reading_order(lines))

    def _fetch(self, offline: bool) -> str:
        from indra_ocr import models

        # The math models are left out: an ID card has no formulas.
        allow, ignore = models.download_patterns(math=False)
        options = {
            "repo_id": models.HF_REPO,
            "revision": models.HF_REVISION,
            "cache_dir": str(self._model_dir),
            "allow_patterns": allow,
            "ignore_patterns": ignore,
        }
        try:
            return _complete(snapshot_download(**options, local_files_only=True))
        except OSError:
            if offline:
                raise
        return _complete(snapshot_download(**options))

    def _load(self) -> None:
        if self._ocr is not None:
            return
        path = self._fetch(offline=False)
        import indra_ocr

        # mode="ocr": the input is a picture, never a PDF with a text layer.
        self._ocr = indra_ocr.load(path, threads=self._threads, mode="ocr", math=False)
