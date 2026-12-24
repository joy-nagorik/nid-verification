"""Orus-OCR: Indra's line detector, then one small recognizer for Bangla, English and mixed lines, in ONNX Runtime.

Orus is not a pip package: its Hugging Face repository holds the code (orus/*.py) next to the weights. Both are
downloaded at a pinned revision, so the code that runs cannot change unnoticed.
"""

import os
import sys
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

from .lines import TextLine, reading_order

# The code and the models the reader needs; the PyTorch checkpoint and the fonts are only for training.
FILES = ["orus/*.py", "det.onnx", "orus_rec.onnx", "orus_lm.npz", "orus_pic.onnx", "LICENSE", "README.md"]
# Without these, a download that broke off leaves a folder that looks complete.
REQUIRED = ("orus/ocr.py", "orus/ocr_model.py", "orus/ocr_pic.py", "det.onnx", "orus_rec.onnx", "orus_lm.npz", "orus_pic.onnx")


def _complete(path: str) -> str:
    """The snapshot folder, if it has every file the reader loads."""
    missing = [name for name in REQUIRED if not os.path.isfile(os.path.join(path, name))]
    if missing:
        raise FileNotFoundError(f"{path} has no {', '.join(missing)}.")
    return path


class Reading(NamedTuple):
    lines: list[TextLine]


class OcrEngine:
    """Runs Orus-OCR on the CPU, one request at a time."""

    def __init__(self, repo: str, revision: str, model_dir: Path, threads: int) -> None:
        self._repo = repo
        self._revision = revision
        self._model_dir = model_dir
        self._threads = threads
        self._path: str | None = None
        self._ocr = None
        self._lock = threading.Lock()
        self.device = "cpu"
        self.version = "0.1"

    @property
    def model(self) -> str:
        return f"{self._repo.split('/')[-1]} line recognizer with the Indra OCR line detector, ONNX Runtime on CPU"

    def downloaded(self) -> bool:
        """Whether the code and models are on disk. Never uses the network and does not load them."""
        try:
            self._path = _complete(snapshot_download(**self._options(), local_files_only=True))
        except OSError:
            return False
        return True

    def download(self) -> None:
        """Fetches the pinned revision once; afterwards no network access is needed."""
        with self._lock:
            self._download()

    def load(self) -> None:
        with self._lock:
            self._load()

    def read(self, image: Image.Image) -> Reading:
        with self._lock:
            self._load()
            # Orus takes BGR pixels.
            pixels = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
            result = self._ocr(pixels)
            lines = []
            for line in result["lines"]:
                text = line["text"].strip()
                if not text:
                    continue
                left, top, right, bottom = line["bbox"]
                lines.append(
                    TextLine(
                        text,
                        round(100 * float(line["conf"]), 1),
                        int(left),
                        int(top),
                        int(right - left),
                        int(bottom - top),
                    )
                )
            return Reading(reading_order(lines))

    def _download(self) -> str:
        if self._path is None:
            options = self._options()
            try:
                self._path = _complete(snapshot_download(**options, local_files_only=True))
            except OSError:
                self._path = _complete(snapshot_download(**options))
        return self._path

    def _options(self) -> dict:
        return {
            "repo_id": self._repo,
            "revision": self._revision,
            "cache_dir": str(self._model_dir),
            "allow_patterns": FILES,
        }

    def _load(self) -> None:
        if self._ocr is not None:
            return
        path = self._download()
        # Orus's modules import each other by their bare names (ocr, ocr_model, ocr_pic).
        code = os.path.join(path, "orus")
        if code not in sys.path:
            sys.path.insert(0, code)
        from ocr import OCR  # noqa: PLC0415 - the downloaded Orus code

        # release: the folder with det.onnx, orus_rec.onnx, orus_lm.npz and orus_pic.onnx.
        # No handwriting flag: it needs Orus's training code, and an ID card is printed.
        self._ocr = OCR(release=path, threads=self._threads, hand=False)
