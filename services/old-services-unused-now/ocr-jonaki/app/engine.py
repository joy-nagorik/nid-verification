"""Jonaki 3 reads Bangla (and Latin) text lines; the PP-OCRv6 detector finds the lines. Both run in PaddleOCR."""

import os
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
from PIL import Image

from .lines import TextLine, reading_order

# The model card's names: they tell PaddleOCR how to run the files; the weights come from the folders.
DETECTOR_NAME = "PP-OCRv6_medium_det"
RECOGNIZER_NAME = "PP-OCRv6_small_rec"
# What PaddleOCR loads from each model folder. A gated repository still serves its README to anyone, so a failed
# download can leave a snapshot folder without them.
MODEL_FILES = ("inference.json", "inference.pdiparams", "inference.yml")
# Jonaki 3 can print the honorific ﷺ (it was trained on Islamic books); an ID card never has it.
_HONORIFIC = "\ufdfa"


class Reading(NamedTuple):
    lines: list[TextLine]


class Model(NamedTuple):
    repo: str
    revision: str


class AccessError(RuntimeError):
    """The model is gated and this computer has no Hugging Face access to it."""


def _complete(path: str) -> str:
    """The snapshot folder, if it has every file PaddleOCR loads."""
    missing = [name for name in MODEL_FILES if not os.path.isfile(os.path.join(path, name))]
    if missing:
        raise FileNotFoundError(f"{path} has no {', '.join(missing)}.")
    return path


class OcrEngine:
    """Runs the detector and Jonaki 3 on the CPU, one request at a time."""

    def __init__(self, recognizer: Model, detector: Model, model_dir: Path, side: int, mkldnn: bool) -> None:
        self._recognizer = recognizer
        self._detector = detector
        self._model_dir = model_dir
        self._side = side
        self._mkldnn = mkldnn
        self._paths: tuple[str, str] | None = None
        self._ocr = None
        self._lock = threading.Lock()
        self.device = "cpu"
        self.version = "3"

    @property
    def model(self) -> str:
        return f"Jonaki 3 Bangla text recognizer with the {DETECTOR_NAME} line detector, PaddleOCR on CPU"

    def downloaded(self) -> bool:
        """Whether both models are on disk. Never uses the network and does not load them."""
        try:
            self._paths = (self._fetch(self._detector, offline=True), self._fetch(self._recognizer, offline=True))
        except OSError:
            return False
        return True

    def download(self) -> None:
        """Fetches the pinned revisions once; afterwards no network access is needed."""
        with self._lock:
            self._download()

    def load(self) -> None:
        with self._lock:
            self._load()

    def read(self, image: Image.Image) -> Reading:
        with self._lock:
            self._load()
            # PaddleOCR takes BGR pixels.
            pixels = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
            result = self._ocr.predict(pixels)[0]
            lines = []
            for text, score, polygon in zip(result["rec_texts"], result["rec_scores"], result["rec_polys"]):
                text = text.replace(_HONORIFIC, "").strip()
                if not text:
                    continue
                points = np.asarray(polygon).reshape(-1, 2)
                left, top = points.min(axis=0)
                right, bottom = points.max(axis=0)
                lines.append(
                    TextLine(
                        text,
                        round(100 * float(score), 1),
                        int(left),
                        int(top),
                        int(right - left),
                        int(bottom - top),
                    )
                )
            return Reading(reading_order(lines))

    def _download(self) -> tuple[str, str]:
        if self._paths is None:
            self._paths = (self._fetch(self._detector, offline=False), self._fetch(self._recognizer, offline=False))
        return self._paths

    def _fetch(self, model: Model, offline: bool) -> str:
        options = {"repo_id": model.repo, "revision": model.revision, "cache_dir": str(self._model_dir)}
        try:
            return _complete(snapshot_download(**options, local_files_only=True))
        except OSError:
            if offline:
                raise
        try:
            return _complete(snapshot_download(**options))
        except (GatedRepoError, RepositoryNotFoundError) as error:
            raise AccessError(
                f"{model.repo} is gated on Hugging Face. Ask for access at https://huggingface.co/{model.repo} "
                "while logged in, then download again with HF_TOKEN set to a token of that account."
            ) from error

    def _load(self) -> None:
        if self._ocr is not None:
            return
        detector, recognizer = self._download()
        # No check of the model hosts at start-up, and PaddleX's own files stay in the models folder.
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(self._model_dir / "paddlex"))
        from paddleocr import PaddleOCR

        self._ocr = PaddleOCR(
            text_detection_model_name=DETECTOR_NAME,
            text_detection_model_dir=detector,
            text_recognition_model_name=RECOGNIZER_NAME,
            text_recognition_model_dir=recognizer,
            # A cropped, upright card: no page unwarping or rotation models.
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            # From the model card: the detector at 1280 px reads as well as at full size with half the memory.
            text_det_limit_type="max",
            text_det_limit_side_len=self._side,
            # From the model card: the PP-OCRv6 detector fails with oneDNN under PaddlePaddle 3.3.
            enable_mkldnn=self._mkldnn,
            device="cpu",
        )
