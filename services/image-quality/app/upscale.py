"""Enlarging pictures with OpenCV's super-resolution models, or classic resampling."""

import threading

import cv2
import numpy as np

from . import model_files

MODELS = ("edsr", "fsrcnn", "lanczos")

# EDSR needs seconds per megapixel on a CPU; above this many input pixels the fast model is used instead.
EDSR_MAX_PIXELS = 1_000_000


class Upscaler:
    """Loads each model the first time it is needed and keeps it. One picture at a time per model."""

    def __init__(self) -> None:
        self._models: dict[tuple[str, int], cv2.dnn_superres.DnnSuperResImpl] = {}
        self._lock = threading.Lock()

    def choose(self, model: str, picture: np.ndarray) -> str:
        height, width = picture.shape[:2]
        return "fsrcnn" if model == "edsr" and width * height > EDSR_MAX_PIXELS else model

    def enlarge(self, picture: np.ndarray, scale: int, model: str) -> np.ndarray:
        if model == "lanczos":
            larger = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            # Mild unsharp mask, since resampling softens edges.
            blurred = cv2.GaussianBlur(larger, (0, 0), 1.0)
            return cv2.addWeighted(larger, 1.4, blurred, -0.4, 0)
        with self._lock:
            return self._get(model, scale).upsample(picture)

    def _get(self, model: str, scale: int) -> "cv2.dnn_superres.DnnSuperResImpl":
        key = (model, scale)
        if key not in self._models:
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(str(model_files.fetch(model_files.MODELS[key])))
            sr.setModel(model, scale)
            self._models[key] = sr
        return self._models[key]
