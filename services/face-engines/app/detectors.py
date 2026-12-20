"""The MediaPipe and YuNet face detectors."""

import importlib.metadata
import threading

import cv2
import numpy as np

from . import model_files
from .images import Face, largest_first
from .rotation import FIVE_POINTS


def to_mediapipe(picture: np.ndarray):
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))


class MediaPipeDetector:
    """MediaPipe Face Detector (BlazeFace short range, made for faces within about 2 m of the camera)."""

    id = "mediapipe"
    name = "MediaPipe"
    capabilities = ("detect",)
    model = "BlazeFace short range"
    runtime = "TensorFlow Lite"
    # Keypoints: right eye, left eye, nose tip, mouth centre, right ear, left ear.
    upright_points = ((0, 1), (3,))

    def __init__(self) -> None:
        self.version = importlib.metadata.version("mediapipe")
        self._lock = threading.Lock()
        self._detector = None

    def load(self) -> None:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_files.fetch(model_files.BLAZE_FACE))),
            min_detection_confidence=0.5,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect(self, picture: np.ndarray) -> list[Face]:
        with self._lock:
            result = self._detector.detect(to_mediapipe(picture))
        height, width = picture.shape[:2]
        return largest_first([
            Face(
                d.bounding_box.origin_x,
                d.bounding_box.origin_y,
                d.bounding_box.width,
                d.bounding_box.height,
                float(d.categories[0].score),
                # Keypoints are fractions of the picture size.
                tuple((k.x * width, k.y * height) for k in d.keypoints),
            )
            for d in result.detections
        ])


class YuNetDetector:
    """YuNet through OpenCV."""

    id = "yunet"
    name = "YuNet"
    capabilities = ("detect",)
    model = "YuNet 2023mar"
    # Landmarks: right eye, left eye, nose tip, right mouth corner, left mouth corner.
    upright_points = FIVE_POINTS
    # YuNet is trained for faces up to a few hundred pixels, so large pictures are scaled down.
    MAX_SIDE = 640

    def __init__(self) -> None:
        self.version = cv2.__version__
        self.runtime = f"OpenCV {cv2.__version__}"
        self._lock = threading.Lock()
        self._detector = None

    def load(self) -> None:
        self._detector = cv2.FaceDetectorYN.create(
            str(model_files.fetch(model_files.YUNET)), "", (320, 320), score_threshold=0.6
        )

    def detect(self, picture: np.ndarray) -> list[Face]:
        scale = min(1.0, self.MAX_SIDE / max(picture.shape[:2]))
        small = picture if scale == 1 else cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        with self._lock:
            self._detector.setInputSize((small.shape[1], small.shape[0]))
            _, rows = self._detector.detect(small)
        # Each row: x, y, width, height, five landmark pairs, score.
        return largest_first([
            Face(
                *(float(v) / scale for v in row[:4]),
                confidence=float(row[14]),
                landmarks=tuple((float(row[i]) / scale, float(row[i + 1]) / scale) for i in range(4, 14, 2)),
            )
            for row in (rows if rows is not None else [])
        ])
