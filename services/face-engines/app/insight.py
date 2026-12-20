"""Face comparison with InsightFace (SCRFD detector, ArcFace recognizer)."""

import importlib.metadata
import os
import threading

import cv2
import numpy as np

from . import model_files
from .images import Analysis, Face, largest_first
from .rotation import find_upright_rotation, rotate

MIN_CONFIDENCE = 0.5


class InsightFaceEngine:
    id = "insightface"
    name = "InsightFace"
    capabilities = ("match",)
    model = "buffalo_l: SCRFD 10G detector, ArcFace ResNet50 (WebFace600K)"

    def __init__(self) -> None:
        self.match_threshold = float(os.getenv("INSIGHTFACE_MATCH_THRESHOLD", "0.40"))
        self.no_match_threshold = float(os.getenv("INSIGHTFACE_NO_MATCH_THRESHOLD", "0.25"))
        self.version = importlib.metadata.version("insightface")
        self.runtime = f"ONNX Runtime {importlib.metadata.version('onnxruntime')}"
        self._lock = threading.Lock()
        self._app = None

    def load(self) -> None:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name=str(model_files.fetch_insightface()),
            allowed_modules=["detection", "recognition"],
            # The CPU, like the other libraries, so that timings can be compared.
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_thresh=MIN_CONFIDENCE, det_size=(640, 640))
        self._app = app

    def detect(self, picture: np.ndarray) -> list[Face]:
        with self._lock:
            boxes, points = self._app.det_model.detect(picture, max_num=0)
        return largest_first([
            Face(
                float(box[0]),
                float(box[1]),
                float(box[2] - box[0]),
                float(box[3] - box[1]),
                float(box[4]),
                tuple((float(x), float(y)) for x, y in landmarks),
            )
            for box, landmarks in zip(boxes, points if points is not None else [], strict=False)
        ])

    def analyze(self, picture: np.ndarray) -> Analysis | None:
        """Turns the picture upright and computes the embedding of its largest face. None without a face."""
        picture = self._upright(picture)
        faces = self.detect(picture)

        # A face that fills the frame (close-up selfie, cropped photo) is missed or gets badly placed
        # landmarks, which ruins the similarity score. Retry with a border around the picture.
        height, width = picture.shape[:2]
        if not faces or faces[0].width > width * 0.5 or faces[0].height > height * 0.5:
            padded = cv2.copyMakeBorder(
                picture, height // 2, height // 2, width // 2, width // 2,
                cv2.BORDER_CONSTANT, value=(127, 127, 127),
            )
            if padded_faces := self.detect(padded):
                picture, faces = padded, padded_faces

        if not faces:
            return None
        return Analysis(picture, faces[0], self._embed(picture, faces[0]), len(faces))

    def _upright(self, picture: np.ndarray) -> np.ndarray:
        """Applies the quarter turn that makes the face upright, so sideways photos of a card still work."""
        return rotate(picture, find_upright_rotation(picture, self.detect))

    def _embed(self, picture: np.ndarray, face: Face) -> np.ndarray:
        from insightface.app.common import Face as LibraryFace

        found = LibraryFace(kps=np.array(face.landmarks, dtype=np.float32))
        with self._lock:
            self._app.models["recognition"].get(picture, found)
        embedding = found.embedding
        return embedding / np.linalg.norm(embedding)



def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two L2-normalised embeddings, from -1 to 1."""
    return float(np.dot(a, b))
