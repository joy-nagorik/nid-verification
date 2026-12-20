"""Active liveness: did the person follow the instructions in front of the camera?"""

import importlib.metadata
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import model_files
from .detectors import to_mediapipe

STRAIGHT, BLINK, TURN_LEFT, TURN_RIGHT = "straight", "blink", "turn_left", "turn_right"
STEPS = (STRAIGHT, BLINK, TURN_LEFT, TURN_RIGHT)

MIN_FRAMES = 5
MIN_FACE_SHARE = 0.8
MAX_CROWD_SHARE = 0.2
STRAIGHT_YAW = 12.0
TURN_YAW = 20.0
# Eye blink blendshape, from 0 (open) to 1 (closed).
EYES_OPEN = 0.3
EYES_CLOSED = 0.5


@dataclass(frozen=True)
class Signals:
    """What one camera frame shows."""

    faces: int
    yaw: float = 0.0
    """Head turn in degrees; positive when the person turns to their own left."""
    blink: float = 0.0
    """How closed the more open eye is, so that a wink does not count."""


@dataclass(frozen=True)
class StepOutcome:
    id: str
    passed: bool
    detail: str
    frames: int
    frames_with_face: int
    best_frame: int | None
    """Index, within the step's frames, of the frame that shows the action best."""


def _blinked(blinks: Sequence[float]) -> bool:
    """Eyes open, then closed, then open again, in that order."""
    stage = 0
    for value in blinks:
        if (stage == 0 and value < EYES_OPEN) or (stage == 1 and value > EYES_CLOSED):
            stage += 1
        elif stage == 2 and value < EYES_OPEN:
            return True
    return False


def judge_step(step: str, frames: Sequence[Signals]) -> StepOutcome:
    seen = [(i, f) for i, f in enumerate(frames) if f.faces > 0]
    best: int | None = None
    if seen:
        key = {
            STRAIGHT: lambda item: -abs(item[1].yaw),
            BLINK: lambda item: item[1].blink,
            TURN_LEFT: lambda item: item[1].yaw,
            TURN_RIGHT: lambda item: -item[1].yaw,
        }[step]
        best = max(seen, key=key)[0]

    def outcome(passed: bool, detail: str) -> StepOutcome:
        return StepOutcome(step, passed, detail, len(frames), len(seen), best)

    if len(frames) < MIN_FRAMES:
        return outcome(False, f"Only {len(frames)} frames were captured; at least {MIN_FRAMES} are needed.")
    if len(seen) < len(frames) * MIN_FACE_SHARE:
        return outcome(False, f"A face was visible in only {len(seen)} of {len(frames)} frames.")
    if sum(f.faces > 1 for f in frames) > len(frames) * MAX_CROWD_SHARE:
        return outcome(False, "More than one face was visible.")

    yaws = [f.yaw for _, f in seen]
    if step == STRAIGHT:
        count = sum(abs(y) <= STRAIGHT_YAW for y in yaws)
        return outcome(count >= 3, f"Facing the camera in {count} frames.")
    if step == BLINK:
        passed = _blinked([f.blink for _, f in seen])
        return outcome(passed, "A blink was seen." if passed else "No full blink was seen.")
    turned = max(yaws) if step == TURN_LEFT else -min(yaws)
    side = "left" if step == TURN_LEFT else "right"
    count = sum((y if step == TURN_LEFT else -y) >= TURN_YAW for y in yaws)
    return outcome(
        count >= 2,
        f"Turned {max(turned, 0):.0f}° to the {side} (needs {TURN_YAW:.0f}° in at least 2 frames).",
    )


def yaw_degrees(matrix: np.ndarray) -> float:
    """Head turn from MediaPipe's facial transformation matrix (x right, y up, z towards the camera)."""
    return math.degrees(math.atan2(matrix[0][2], matrix[2][2]))


class FaceLandmarkerEngine:
    id = "face-landmarker"
    name = "MediaPipe Face Landmarker"
    capabilities = ("active",)
    model = "Face Landmarker (face mesh with blendshapes and head pose)"
    runtime = "TensorFlow Lite"
    thumbnail_quality = 88
    judge = staticmethod(judge_step)

    def __init__(self) -> None:
        self.version = importlib.metadata.version("mediapipe")
        self._lock = threading.Lock()
        self._landmarker = None

    def load(self) -> None:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_files.fetch(model_files.FACE_LANDMARKER))),
            num_faces=2,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def read(self, picture: np.ndarray) -> Signals:
        with self._lock:
            result = self._landmarker.detect(to_mediapipe(picture))
        if not result.face_landmarks:
            return Signals(0)
        scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
        return Signals(
            faces=len(result.face_landmarks),
            yaw=yaw_degrees(result.facial_transformation_matrixes[0]),
            blink=min(scores["eyeBlinkLeft"], scores["eyeBlinkRight"]),
        )
