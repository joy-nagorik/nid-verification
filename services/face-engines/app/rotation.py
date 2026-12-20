"""Finding the quarter turn that makes the main face upright (FaceAiSharp service's FindUprightRotation)."""

from collections.abc import Callable, Sequence

import cv2
import numpy as np

from .images import Face

# Clockwise degrees, in the order they are tried.
_TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}

# Landmark indices of the eyes and the mouth. SCRFD, InsightFace and YuNet give left eye, right eye, nose,
# left mouth corner, right mouth corner (or the mirror of it, which does not matter here).
FIVE_POINTS = ((0, 1), (3, 4))


def rotate(picture: np.ndarray, degrees: int) -> np.ndarray:
    """Turns a picture clockwise by 0, 90, 180 or 270 degrees."""
    return picture if degrees == 0 else cv2.rotate(picture, _TURNS[degrees])


def is_upright(face: Face, points: tuple[Sequence[int], Sequence[int]] = FIVE_POINTS) -> bool:
    """The mouth is below the eyes, more than it is beside them."""
    eyes, mouth = points
    p = face.landmarks
    if len(p) <= max(*eyes, *mouth):
        return False
    eye_x = sum(p[i][0] for i in eyes) / len(eyes)
    eye_y = sum(p[i][1] for i in eyes) / len(eyes)
    mouth_x = sum(p[i][0] for i in mouth) / len(mouth)
    mouth_y = sum(p[i][1] for i in mouth) / len(mouth)
    return mouth_y - eye_y > abs(mouth_x - eye_x)


def find_upright_rotation(
    picture: np.ndarray,
    detect: Callable[[np.ndarray], list[Face]],
    points: tuple[Sequence[int], Sequence[int]] = FIVE_POINTS,
) -> int:
    """The clockwise quarter turn (0, 90, 180 or 270) that makes the largest face upright.

    Kept as is when the largest face is already upright with confidence 0.7 or more. Otherwise each turn is
    tried, and one wins only when its best upright face is more than 0.05 more confident than the best so far.
    """
    as_is = detect(picture)
    if as_is and as_is[0].confidence >= 0.7 and is_upright(as_is[0], points):
        return 0

    best, best_score = 0, max((f.confidence for f in as_is if is_upright(f, points)), default=0.0)
    for degrees in _TURNS:
        score = max((f.confidence for f in detect(rotate(picture, degrees)) if is_upright(f, points)), default=0.0)
        if score > best_score + 0.05:
            best, best_score = degrees, score
    return best
