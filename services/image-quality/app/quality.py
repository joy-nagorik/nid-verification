"""How good a picture is for OCR, and how much it needs to be enlarged. Pictures are BGR numpy arrays."""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# Sharpness is measured at this width, so that it does not depend on the size of the upload.
MEASURE_WIDTH = 1000
BLURRY = 60.0
DARK = 60.0
BRIGHT = 235.0
LOW_CONTRAST = 30.0
MAX_SCALE = 4


@dataclass(frozen=True)
class Assessment:
    width: int
    height: int
    sharpness: float
    """Variance of the Laplacian at reading size; higher is sharper."""
    brightness: float
    """Mean grey level, 0 to 255."""
    contrast: float
    """Standard deviation of the grey levels."""
    issues: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Plan:
    scale: int
    """1 when the picture is large enough."""
    reason: str


def assess(picture: np.ndarray, min_width: int) -> Assessment:
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    height, width = grey.shape
    factor = MEASURE_WIDTH / width
    sized = cv2.resize(
        grey, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
    )
    sharpness = float(cv2.Laplacian(sized, cv2.CV_64F).var())
    brightness = float(grey.mean())
    contrast = float(grey.std())

    issues = []
    if width < min_width:
        issues.append(f"The image is {width} px wide; text is read best at {min_width} px or more.")
    if sharpness < BLURRY:
        issues.append("The image is blurry. Hold the camera steady and focus on the card.")
    if brightness < DARK:
        issues.append("The image is dark. Use more light.")
    elif brightness > BRIGHT:
        issues.append("The image is very bright. Avoid glare and direct light.")
    if contrast < LOW_CONTRAST:
        issues.append("The image has low contrast; text may be faint.")
    return Assessment(width, height, round(sharpness, 1), round(brightness, 1), round(contrast, 1), issues)


def plan(width: int, min_width: int, target_width: int) -> Plan:
    """The smallest whole scale (2 to 4) that brings a narrow picture to the target width."""
    if width >= min_width:
        return Plan(1, f"{width} px wide is enough for OCR.")
    scale = min(MAX_SCALE, max(2, math.ceil(target_width / width)))
    reason = f"{width} px wide is below {min_width} px; enlarged {scale}× to {width * scale} px."
    if width * scale < min_width:
        reason += " Still small: use a sharper or closer photo."
    return Plan(scale, reason)
