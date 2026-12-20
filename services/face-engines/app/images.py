"""Decoding images and cutting face thumbnails. Pictures are numpy arrays in BGR order, as OpenCV uses."""

import base64
import io
import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps


class ImageError(ValueError):
    """A problem with the given picture."""


@dataclass(frozen=True)
class Face:
    """A detected face in pixel coordinates of the analysed picture."""

    left: float
    top: float
    width: float
    height: float
    confidence: float
    landmarks: tuple[tuple[float, float], ...] = ()

    @property
    def area(self) -> float:
        return self.width * self.height

    def shifted(self, dx: float, dy: float) -> "Face":
        return Face(
            self.left + dx,
            self.top + dy,
            self.width,
            self.height,
            self.confidence,
            tuple((x + dx, y + dy) for x, y in self.landmarks),
        )


@dataclass(frozen=True)
class Analysis:
    """The largest face of a picture, ready to compare."""

    picture: np.ndarray
    """The picture the face refers to (upright; for InsightFace with a border if one was needed)."""
    face: Face
    embedding: np.ndarray
    faces_detected: int


def largest_first(faces: list[Face]) -> list[Face]:
    return sorted(faces, key=lambda f: f.area, reverse=True)


def decode(data: bytes, max_pixels: int, max_side: int | None = 3000) -> np.ndarray:
    """Validates and decodes a picture in memory, applying EXIF orientation and, unless ``max_side`` is None,
    bounding its size."""
    if not data:
        raise ImageError("The image file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            # The size comes from the header, so this runs before the pixels are decoded.
            if image.width * image.height > max_pixels:
                raise ImageError(f"The image exceeds {max_pixels // 1_000_000} megapixels.")
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except ImageError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ImageError("The file is not a supported image.") from error
    if max_side is not None:
        upright.thumbnail((max_side, max_side))
    return cv2.cvtColor(np.asarray(upright), cv2.COLOR_RGB2BGR)


def bicubic(x: np.ndarray) -> np.ndarray:
    """The bicubic kernel of ImageSharp (Keys, a = -0.5)."""
    x = np.abs(x)
    near = (1.5 * x - 2.5) * x * x + 1
    far = ((-0.5 * x + 2.5) * x - 4) * x + 2
    return np.where(x <= 1, near, np.where(x < 2, far, 0.0))


def _kernel_map(source: int, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Source indices and weights of each target pixel, as ImageSharp's ResizeKernelMap computes them: the
    kernel is widened by the ratio when shrinking, cut at the edges and normalised."""
    ratio = source / target
    scale = max(ratio, 1.0)
    radius = math.ceil(scale * 2)
    centers = (np.arange(target) + 0.5) * ratio - 0.5
    lefts = np.maximum(np.ceil(centers - radius), 0).astype(int)
    rights = np.minimum(np.floor(centers + radius), source - 1).astype(int)
    taps = int((rights - lefts).max()) + 1
    indices = lefts[:, None] + np.arange(taps)[None, :]
    weights = bicubic((indices - centers[:, None]) / scale) * (indices <= rights[:, None])
    sums = weights.sum(axis=1, keepdims=True)
    weights = np.where(sums > 0, weights / np.where(sums == 0, 1, sums), weights)
    return np.minimum(indices, source - 1), weights.astype(np.float32)


def resize(picture: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bicubic resize as ImageSharp does it (FaceAiSharp's default): separable, in floating point, with the
    filter widened when shrinking."""
    if (width, height) == (picture.shape[1], picture.shape[0]):
        return picture
    columns, column_weights = _kernel_map(picture.shape[1], width)
    rows, row_weights = _kernel_map(picture.shape[0], height)
    source = picture.astype(np.float32)
    across = np.zeros((picture.shape[0], width, picture.shape[2]), dtype=np.float32)
    for tap in range(columns.shape[1]):
        across += source[:, columns[:, tap]] * column_weights[None, :, tap, None]
    del source
    result = np.zeros((height, width, picture.shape[2]), dtype=np.float32)
    for tap in range(rows.shape[1]):
        result += across[rows[:, tap]] * row_weights[:, tap, None, None]
    return np.round(np.clip(result, 0, 255)).astype(np.uint8)


def jpeg_data_url(picture: np.ndarray, max_side: int = 400, quality: int = 88) -> str:
    scale = max_side / max(picture.shape[:2])
    if scale < 1:
        picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, encoded = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def face_thumbnail(picture: np.ndarray, face: Face, margin: float = 0.125) -> str:
    """The face with ``margin`` of its size added on each side."""
    height, width = picture.shape[:2]
    left = min(max(int(face.left - face.width * margin), 0), width - 1)
    top = min(max(int(face.top - face.height * margin), 0), height - 1)
    right = min(max(int(np.ceil(face.left + face.width * (1 + margin))), left + 1), width)
    bottom = min(max(int(np.ceil(face.top + face.height * (1 + margin))), top + 1), height)
    return jpeg_data_url(picture[top:bottom, left:right])
