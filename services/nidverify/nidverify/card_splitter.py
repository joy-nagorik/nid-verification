"""Finds the two sides of the card in one image (port of CardSplitter.cs).

Such as a scan or a PDF page with the front and back stacked or side by side. They must be separated by a plain
gap, which is what keeps a single card from being cut in two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from .imaging import clamp, luminance, rect_f, resize
from .models import Rect, RectF

F32 = np.float32

# Width of an ID-1 card divided by its height is 1.586; photos and crops vary.
MIN_CARD_RATIO = 1.25
MAX_CARD_RATIO = 2.1

# A row or column whose brightness varies less than this is background.
PLAIN_DEVIATION = 10

# The gap is looked for in this middle part of the content, as a fraction of it.
GAP_SEARCH_FROM = 0.3

WORKING_SIZE = 800


@dataclass(frozen=True)
class _Box:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height


def split(image: Image.Image, face: RectF | None) -> tuple[Rect, Rect] | None:
    """
    The front and back, in the image's coordinates; None if the image does not hold both sides.
    The front is the side with the face; without one, the first side (top or left).
    """
    scale = min(1, WORKING_SIZE / max(image.width, image.height))
    luma = _luminance(image, scale)

    everything = _content(luma, _Box(0, 0, luma.shape[1], luma.shape[0]))
    if everything is None:
        return None

    ratio = everything.width / everything.height
    if ratio < 1.2:
        halves = _split_across(luma, everything, vertical=False)
    elif ratio > 2.4:
        halves = _split_across(luma, everything, vertical=True)
    else:
        halves = None
    if halves is None:
        return None
    first, second = halves

    a = _to_image(first, scale, image.width, image.height)
    b = _to_image(second, scale, image.width, image.height)
    if face is not None:
        # Point.Round: each coordinate rounded half to even, in float32.
        cx = F32(face.x) + F32(face.width) / F32(2)
        cy = F32(face.y) + F32(face.height) / F32(2)
        if b.contains(int(np.rint(cx)), int(np.rint(cy))):
            return b, a

    return a, b


def _split_across(luma: np.ndarray, everything: _Box, vertical: bool) -> tuple[_Box, _Box] | None:
    """Tries each plain gap from the middle outwards; both parts must be shaped like a card."""
    length = everything.width if vertical else everything.height
    start_at = int(length * GAP_SEARCH_FROM)
    end_at = length - start_at

    plain = [False] * length
    if end_at > start_at:
        if vertical:
            columns = luma[everything.y : everything.bottom, everything.x + start_at : everything.x + end_at]
            deviations = _deviations(columns, axis=0)
        else:
            rows = luma[everything.y + start_at : everything.y + end_at, everything.x : everything.right]
            deviations = _deviations(rows, axis=1)
        for i, d in enumerate(deviations):
            plain[start_at + i] = d < PLAIN_DEVIATION

    gaps: list[tuple[int, int]] = []
    i = start_at
    while i < end_at:
        if plain[i]:
            start = i
            while i < end_at and plain[i]:
                i += 1
            gaps.append((start, i))
        i += 1

    # Stable, like OrderBy; C# integer division (all values are positive here).
    for start, end in sorted(gaps, key=lambda g: abs((g[0] + g[1]) // 2 - length // 2)):
        if vertical:
            first = replace(everything, width=start)
            second = _Box(everything.x + end, everything.y, everything.right - everything.x - end, everything.height)
        else:
            first = replace(everything, height=start)
            second = _Box(everything.x, everything.y + end, everything.width, everything.bottom - everything.y - end)

        a = _content(luma, first)
        b = _content(luma, second) if a is not None else None
        if a is not None and b is not None and _is_card(a) and _is_card(b):
            return a, b

    return None


def _is_card(box: _Box) -> bool:
    ratio = box.width / box.height
    return MIN_CARD_RATIO <= ratio <= MAX_CARD_RATIO and box.height >= 40


def _content(luma: np.ndarray, box: _Box) -> _Box | None:
    """The part of the box that is not plain background; None if it is all background."""
    region = luma[box.y : box.bottom, box.x : box.right]
    # Rows over the box's width and columns over its full height, as in C#.
    plain_rows = [d < PLAIN_DEVIATION for d in _deviations(region, axis=1)] if box.width > 0 else [True] * box.height
    plain_columns = [d < PLAIN_DEVIATION for d in _deviations(region, axis=0)] if box.height > 0 else [True] * box.width

    top = box.y
    while top < box.bottom and plain_rows[top - box.y]:
        top += 1
    bottom = box.bottom
    while bottom > top and plain_rows[bottom - 1 - box.y]:
        bottom -= 1
    left = box.x
    while left < box.right and plain_columns[left - box.x]:
        left += 1
    right = box.right
    while right > left and plain_columns[right - 1 - box.x]:
        right -= 1

    return None if bottom - top < 8 or right - left < 8 else _Box(left, top, right - left, bottom - top)


def _deviations(values: np.ndarray, axis: int) -> list[float]:
    """
    Standard deviation of the brightness along each row (axis 1) or column (axis 0). The sums of bytes and their
    squares are whole numbers well within a double, so they are exact in any order, as in the C# loop.
    """
    count = values.shape[axis]
    if count <= 1:
        return [0.0] * values.shape[1 - axis]
    wide = values.astype(np.int64)
    sums = wide.sum(axis=axis).tolist()
    squares = (wide * wide).sum(axis=axis).tolist()
    result = []
    for total, square in zip(sums, squares, strict=True):
        mean = total / count
        result.append(math.sqrt(max(0.0, square / count - mean * mean)))
    return result


def _luminance(image: Image.Image, scale: float) -> np.ndarray:
    gray = luminance(np.asarray(image.convert("RGB")))
    if scale < 1:
        gray = resize(gray, max(1, int(image.width * scale)), max(1, int(image.height * scale)), "bicubic")
    return gray


def _to_image(box: _Box, scale: float, width: int, height: int) -> Rect:
    return clamp(rect_f(box.x / scale, box.y / scale, box.width / scale, box.height / scale), width, height)
