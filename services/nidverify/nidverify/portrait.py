"""Finds the printed portrait and the signature under it, starting from the detected face (port of PortraitLocator.cs).

The signature is located by its pen strokes, and the portrait is then ended above it, so the two never overlap.

The C# code computes rectangles in float32 (RectangleF), so this port does too (numpy float32 scalars, `F32`),
which keeps the same pixel edges when a value falls close to a whole number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .imaging import clamp, luminance, rect_f, rect_f_from_ltrb, resize
from .models import PortraitRegions, Rect, RectF

F32 = np.float32

# The area around the face is resized to this face width, so the pixel limits below hold at any resolution.
WORKING_FACE_WIDTH = 160

# Distances below are fractions of the face width (w) or height (h).
PHOTO_SIDE_MARGIN = F32(0.35)
SIGNATURE_MIN_WIDTH = F32(0.25)
SIGNATURE_MAX_HEIGHT = F32(0.65)


@dataclass(frozen=True)
class _Blob:
    left: int
    top: int
    right: int
    bottom: int
    pixels: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def union(self, o: _Blob) -> _Blob:
        return _Blob(
            min(self.left, o.left), min(self.top, o.top), max(self.right, o.right), max(self.bottom, o.bottom),
            self.pixels + o.pixels,
        )


@dataclass(frozen=True)
class _Face:
    """The face in working coordinates, in float32 like RectangleF."""

    x: np.float32
    y: np.float32
    width: np.float32
    height: np.float32

    @property
    def right(self) -> np.float32:
        return self.x + self.width

    @property
    def bottom(self) -> np.float32:
        return self.y + self.height


class _Found:
    """8-connected areas of ink: the blobs in the order the C# flood fill finds them, and a label per pixel."""

    def __init__(self, blobs: list[_Blob], labels: np.ndarray):
        self.blobs = blobs
        # 0 for no blob, k + 1 for blobs[k].
        self.labels = labels


def _dark_share(gray: np.ndarray, y: int, left: int, right: int, limit: int) -> float:
    """Share of a row, between two columns, that is darker than the limit."""
    dark = int(np.count_nonzero(gray[y, left:right] < limit)) if right > left else 0
    return dark / max(1, right - left)


def locate(card: Image.Image, face: RectF) -> PortraitRegions:
    fx, fy, fw, fh = F32(face.x), F32(face.y), F32(face.width), F32(face.height)
    area = clamp(
        rect_f(fx - fw * F32(0.8), fy - fh * F32(0.55), fw * F32(2.6), fh * F32(2.8)), card.width, card.height
    )
    scale = F32(WORKING_FACE_WIDTH) / max(F32(1), fw)

    pixels = luminance(np.asarray(card.convert("RGB")))[area.top : area.bottom, area.left : area.right]
    gray = resize(
        pixels,
        max(1, int(np.rint(F32(area.width) * scale))),
        max(1, int(np.rint(F32(area.height) * scale))),
        "bicubic",
    )

    # The face in working coordinates.
    f = _Face((fx - F32(area.x)) * scale, (fy - F32(area.y)) * scale, fw * scale, fh * scale)
    paper = _paper_level(gray, int(f.bottom))

    # Pen ink is far darker than the printed background curves, so the darkest strokes show where the
    # signature is. In a dim or faded picture they are only fragments of it, so it is then extended along
    # the line with paler strokes. Without any dark strokes, the pale ones are searched directly.
    pale_ink = min(140, int(paper * 0.58))
    dark_ink = min(95, int(paper * 0.4))
    core = _find_signature(gray, f, dark_ink, _dark_clothing(gray, f, pale_ink))
    signature = (
        _find_signature(gray, f, pale_ink, None)
        if core is None
        else _extend(core, gray, f, pale_ink, (dark_ink + pale_ink) // 2)
    )
    top, bottom = _photo_extent(gray, f, paper, signature)

    def to_card(left, y0, right, y1) -> Rect:
        return clamp(
            rect_f_from_ltrb(
                F32(area.x) + F32(left) / scale,
                F32(area.y) + F32(y0) / scale,
                F32(area.x) + F32(right) / scale,
                F32(area.y) + F32(y1) / scale,
            ),
            card.width,
            card.height,
        )

    photo = to_card(f.x - f.width * PHOTO_SIDE_MARGIN, top, f.right + f.width * PHOTO_SIDE_MARGIN, bottom)
    if signature is None:
        return PortraitRegions(photo, None)

    # Wider at the sides: thin pale ends of the first and last letters can fall below the ink limit.
    pad_x = f.width * F32(0.13)
    pad_y = f.height * F32(0.04)
    cropped = to_card(
        F32(signature.left) - pad_x,
        max(F32(signature.top) - pad_y, bottom),
        F32(signature.right) + pad_x,
        F32(signature.bottom) + pad_y,
    )
    return PortraitRegions(photo, cropped)


def _paper_level(gray: np.ndarray, from_row: int) -> int:
    """Brightness of the blank card, taken from the bright end of the area below the face."""
    height = gray.shape[0]
    rows = gray[min(max(from_row, 0), height - 1) :]
    histogram = np.bincount(rows.ravel(), minlength=256)
    total = rows.size

    level = 255
    seen = 0
    while level > 0:
        seen += int(histogram[level])
        if seen >= total * 0.2:
            break
        level -= 1
    return level


def _find_signature(gray: np.ndarray, face: _Face, ink_limit: int, excluded: np.ndarray | None) -> _Blob | None:
    """The group of pen strokes below the face that has the most ink, or None."""
    w = face.width
    h = face.height
    strokes = [blob for blob, _ in _strokes(gray, face, ink_limit, excluded)[0]]

    best = None
    for s in _merge(strokes, _letter_gap(face), int(h * F32(0.07))):
        centre = F32(s.left + s.right) / F32(2)
        if (
            s.width >= w * SIGNATURE_MIN_WIDTH
            and s.height >= h * F32(0.05)
            and s.height <= h * SIGNATURE_MAX_HEIGHT
            and s.pixels <= s.width * s.height * 0.5
            # Centred under the portrait, which excludes the text fields beside it.
            and centre >= face.x - w * F32(0.3)
            and centre <= face.right + w * F32(0.3)
        ):
            # MaxBy keeps the first of equal ones.
            if best is None or s.pixels > best.pixels:
                best = s
    return best


def _strokes(
    gray: np.ndarray, face: _Face, ink_limit: int, excluded: np.ndarray | None
) -> tuple[list[tuple[_Blob, int]], _Found | None]:
    """Areas of ink below the face that could be part of handwriting, each with its index in the search result."""
    w = face.width
    h = face.height
    search_top = _search_top(face)
    if search_top >= gray.shape[0] - 2:
        return [], None

    found = _blobs(gray, search_top, ink_limit, excluded)
    kept = []
    for index, b in enumerate(found.blobs):
        if (
            b.pixels >= 8
            # Ink running in from above belongs to the portrait (neck, clothes).
            and b.top > search_top
            # Card borders and ruled lines.
            and b.width < w * F32(1.7)
            and not (b.height <= 5 and b.width > w * F32(0.3))
            # Solid areas are not handwriting.
            and not (b.pixels > w * h * F32(0.015) and b.pixels > b.width * b.height * 0.6)
        ):
            kept.append((b, index))
    return kept, found


def _letter_gap(face: _Face) -> int:
    return int(face.width * F32(0.22))


def _extend(core: _Blob, gray: np.ndarray, face: _Face, pale_ink: int, mid_ink: int) -> _Blob:
    """
    Adds paler strokes that continue the signature sideways. A stroke must stay within about the same
    line and be partly fairly dark, which keeps out background curves that wander above or below it.
    """
    reach = F32(core.height) * F32(0.35)
    strokes, found = _strokes(gray, face, pale_ink, None)
    # Pixels darker than mid_ink, per blob.
    dark = np.bincount(found.labels[gray < mid_ink], minlength=len(found.blobs) + 1) if found is not None else None
    candidates = [
        blob
        for blob, index in strokes
        if blob.top >= F32(core.top) - reach
        and blob.bottom <= F32(core.bottom) + reach
        and int(dark[index + 1]) >= blob.pixels * 0.15
    ]

    gap = _letter_gap(face)
    signature = core
    while True:
        nxt = next(
            (i for i, c in enumerate(candidates) if c.left - signature.right <= gap and signature.left - c.right <= gap),
            -1,
        )
        if nxt < 0:
            break
        signature = signature.union(candidates[nxt])
        del candidates[nxt]

    return signature if signature.width <= face.width * F32(1.7) else core


def _search_top(face: _Face) -> int:
    return int(face.bottom + face.height * F32(0.1))


def _dark_clothing(gray: np.ndarray, face: _Face, ink_limit: int) -> np.ndarray:
    """
    Pixels of solid dark areas that run down from the portrait (suit, tie). Looked at with only darker
    ink, their folds and highlights can break into pieces that resemble handwriting.
    """
    mask = np.zeros(gray.shape, dtype=bool)
    search_top = _search_top(face)
    if search_top >= gray.shape[0]:
        return mask

    found = _blobs(gray, search_top, ink_limit, None)
    for index, blob in enumerate(found.blobs):
        if blob.top > search_top or blob.pixels < blob.width * blob.height * 0.3:
            continue
        mask |= found.labels == index + 1
    return mask


def _merge(blobs: list[_Blob], gap_x: int, gap_y: int) -> list[_Blob]:
    """Joins strokes that are close together (letters, dots) into groups."""
    groups = list(blobs)
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(groups):
            j = len(groups) - 1
            while j > i:
                a, b = groups[i], groups[j]
                if not (b.left - a.right > gap_x or a.left - b.right > gap_x) and not (
                    b.top - a.bottom > gap_y or a.top - b.bottom > gap_y
                ):
                    groups[i] = a.union(b)
                    del groups[j]
                    changed = True
                j -= 1
            i += 1
    return groups


def _blobs(gray: np.ndarray, from_row: int, ink_limit: int, excluded: np.ndarray | None) -> _Found:
    """
    8-connected areas of ink at or below `from_row`, in the order the C# flood fill finds them (by their first
    pixel in reading order). Excluded pixels are neither ink nor connect anything. Found by joining runs of ink.
    """
    height, width = gray.shape
    labels = np.zeros(gray.shape, dtype=np.int32)
    if from_row >= height:
        return _Found([], labels)
    ink = gray[from_row:] < ink_limit
    if excluded is not None:
        ink &= ~excluded[from_row:]

    padded = np.zeros((ink.shape[0], width + 2), dtype=np.int8)
    padded[:, 1:-1] = ink
    step = np.diff(padded, axis=1)
    run_rows, run_starts = np.nonzero(step == 1)
    _, run_ends = np.nonzero(step == -1)
    count = len(run_rows)
    if count == 0:
        return _Found([], labels)

    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    row_first = np.searchsorted(run_rows, np.arange(ink.shape[0] + 1))
    for row in range(1, ink.shape[0]):
        lo, hi = row_first[row], row_first[row + 1]
        plo, phi = row_first[row - 1], row_first[row]
        if lo == hi or plo == phi:
            continue
        above_starts = run_starts[plo:phi]
        above_ends = run_ends[plo:phi]
        for r in range(lo, hi):
            # Runs above that touch this one, diagonals included.
            first = plo + int(np.searchsorted(above_ends, run_starts[r], side="left"))
            last = plo + int(np.searchsorted(above_starts, run_ends[r], side="right"))
            for q in range(first, last):
                a, b = find(r), find(q)
                if a != b:
                    # The root is the earliest run, which holds the blob's first pixel.
                    parent[max(a, b)] = min(a, b)

    roots = np.array([find(i) for i in range(count)])
    order = {root: k for k, root in enumerate(sorted(set(roots.tolist())))}
    lefts: dict[int, int] = {}
    tops: dict[int, int] = {}
    rights: dict[int, int] = {}
    bottoms: dict[int, int] = {}
    sizes: dict[int, int] = {}
    for i in range(count):
        k = order[int(roots[i])]
        y = int(run_rows[i]) + from_row
        s, e = int(run_starts[i]), int(run_ends[i])
        labels[y, s:e] = k + 1
        if k in sizes:
            lefts[k] = min(lefts[k], s)
            rights[k] = max(rights[k], e)
            bottoms[k] = y + 1
            sizes[k] += e - s
        else:
            lefts[k], tops[k], rights[k], bottoms[k], sizes[k] = s, y, e, y + 1, e - s
    blobs = [_Blob(lefts[k], tops[k], rights[k], bottoms[k], sizes[k]) for k in range(len(order))]
    return _Found(blobs, labels)


def _photo_extent(gray: np.ndarray, face: _Face, paper: int, signature: _Blob | None) -> tuple[np.float32, np.float32]:
    """
    Where the portrait starts and ends: the blank rows above the hair, and the lowest picture content
    under the face, kept within what is plausible for an ID photo.
    """
    height, width = gray.shape
    h = face.height
    left = min(max(int(face.x - face.width * F32(0.2)), 0), width - 1)
    right = min(max(int(face.right + face.width * F32(0.2)), left + 1), width)
    content_limit = paper - 45

    def blank_row(start: int, to: int, step: int) -> int | None:
        """First row of a run of blank rows, walking away from the face."""
        run = 0
        y = start
        while 0 <= y < height and (to - y) * step >= 0:
            run = run + 1 if _dark_share(gray, y, left, right, content_limit) < 0.07 else 0
            if run == 4:
                return y - 3 * step
            y += step
        return None

    highest = face.y - h * F32(0.35)
    blank_above = blank_row(int(face.y), int(highest), -1)
    if blank_above is not None:
        low, high = highest, face.y - h * F32(0.15)
        if low > high:
            raise ValueError(f"'{low}' cannot be greater than {high}.")
        top = min(max(F32(blank_above) - h * F32(0.08), low), high)
    else:
        top = face.y - h * F32(0.3)

    shortest = face.bottom + h * F32(0.18)
    longest = face.bottom + h * F32(0.45)
    if signature is not None:
        longest = min(longest, F32(signature.top - 2))

    # Searching upwards from the limit ignores gaps inside the picture, such as under a light collar.
    lowest = min(int(longest), height - 1)
    while lowest > face.bottom and (
        _dark_share(gray, lowest, left, right, content_limit) < 0.07
        or _dark_share(gray, lowest - 1, left, right, content_limit) < 0.07
    ):
        lowest -= 1

    bottom = min(max(F32(lowest + 1) + h * F32(0.02), shortest), max(longest, face.bottom))
    return top, bottom
