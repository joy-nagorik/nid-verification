"""Text lines in the shape the other OCR services use, in reading order."""

from statistics import median
from typing import NamedTuple


class TextLine(NamedTuple):
    text: str
    confidence: float  # 0..100
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0


def reading_order(lines: list[TextLine]) -> list[TextLine]:
    """Rows from top to bottom, each left to right. Boxes whose centres are within half a line height share a row."""
    if not lines:
        return []
    half = 0.5 * median(max(line.height, 1) for line in lines)
    rows: list[list[TextLine]] = []
    centre = 0.0
    for line in sorted(lines, key=lambda l: l.top + l.height / 2):
        middle = line.top + line.height / 2
        if rows and abs(middle - centre) < half:
            rows[-1].append(line)
        else:
            rows.append([line])
            centre = middle
    return [line for row in rows for line in sorted(row, key=lambda l: l.left)]
