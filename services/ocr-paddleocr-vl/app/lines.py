"""Turns the model's output into text lines, matching the other OCR services."""

import re
from collections.abc import Sequence
from typing import NamedTuple


class TextLine(NamedTuple):
    text: str
    confidence: float  # 0..100
    # All zero when the task gives no position.
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0


# "Spotting:" follows each line with four corner points (x, y), scaled 0..1000.
_LOCATION = re.compile(r"<\|LOC_(\d+)\|>")


def line_confidences(token_texts: Sequence[str], probabilities: Sequence[float]) -> list[float]:
    """Mean token probability of each output line, as 0..100."""
    per_line: list[list[float]] = [[]]
    for text, probability in zip(token_texts, probabilities):
        if text.replace("\n", ""):
            per_line[-1].append(probability)
        for _ in range(text.count("\n")):
            per_line.append([])
    return [round(100 * sum(p) / len(p), 1) if p else 0.0 for p in per_line]


def build_lines(output: str, confidences: Sequence[float], width: int, height: int) -> list[TextLine]:
    """Splits the output into lines and converts any location tokens to pixel boxes."""
    lines = []
    for index, raw in enumerate(output.split("\n")):
        points = [int(value) for value in _LOCATION.findall(raw)]
        text = _LOCATION.sub("", raw).strip()
        if not text:
            continue
        confidence = confidences[index] if index < len(confidences) else 0.0
        if len(points) != 8:
            lines.append(TextLine(text, confidence))
            continue
        xs = [min(v, 1000) * width // 1000 for v in points[0::2]]
        ys = [min(v, 1000) * height // 1000 for v in points[1::2]]
        lines.append(TextLine(text, confidence, min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
    return lines
