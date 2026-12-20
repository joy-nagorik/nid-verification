"""Turns the model's output into text lines, matching the other OCR services."""

import re
from collections.abc import Sequence
from typing import NamedTuple


class TextLine(NamedTuple):
    text: str
    confidence: float  # 0..100
    # The model reports no positions, so these stay zero.
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0


# The model sometimes formats its answer as Markdown or HTML.
_HEADING = re.compile(r"^#{1,6}\s+")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CELL_END = re.compile(r"</t[dh]>")
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
_FENCE = re.compile(r"^```[\w-]*$")


def line_confidences(token_texts: Sequence[str], probabilities: Sequence[float]) -> list[float]:
    """Mean token probability of each output line, as 0..100."""
    per_line: list[list[float]] = [[]]
    for text, probability in zip(token_texts, probabilities):
        if text.replace("\n", ""):
            per_line[-1].append(probability)
        for _ in range(text.count("\n")):
            per_line.append([])
    return [round(100 * sum(p) / len(p), 1) if p else 0.0 for p in per_line]


def build_lines(output: str, confidences: Sequence[float]) -> list[TextLine]:
    """Splits the output into lines and removes formatting marks."""
    lines = []
    for index, raw in enumerate(output.split("\n")):
        text = _TAG.sub("", _CELL_END.sub(" ", raw)).strip()
        if _FENCE.match(text):
            continue
        text = _BOLD.sub(r"\1", _HEADING.sub("", text)).strip()
        if text:
            lines.append(TextLine(text, confidences[index] if index < len(confidences) else 0.0))
    return lines
