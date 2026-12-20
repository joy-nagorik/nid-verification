"""Groups EasyOCR's word and phrase boxes into text lines, matching the other OCR services."""

from collections.abc import Sequence
from typing import NamedTuple


class Word(NamedTuple):
    text: str
    confidence: float  # 0..100
    left: int
    top: int
    right: int
    bottom: int


# Words further apart than this many line heights belong to different lines.
MAX_GAP_IN_HEIGHTS = 2.0


def to_word(points: Sequence[Sequence[float]], text: str, confidence: float) -> Word:
    """Converts EasyOCR's four corner points and 0..1 confidence."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return Word(
        text.strip(),
        float(confidence) * 100,
        max(0, int(min(xs))),
        max(0, int(min(ys))),
        int(max(xs)),
        int(max(ys)),
    )


def _gap_if_same_line(previous: Word, word: Word) -> int | None:
    height = min(previous.bottom - previous.top, word.bottom - word.top)
    overlap = min(previous.bottom, word.bottom) - max(previous.top, word.top)
    gap = word.left - previous.right
    tallest = max(previous.bottom - previous.top, word.bottom - word.top)
    if height <= 0 or overlap < height * 0.5 or gap > tallest * MAX_GAP_IN_HEIGHTS:
        return None
    return abs(gap)


def group_lines(words: Sequence[Word]) -> list[list[Word]]:
    """Lines in reading order, each a left-to-right list of words."""
    lines: list[list[Word]] = []
    for word in sorted((w for w in words if w.text), key=lambda w: w.left):
        # Compare with the last word of each line, which tolerates slightly tilted text.
        matches = [
            (gap, index)
            for index, line in enumerate(lines)
            if (gap := _gap_if_same_line(line[-1], word)) is not None
        ]
        if matches:
            lines[min(matches)[1]].append(word)
        else:
            lines.append([word])
    return sorted(lines, key=lambda line: (min(w.top for w in line), line[0].left))


def merge(line: Sequence[Word]) -> Word:
    # Longer words weigh more in the line confidence.
    characters = sum(len(w.text) for w in line)
    return Word(
        " ".join(w.text for w in line),
        round(sum(w.confidence * len(w.text) for w in line) / characters, 1),
        min(w.left for w in line),
        min(w.top for w in line),
        max(w.right for w in line),
        max(w.bottom for w in line),
    )
