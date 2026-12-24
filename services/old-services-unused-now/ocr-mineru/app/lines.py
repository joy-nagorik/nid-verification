"""Turns MinerU's layout blocks into text lines, matching the other OCR services."""

import unicodedata
from collections.abc import Iterator, Sequence
from difflib import SequenceMatcher
from typing import NamedTuple

from bs4 import BeautifulSoup

from .model_scores import ModelLine
from .scores import OcrScore


class TextLine(NamedTuple):
    text: str
    # 0 to 100: the mean score MinerU's OCR model gave the line, when that model read the same text. Otherwise,
    # as with Bangla, which it cannot read, the mean probability the language model gave the line's tokens, when
    # its scores are recorded (model_scores); else None.
    confidence: float | None
    # The box of the whole layout block, which can hold several lines. All zero if unknown.
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0


# These blocks are pictures; any text in them is a description or a seal, not a field.
_PICTURES = {"image", "chart"}


def table_to_lines(html: str) -> list[str]:
    """One string per table row."""
    rows = BeautifulSoup(html, "html.parser").find_all("tr")
    return [" ".join(cell.get_text(" ") for cell in row.find_all(["td", "th"])) for row in rows]


def _texts(block: dict) -> Iterator[tuple[str, list | None]]:
    """Yields (text, box) for a block and the blocks inside it."""
    kind, content = block.get("type", ""), block.get("content")
    if kind in _PICTURES:
        return
    if isinstance(content, str):
        for text in table_to_lines(content) if kind == "table_body" else content.split("\n"):
            yield text, block.get("bbox")
        return
    items = content or []
    for child in (item for item in items if "bbox" in item):
        yield from _texts(child)
    spans = [item for item in items if "bbox" not in item]
    # Formulas alone are usually a signature or a mark mistaken for mathematics.
    if any(span.get("type") == "text" for span in spans):
        joined = "".join(span["content"] for span in spans if isinstance(span.get("content"), str))
        for text in joined.split("\n"):
            yield text, block.get("bbox")


# How much of the OCR text must agree with the line for its score to count, and how much of one piece of OCR
# text must lie in the line for it to belong to the line.
SAME_TEXT = 0.9
PART_OF_LINE = 0.8


def comparable(text: str) -> str:
    """Letters, marks and digits only, so spacing and punctuation do not count as differences."""
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold() if unicodedata.category(c)[0] in "LMN")


def _share_in(part: str, whole: str) -> float:
    """The share of part that also appears, in order, in whole."""
    matcher = SequenceMatcher(None, part, whole, autojunk=False)
    return sum(block.size for block in matcher.get_matching_blocks()) / len(part)


def confidence_in(box: Sequence[float], text: str, scores: Sequence[OcrScore]) -> float | None:
    """The mean score, from 0 to 100, of the OCR text that reads as this line. The box is in fractions of the page.

    The OCR text whose centre lies in the box and that mostly appears in the line is joined from left to right;
    it counts only if it agrees with the line, so a score is never given to text the OCR model read differently.
    """
    line = comparable(text)
    if not line:
        return None
    left, top, right, bottom = box
    parts = sorted(
        (
            s
            for s in scores
            if left <= (s.left + s.right) / 2 <= right
            and top <= (s.top + s.bottom) / 2 <= bottom
            and comparable(s.text)
            and _share_in(comparable(s.text), line) >= PART_OF_LINE
        ),
        key=lambda s: s.left,
    )
    read = "".join(comparable(s.text) for s in parts)
    if not read or SequenceMatcher(None, read, line, autojunk=False).ratio() < SAME_TEXT:
        return None
    return round(100 * sum(s.score for s in parts) / len(parts), 1)


def model_confidence(text: str, written: Sequence[ModelLine]) -> float | None:
    """The score of the line of the language model's answer that reads as this line, if any.

    MinerU tidies the answer before it becomes a block, so the closest line counts if it agrees closely.
    """
    line = comparable(text)
    if not line:
        return None
    best, best_ratio = None, SAME_TEXT
    for candidate in written:
        ratio = SequenceMatcher(None, comparable(candidate.text), line, autojunk=False).ratio()
        if ratio >= best_ratio:
            best, best_ratio = candidate.confidence, ratio
    return best


def build_lines(
    blocks: list[dict], width: int, height: int, scores: Sequence[OcrScore] = (), written: Sequence[ModelLine] = ()
) -> list[TextLine]:
    """Boxes arrive as fractions of the image and are returned in pixels. written: the language model's scored lines."""
    lines = []
    for block in blocks:
        for raw, box in _texts(block):
            text = " ".join(raw.split())
            if not text:
                continue
            if not box:
                lines.append(TextLine(text, model_confidence(text, written)))
                continue
            confidence = confidence_in(box, text, scores)
            if confidence is None:
                confidence = model_confidence(text, written)
            left, top, right, bottom = (round(min(max(v, 0), 1) * s) for v, s in zip(box, (width, height) * 2))
            lines.append(TextLine(text, confidence, left, top, right - left, bottom - top))
    return lines
