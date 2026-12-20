"""Turns Chandra's HTML layout blocks into text lines, matching the other OCR services."""

from collections.abc import Sequence
from typing import NamedTuple

from bs4 import BeautifulSoup
from chandra.output import parse_chunks
from PIL import Image


class Token(NamedTuple):
    text: str
    probability: float | None  # 0..1


class TextLine(NamedTuple):
    text: str
    confidence: float | None  # 0..100; None if unknown
    # The box of the whole layout block, which can hold several lines. All zero if unknown.
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0


# These blocks hold the model's description of a picture, not text printed on it.
_PICTURES = {"image", "figure", "diagram"}
_LINE_TAGS = ["br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "table", "ul", "ol", "caption", "pre"]


def html_to_lines(html: str) -> list[str]:
    """The visible text of an HTML fragment, one string per printed line. Table cells share a line."""
    soup = BeautifulSoup(html, "html.parser")
    # Newlines in the source are only formatting; the tags say where lines end.
    for node in soup.find_all(string=True):
        if node.find_parent("pre") is None:
            node.replace_with(node.replace("\n", " "))
    for tag in soup.find_all("img"):
        tag.decompose()
    for tag in soup.find_all(["td", "th"]):
        tag.insert_after(" ")
    for tag in soup.find_all(_LINE_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    lines = (" ".join(line.split()) for line in soup.get_text().split("\n"))
    return [line for line in lines if line]


class _Confidence:
    """Finds each line in the raw output and averages the probability of the tokens that wrote it."""

    def __init__(self, raw: str, tokens: Sequence[Token]) -> None:
        self._raw = raw
        self._at = 0
        self._characters = [t.probability for t in tokens for _ in t.text]
        known = [p for p in self._characters if p is not None]
        self._overall = _percent(known)

    def of(self, line: str) -> float | None:
        start = self._raw.find(line, self._at)
        if start < 0:
            # The line differs from the raw text, e.g. cells joined by a space.
            parts = [self._raw.find(word, self._at) for word in line.split()]
            found = [
                p
                for word, position in zip(line.split(), parts)
                if position >= 0
                for p in self._characters[position : position + len(word)]
                if p is not None
            ]
            return _percent(found) if found else self._overall
        self._at = start + len(line)
        return _percent([p for p in self._characters[start : self._at] if p is not None])


def _percent(probabilities: Sequence[float]) -> float | None:
    return round(100 * sum(probabilities) / len(probabilities), 1) if probabilities else None


def build_lines(raw: str, image: Image.Image, tokens: Sequence[Token]) -> list[TextLine]:
    confidence = _Confidence(raw, tokens)
    blocks = parse_chunks(raw, image)
    # Without layout blocks, keep the text and report no position.
    if not blocks:
        return [TextLine(text, confidence.of(text)) for text in html_to_lines(raw)]

    lines = []
    for block in blocks:
        if block["label"].lower() in _PICTURES:
            continue
        left, top, right, bottom = block["bbox"]
        # A box covering everything is the library's stand-in for a missing one.
        missing = (left, top, right, bottom) == (0, 0, image.width, image.height)
        box = (0, 0, 0, 0) if missing else (left, top, right - left, bottom - top)
        lines += [TextLine(text, confidence.of(text), *box) for text in html_to_lines(block["content"])]
    return lines
