"""Collects the text MinerU's OCR model reads and the confidence it gives each piece.

The OCR model (PP-OCR, not a language model) scores every piece of text from 0 to 1, but MinerU keeps the
score on private spans and leaves it out of its result. This module wraps the function that creates those
spans, keeps them while a page is analysed, and reads them once the analysis has finished, after any later
corrections. Only text read by OCR is recorded; the language model's answer creates no such spans.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

from mineru.backend.analysis.pdf.text import content
from mineru.types import ContentType


class OcrScore(NamedTuple):
    """One piece of text, usually a printed line: its box as fractions of the page, and its score from 0 to 1."""

    left: float
    top: float
    right: float
    bottom: float
    score: float
    text: str


# (page width, page height, spans) for every page analysed while a collection is open.
_pages: list[tuple[float, float, list[Any]]] | None = None


def _wrap(build: Callable[..., list[Any]]) -> Callable[..., list[Any]]:
    def build_and_keep(formulas, ocr_results, page_size, render_scale):
        spans = build(formulas, ocr_results, page_size, render_scale)
        if _pages is not None:
            _pages.append((*page_size, spans))
        return spans

    build_and_keep.keeps_spans = True
    return build_and_keep


# MinerU calls the function by its module name, so replacing it there is enough.
if not getattr(content._build_page_text_formula_spans, "keeps_spans", False):
    content._build_page_text_formula_spans = _wrap(content._build_page_text_formula_spans)


@contextmanager
def collect() -> Iterator[list[OcrScore]]:
    """Fills the list with the scores of the text read inside the block. Not for parallel use."""
    global _pages
    scores: list[OcrScore] = []
    _pages = []
    try:
        yield scores
        for width, height, spans in _pages:
            if width <= 0 or height <= 0:
                continue
            for span in spans:
                if span.type != ContentType.TEXT or not span.content.strip():
                    continue
                x0, y0, x1, y1 = span.bbox
                scores.append(
                    OcrScore(x0 / width, y0 / height, x1 / width, y1 / height, float(span.score), span.content.strip())
                )
    finally:
        _pages = None
