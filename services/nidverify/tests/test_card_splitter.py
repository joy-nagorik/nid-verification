"""Port of CardSplitterTests.cs: the pages are drawn with numpy instead of ImageSharp."""

import numpy as np
from PIL import Image

from nidverify import card_splitter
from nidverify.models import Rect, RectF


def page(width: int, height: int, *cards: Rect) -> Image.Image:
    """A white page with busy, card-shaped rectangles on it."""
    random = np.random.default_rng(7)
    pixels = np.full((height, width, 3), 255, dtype=np.uint8)
    for card in cards:
        values = random.integers(60, 230, size=(card.height, card.width), dtype=np.uint8)
        pixels[card.top : card.bottom, card.left : card.right] = values[..., None]
    return Image.fromarray(pixels, "RGB")


def near(expected: Rect, actual: Rect) -> None:
    assert expected.left - 4 <= actual.left <= expected.left + 4, actual
    assert expected.top - 4 <= actual.top <= expected.top + 4, actual
    assert expected.right - 4 <= actual.right <= expected.right + 4, actual
    assert expected.bottom - 4 <= actual.bottom <= expected.bottom + 4, actual


def test_splits_sides_stacked_on_a_page():
    top = Rect(60, 40, 480, 300)
    bottom = Rect(60, 400, 480, 300)

    result = card_splitter.split(page(600, 760, top, bottom), None)

    assert result is not None
    near(top, result[0])
    near(bottom, result[1])


def test_splits_sides_next_to_each_other():
    left = Rect(20, 20, 480, 300)
    right = Rect(540, 20, 480, 300)

    result = card_splitter.split(page(1040, 340, left, right), None)

    assert result is not None
    near(left, result[0])
    near(right, result[1])


def test_takes_the_side_with_the_face_as_the_front():
    top = Rect(60, 40, 480, 300)
    bottom = Rect(60, 400, 480, 300)

    result = card_splitter.split(page(600, 760, top, bottom), RectF(100, 450, 120, 150))

    assert result is not None
    near(bottom, result[0])
    near(top, result[1])


def test_leaves_a_single_card_alone():
    landscape = page(700, 460, Rect(10, 10, 680, 430))
    portrait_photo = page(600, 900, Rect(40, 300, 520, 330))

    assert card_splitter.split(landscape, None) is None
    assert card_splitter.split(portrait_photo, None) is None


def test_does_not_cut_a_single_card_held_upright():
    # A card turned on its side: tall, with no gap across it.
    assert card_splitter.split(page(400, 640, Rect(20, 20, 360, 600)), None) is None


# ---------------------------------------------------------------- port-specific checks (not in the C# tests)


def test_a_blank_page_holds_no_card():
    assert card_splitter.split(Image.new("RGB", (300, 200), (255, 255, 255)), None) is None


def test_large_pages_are_searched_at_a_smaller_size():
    top = Rect(120, 80, 960, 600)
    bottom = Rect(120, 800, 960, 600)

    result = card_splitter.split(page(1200, 1520, top, bottom), None)

    assert result is not None
    near(top, result[0])
    near(bottom, result[1])


def photo(width: int, height: int, *cards: Rect) -> Image.Image:
    """A photo on a textured, reddish table: no plain gap anywhere. The cards are pale, with dark marks for text."""
    random = np.random.default_rng(11)
    table = random.normal((130, 60, 45), 30, size=(height, width, 3))
    pixels = table.clip(0, 255).astype(np.uint8)
    for card in cards:
        face = np.full((card.height, card.width, 3), (215, 235, 222), dtype=np.uint8)
        marks = random.random((card.height, card.width)) < 0.12
        face[marks] = (40, 40, 40)
        pixels[card.top : card.bottom, card.left : card.right] = face
    return Image.fromarray(pixels, "RGB")


def test_splits_sides_stacked_on_a_textured_table():
    top = Rect(80, 60, 480, 300)
    bottom = Rect(80, 380, 480, 300)

    result = card_splitter.split(photo(640, 760, top, bottom), None)

    assert result is not None
    near(top, result[0])
    near(bottom, result[1])


def test_splits_sides_next_to_each_other_on_a_textured_table():
    left = Rect(40, 50, 480, 300)
    right = Rect(560, 50, 480, 300)

    result = card_splitter.split(photo(1080, 400, left, right), None)

    assert result is not None
    near(left, result[0])
    near(right, result[1])


def test_leaves_a_single_card_on_a_textured_table_alone():
    assert card_splitter.split(photo(800, 900, Rect(100, 250, 600, 380)), None) is None
