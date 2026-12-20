"""Port of PortraitLocatorTests.cs: the cards are drawn with numpy instead of ImageSharp."""

import numpy as np
import pytest
from PIL import Image

from nidverify import portrait
from nidverify.models import PortraitRegions, Rect, RectF

# A drawn card: face area, clothes under it, a signature, a card border and text beside the portrait.
FACE = RectF(150, 200, 160, 200)
CLOTHES = Rect(120, 405, 220, 50)


def fill(pixels: np.ndarray, area: Rect, value: int) -> None:
    pixels[area.top : area.bottom, area.left : area.right] = value


def contains(outer: Rect, inner: Rect) -> bool:
    """ImageSharp's Rectangle.Contains(Rectangle)."""
    return outer.x <= inner.x and inner.right <= outer.right and outer.y <= inner.y and inner.bottom <= outer.bottom


def blank(width: int, height: int, value: int) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def card(signature_top: int | None = 490) -> np.ndarray:
    pixels = blank(1000, 640, 240)
    fill(pixels, Rect(160, 190, 140, 210), 90)
    fill(pixels, CLOTHES, 60)
    fill(pixels, Rect(40, 610, 920, 3), 40)
    for i in range(6):
        fill(pixels, Rect(400 + i * 40, 500, 25, 30), 20)

    if signature_top is not None:
        # Separate "letters" made of thin strokes.
        for letter in range(5):
            x = 170 + letter * 28
            fill(pixels, Rect(x, signature_top, 4, 36), 20)
            fill(pixels, Rect(x, signature_top + 32, 22, 4), 20)

    return pixels


def locate(pixels: np.ndarray, face: RectF = FACE):
    return portrait.locate(Image.fromarray(pixels, "RGB"), face)


def test_signature_crop_holds_the_strokes_and_nothing_else():
    signature = locate(card()).signature

    assert signature is not None
    assert contains(signature, Rect.from_ltrb(170, 490, 304, 526)), signature
    assert signature.right < 400, "text beside the portrait must stay out"
    assert signature.bottom < 610, "the card border must stay out"
    assert signature.height < 60, signature


@pytest.mark.parametrize("signature_top", [465, 490, 520])  # 465: signature right under the clothes
def test_photo_ends_above_the_signature_wherever_it_is(signature_top):
    regions = locate(card(signature_top))

    signature = regions.signature
    assert signature is not None
    assert regions.photo.bottom <= signature_top, f"photo {regions.photo} signature {signature}"
    assert regions.photo.bottom <= signature.top, "the crops must not overlap"
    assert regions.photo.bottom >= CLOTHES.bottom - 3, f"photo cuts the clothes: {regions.photo}"
    assert signature.top <= signature_top, "the top of the strokes must not be cut"


def test_pale_background_lines_are_not_taken_as_part_of_the_signature():
    pixels = card()
    # Printed curves around the signature: darker than the paper, much paler than ink.
    for i in range(12):
        fill(pixels, Rect(60 + i * 9, 470 + i * 8, 40, 2), 125)

    signature = locate(pixels).signature

    assert signature is not None
    # The strokes start at x = 170; only the padding may lie left of them.
    assert signature.left >= 140, signature
    assert signature.bottom < 540, signature


def test_dim_picture_keeps_the_fainter_half_of_the_signature():
    # A dim photograph of a card: grey paper, and only the first letters come out really dark.
    pixels = blank(1000, 640, 195)
    fill(pixels, Rect(160, 190, 140, 210), 80)
    fill(pixels, CLOTHES, 55)
    for letter in range(6):
        x = 160 + letter * 30
        ink = 65 if letter < 3 else 92
        fill(pixels, Rect(x, 490, 5, 36), ink)
        fill(pixels, Rect(x, 521, 22, 5), ink)

    signature = locate(pixels).signature

    assert signature is not None
    assert contains(signature, Rect.from_ltrb(160, 490, 332, 526)), signature


def test_dark_clothing_with_lighter_folds_is_not_a_signature():
    pixels = card(signature_top=None)
    # A suit reaching well below the chin: mid-dark cloth with darker, thin stripes in it.
    fill(pixels, Rect(120, 405, 220, 90), 120)
    for i in range(6):
        fill(pixels, Rect(175 + i * 20, 425, 4, 55), 30)
        fill(pixels, Rect(175 + i * 20, 476, 16, 4), 30)

    assert locate(pixels).signature is None


def test_finds_a_faded_signature():
    pixels = card(signature_top=None)
    for letter in range(5):
        fill(pixels, Rect(170 + letter * 28, 490, 4, 30), 120)
        fill(pixels, Rect(170 + letter * 28, 516, 22, 4), 120)

    signature = locate(pixels).signature

    assert signature is not None
    assert contains(signature, Rect.from_ltrb(170, 490, 304, 520)), signature


def test_reports_no_signature_instead_of_cropping_blank_card():
    regions = locate(card(signature_top=None))

    assert regions.signature is None
    assert CLOTHES.bottom - 3 <= regions.photo.bottom <= CLOTHES.bottom + 20


def test_copes_with_a_face_at_the_edge_of_the_image():
    regions = locate(blank(200, 200, 200), RectF(0, 0, 200, 200))

    assert contains(Rect(0, 0, 200, 200), regions.photo)
    assert regions.signature is None


# ---------------------------------------------------------------- port-specific checks (not in the C# tests)


def test_regions_match_the_csharp_locator_on_the_drawn_card():
    # Values from the C# PortraitLocator (ImageSharp 3.2) on the same drawn card.
    regions = locate(card())

    assert regions == PortraitRegions(Rect(94, 170, 272, 289), Rect(149, 482, 176, 52))
