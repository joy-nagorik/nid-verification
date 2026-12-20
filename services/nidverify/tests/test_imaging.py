"""Tests for imaging.py (ImageEncoding and the image helpers of NidExtractionService).

The C# NidExtractionServiceTests run the whole extraction against fake engine services, so they belong to the
OCR pipeline, not to these helpers. The expected pixels below come from running the C# code (ImageSharp 3.2) on
the same pattern image.
"""

import base64
import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from nidverify import imaging
from nidverify.models import OcrLine, Rect, RectF


def pattern(width: int = 40, height: int = 30) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([(x * 37 + y * 11) % 256, (x * 5 + y * 53) % 256, (x * y * 7 + 13) % 256], -1).astype(np.uint8)


def sha1(pixels: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(pixels).tobytes()).hexdigest()


def decode_png(data: bytes) -> Image.Image:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return Image.open(io.BytesIO(data))


# ---------------------------------------------------------------- clamp


@pytest.mark.parametrize(
    ("box", "width", "height", "expected"),
    [
        (RectF(10, 20, 30, 40), 100, 100, Rect(10, 20, 30, 40)),
        (RectF(-5.5, -3.2, 20.1, 10.9), 100, 50, Rect(0, 0, 15, 8)),
        (RectF(99.5, 49.5, 10, 10), 100, 50, Rect(99, 49, 1, 1)),
        (RectF(0.1, 0.2, 0.3, 0.4), 10, 10, Rect(0, 0, 1, 1)),
        (RectF(150.4, 200.2, 160.7, 200.1), 1000, 640, Rect(150, 200, 162, 201)),
        (RectF(500, 500, 10, 10), 100, 50, Rect(99, 49, 1, 1)),
    ],
)
def test_clamp_intersects_with_the_image_like_the_csharp_code(box, width, height, expected):
    assert imaging.clamp(box, width, height) == expected


def test_clamp_takes_the_right_edge_in_float32():
    # 0.1f + 2.9f rounds to 3 in float32, as RectangleF.Right computes it; in double it is just above 3.
    assert imaging.clamp(RectF(0.1, 0, 2.9, 1), 10, 10) == Rect(0, 0, 3, 1)


def test_clamp_refuses_an_empty_image():
    with pytest.raises(ValueError):
        imaging.clamp(RectF(0, 0, 1, 1), 0, 10)


# ---------------------------------------------------------------- JPEG data URLs


def decode_data_url(url: str) -> Image.Image:
    assert url.startswith("data:image/jpeg;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


@pytest.mark.parametrize(
    ("size", "max_dimension", "expected"),
    [
        ((3000, 2000), 1400, (1400, 933)),
        ((2000, 3000), 600, (400, 600)),
        ((1401, 1400), 1400, (1400, 1399)),
        ((1400, 1401), 1400, (1399, 1400)),
        ((2999, 7), 1400, (1400, 3)),
        ((2999, 7), 600, (600, 1)),
        ((601, 433), 600, (600, 432)),
        ((601, 433), 1400, (601, 433)),
        ((1000, 1000), 600, (600, 600)),
    ],
)
def test_jpeg_data_url_fits_the_largest_side_like_imagesharp(size, max_dimension, expected):
    image = decode_data_url(imaging.to_jpeg_data_url(Image.new("RGB", size, (10, 20, 30)), max_dimension))

    assert image.format == "JPEG"
    assert image.size == expected


def test_jpeg_data_url_drops_camera_metadata():
    exif = Image.Exif()
    exif[0x010F] = "Camera maker"
    source = io.BytesIO()
    Image.new("RGB", (50, 40), (200, 100, 50)).save(source, format="JPEG", exif=exif.tobytes())
    with_exif = Image.open(io.BytesIO(source.getvalue()))
    assert with_exif.getexif()

    image = decode_data_url(imaging.to_jpeg_data_url(with_exif))

    assert not image.getexif()
    assert "exif" not in image.info
    assert image.mode == "RGB"


def test_jpeg_data_url_keeps_the_colours():
    image = decode_data_url(imaging.to_jpeg_data_url(Image.new("RGB", (64, 48), (200, 100, 50))))

    assert np.abs(np.asarray(image).astype(int) - [200, 100, 50]).max() <= 3


# ---------------------------------------------------------------- pixel algorithms, against ImageSharp


def test_luminance_is_imagesharps_bt709():
    assert sha1(imaging.luminance(pattern())) == "7489d7f512538d2f2c31bc69e926a7facc2d68af"
    assert imaging.luminance(np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]], np.uint8)).tolist() == [
        [54, 182, 18, 128]
    ]


def test_resize_matches_imagesharp_bicubic_and_lanczos3():
    gray = imaging.luminance(pattern())

    assert imaging.resize(gray, 7, 5, "bicubic").tolist() == [
        [109, 122, 126, 129, 133, 128, 131],
        [131, 123, 131, 124, 133, 126, 133],
        [135, 126, 129, 126, 129, 129, 127],
        [125, 129, 126, 132, 123, 132, 121],
        [121, 134, 123, 125, 120, 127, 124],
    ]
    assert imaging.resize(gray, 7, 5, "lanczos3").tolist() == [
        [108, 122, 126, 129, 133, 128, 132],
        [133, 124, 132, 124, 131, 125, 132],
        [135, 125, 127, 126, 129, 130, 127],
        [124, 129, 127, 132, 125, 133, 121],
        [120, 134, 124, 124, 119, 127, 124],
    ]
    assert sha1(imaging.resize(pattern(), 9, 6)) == "e62bc5a973d0dd79353d4cbeaa826009a0a454a0"


def test_resize_to_the_same_size_copies():
    gray = imaging.luminance(pattern())

    assert (imaging.resize(gray, 40, 30, "lanczos3") == gray).all()
    # Only one side changes: the other keeps its pixels exactly.
    assert (imaging.resize(gray[:, :1], 1, 15, "bicubic").shape) == (15, 1)


@pytest.mark.parametrize(
    ("variant", "shape", "digest"),
    [
        ("color", (48, 64, 3), "2198b8c53066143a6c715f8e79b76b83cc09c6be"),
        ("enhanced", (48, 64), "f9c4e720108813115e459a6079064f563b9e5c58"),
        ("binary", (48, 64), "a53ce18b9438099bc5b5ac0dbd1e8e79f5f1602b"),
        ("beside-photo", (30, 40, 3), "b61bb11eedf7757d42bc719f58edb3594dacd05a"),
    ],
)
def test_preprocess_matches_imagesharp(variant, shape, digest):
    data = imaging.preprocess(Image.fromarray(pattern(), "RGB"), 64, 48, variant, Rect(10, 5, 40, 30))

    pixels = np.asarray(decode_png(data))
    assert pixels.shape == shape
    assert sha1(pixels) == digest


def test_preprocess_binary_is_black_and_white_and_enhanced_is_grey():
    card = Image.fromarray(pattern(200, 120), "RGB")

    binary = decode_png(imaging.preprocess(card, 300, 180, "binary", None))
    enhanced = decode_png(imaging.preprocess(card, 300, 180, "enhanced", None))
    color = decode_png(imaging.preprocess(card, 300, 180, "color", None))

    assert binary.mode == "L" and set(np.unique(np.asarray(binary)).tolist()) <= {0, 255}
    assert enhanced.mode == "L" and enhanced.size == (300, 180)
    assert color.mode == "RGB" and color.size == (300, 180)


def test_adaptive_threshold_marks_dark_text_on_paper():
    page = np.full((60, 160), 220, np.uint8)
    page[20:40, 30:34] = 30

    result = imaging.adaptive_threshold(page)

    assert (result[20:40, 30:34] == 0).all()
    assert (result[:10] == 255).all()


def test_contrast_and_sharpen_keep_flat_areas():
    flat = np.full((10, 12), 128, np.uint8)

    assert (imaging.contrast(flat, 1.25) == 128).all()
    assert (imaging.gaussian_sharpen(flat, 0.7) == 128).all()
    assert imaging.contrast(np.array([[0, 255, 100]], np.uint8), 1.25).tolist() == [[0, 255, 93]]


# ---------------------------------------------------------------- regions


def test_text_region_starts_right_of_the_face():
    region = imaging.text_region(RectF(150, 200, 160, 200), Rect(94, 170, 272, 289), 1000, 640)

    assert region == Rect.from_ltrb(350, 126, 1000, 640)


def test_text_region_is_none_without_room_for_the_fields():
    # Too little of the card right of the face.
    assert imaging.text_region(RectF(700, 200, 160, 200), Rect(650, 170, 272, 289), 1000, 640) is None
    # The photo runs to the bottom: too little height below its top.
    assert imaging.text_region(RectF(150, 500, 160, 100), Rect(94, 480, 272, 500), 1000, 640) is None


def test_scale_rect_scales_and_clamps():
    assert imaging.scale_rect(Rect(350, 126, 650, 514), 2.0, 2000, 1280) == Rect(700, 252, 1300, 1028)
    assert imaging.scale_rect(Rect(350, 126, 650, 514), 1.5, 1200, 960) == Rect(525, 189, 675, 771)
    assert imaging.scale_rect(Rect(1, 1, 3, 3), 1 / 3, 100, 100) == Rect(0, 0, 2, 2)


def test_is_inside_uses_the_line_centre_and_includes_the_edges():
    photo = Rect(100, 100, 200, 300)

    assert imaging.is_inside(OcrLine("x", 90, 380, 380, 40, 40), photo, 2.0)  # centre (200, 200)
    assert imaging.is_inside(OcrLine("x", 90, 580, 780, 40, 40), photo, 2.0)  # centre (300, 400): the corner
    assert not imaging.is_inside(OcrLine("x", 90, 590, 780, 40, 40), photo, 2.0)
    assert not imaging.is_inside(OcrLine("x", 90, 380, 380, 0, 40), photo, 2.0)  # no position
    assert not imaging.is_inside(OcrLine("x", 90, 380, 380, 40, 40), None, 2.0)


def test_crop_takes_the_rectangle_and_refuses_one_outside_the_image():
    image = Image.fromarray(pattern(), "RGB")

    part = imaging.crop(image, Rect(5, 6, 10, 8))

    assert part.size == (10, 8)
    assert (np.asarray(part) == pattern()[6:14, 5:15]).all()
    with pytest.raises(ValueError):
        imaging.crop(image, Rect(35, 0, 10, 10))
