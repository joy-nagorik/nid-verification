"""Reads and checks the images of a request. Nothing is written to disk."""

from __future__ import annotations

import base64
import binascii
import io
import os

from PIL import Image, ImageOps

from .config import InputError

MAX_FILE_MB = int(os.getenv("NIDVERIFY_MAX_FILE_MB", "15"))
MAX_MEGAPIXELS = int(os.getenv("NIDVERIFY_MAX_MEGAPIXELS", "50"))
# Pages of one document (document command). The API has its own, lower limit (Upload:MaxPages); this one backs it up.
MAX_PAGES = int(os.getenv("NIDVERIFY_MAX_PAGES", "10"))
# Room for both sides of a card in one image, side by side, at full detail.
MAX_WORKING_DIMENSION = 4000


def decode_base64(data: str | None, name: str) -> bytes | None:
    """The bytes of a base64 image; a data-URL prefix is allowed. None if none was sent."""
    if not data:
        return None
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise InputError(f"The {name} is not valid base64.") from error
    check_size(raw, name)
    return raw


def check_size(raw: bytes, name: str) -> None:
    if not raw:
        raise InputError(f"The {name} file is empty.")
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        raise InputError(f"The {name} file is larger than {MAX_FILE_MB} MB.")


def load_card(raw: bytes, name: str) -> Image.Image:
    """Decodes an image as RGB, turned by its EXIF orientation and at most 4000 px on its longer side."""
    try:
        with Image.open(io.BytesIO(raw)) as image:
            # The size comes from the header, so this runs before the pixels are decoded.
            if image.width * image.height > MAX_MEGAPIXELS * 1_000_000:
                raise InputError(f"The {name} image exceeds {MAX_MEGAPIXELS} megapixels.")
            picture = ImageOps.exif_transpose(image).convert("RGB")
    except InputError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise InputError(f"The {name} file is not a supported image (use JPEG, PNG, WebP, BMP or TIFF).") from error

    if max(picture.size) > MAX_WORKING_DIMENSION:
        picture.thumbnail((MAX_WORKING_DIMENSION, MAX_WORKING_DIMENSION), Image.Resampling.BICUBIC)
    return picture


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def jpeg_bytes(image: Image.Image, quality: int = 95) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")
