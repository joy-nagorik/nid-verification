"""Image helpers: JPEG data URLs, rectangle clamping, OCR variants and the regions OCR reads.

Port of ImageEncoding (ImageProcessing.cs) and of the image helpers in NidExtractionService.cs. The pixel work
reproduces the SixLabors.ImageSharp 3.2 algorithms the C# code used, with numpy:
- Rgb24 -> L8: BT.709 luminance in float32, `(byte)(r*.2126f + g*.7152f + b*.0722f + .5f)`.
- Resize: ImageSharp's kernel maps (same centre, radius, edge clipping and normalisation, the periodic map
  included), horizontal then vertical pass in float32, Bicubic (Catmull-Rom, a = -0.5) or Lanczos3.
- Contrast(1.25): the colour matrix `v * 1.25 - 0.125` on 0..1 values.
- GaussianSharpen(0.7): radius ceil(3 * sigma) = 3, a 7-tap sharpening kernel applied in two passes with the
  edge pixels repeated, each pass rounded to bytes, as ImageSharp stores its first pass in an L8 buffer.
- AdaptiveThreshold(): Bradley-Roth on an integral image, window = width / 16, limit 0.85, white above.

Remaining differences, all at the level of float rounding: ImageSharp may add float32 products in another order
(SIMD, fused multiply-add) and may round some bulk conversions to even instead of half up, so a pixel that falls
exactly on a rounding boundary can differ by one level. JPEG bytes differ (Pillow's libjpeg encoder instead of
ImageSharp's, same quality 88 and 4:2:0 subsampling); PNG files differ in compression, not in pixels.
"""

from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

from .models import OcrLine, Rect, RectF

F32 = np.float32

# ---------------------------------------------------------------- ImageEncoding


def to_jpeg_data_url(image: Image.Image, max_dimension: int = 1400) -> str:
    """A JPEG (quality 88) data URL of the image, made to fit max_dimension. No camera metadata is kept."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if max(rgb.width, rgb.height) > max_dimension:
        width, height = _max_size(rgb.width, rgb.height, max_dimension, max_dimension)
        rgb = Image.fromarray(resize(np.asarray(rgb), width, height, "bicubic"), "RGB")
    stream = io.BytesIO()
    # A new image without info: no EXIF (GPS etc.) is echoed back to the client.
    Image.fromarray(np.asarray(rgb), "RGB").save(stream, format="JPEG", quality=88, subsampling="4:2:0")
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _max_size(width: int, height: int, box_width: int, box_height: int) -> tuple[int, int]:
    """ImageSharp's ResizeMode.Max size (ResizeHelper.CalculateMaxRectangle), in float32."""
    percent_height = abs(F32(box_height) / F32(height))
    percent_width = abs(F32(box_width) / F32(width))
    ratio = F32(box_height) / F32(box_width)
    source_ratio = F32(height) / F32(width)
    target_width, target_height = box_width, box_height
    if source_ratio < ratio:
        target_height = int(np.rint(F32(height) * percent_width))
    else:
        target_width = int(np.rint(F32(width) * percent_height))
    return max(1, target_width), max(1, target_height)


def _clamp_int(value: int, low: int, high: int) -> int:
    """Math.Clamp, which refuses a range whose minimum is above its maximum."""
    if low > high:
        raise ValueError(f"'{low}' cannot be greater than {high}.")
    return min(max(value, low), high)


def clamp(box: RectF, width: int, height: int) -> Rect:
    """Intersects a rectangle with the image bounds (the edges in float32, as RectangleF computes them)."""
    x, y = F32(box.x), F32(box.y)
    right = x + F32(box.width)
    bottom = y + F32(box.height)
    left = _clamp_int(math.floor(x), 0, width - 1)
    top = _clamp_int(math.floor(y), 0, height - 1)
    r = _clamp_int(math.ceil(right), left + 1, width)
    b = _clamp_int(math.ceil(bottom), top + 1, height)
    return Rect.from_ltrb(left, top, r, b)


def rect_f(x, y, width, height) -> RectF:
    """A RectF from float32 values, stored as the exact Python floats of those values."""
    return RectF(float(F32(x)), float(F32(y)), float(F32(width)), float(F32(height)))


def rect_f_from_ltrb(left, top, right, bottom) -> RectF:
    """RectangleF.FromLTRB: the width and height are differences in float32."""
    left, top = F32(left), F32(top)
    return rect_f(left, top, F32(right) - left, F32(bottom) - top)


def crop(image: Image.Image, rect: Rect) -> Image.Image:
    """ImageSharp's Crop: the rectangle must lie inside the image."""
    if rect.width <= 0 or rect.height <= 0 or rect.x < 0 or rect.y < 0 or rect.right > image.width or rect.bottom > image.height:
        raise ValueError(f"Crop rectangle {rect} should be smaller than the source bounds {image.width}x{image.height}.")
    return image.crop((rect.x, rect.y, rect.right, rect.bottom))


# ---------------------------------------------------------------- NidExtractionService helpers


def preprocess(card: Image.Image, width: int, height: int, variant: str, region: Rect | None) -> bytes:
    """
    The card as PNG for one OCR pass: resized (Lanczos3) to the engine's width. "color" keeps colour,
    "beside-photo" also crops to `region` (in resized coordinates), "enhanced" is grey with more contrast and
    sharpened, "binary" is black text on white by adaptive threshold.
    """
    stream = io.BytesIO()
    rgb = np.asarray(card if card.mode == "RGB" else card.convert("RGB"))
    if variant in ("color", "beside-photo"):
        color = resize(rgb, width, height, "lanczos3")
        image = Image.fromarray(color, "RGB")
        if variant == "beside-photo":
            image = crop(image, region if region is not None else Rect(0, 0, 0, 0))
        image.save(stream, format="PNG")
    elif variant in ("enhanced", "binary"):
        gray = resize(luminance(rgb), width, height, "lanczos3")
        gray = adaptive_threshold(gray) if variant == "binary" else gaussian_sharpen(contrast(gray, 1.25), 0.7)
        Image.fromarray(gray, "L").save(stream, format="PNG")
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return stream.getvalue()


# The enlarged column of fields: at most this size, in multiples of the 32 px squares vision-language models read.
FIELDS_MAX_WIDTH = 1152
FIELDS_MAX_HEIGHT = 1088


def field_column(card: Image.Image, region: Rect) -> bytes:
    """
    The column of fields right of the portrait as PNG, cut from the card at its own size and resized (Lanczos3)
    to fill FIELDS_MAX_WIDTH x FIELDS_MAX_HEIGHT. On a whole card resized to 1200 px a line of text is about 32 px
    tall; here it is larger, which is what the vowel signs and conjuncts of Bangla need. A little of the card
    left of the region is kept, so no first letter is cut.
    """
    left = max(0, region.left - round(region.width * 0.03))
    column = card.crop((left, max(0, region.top), card.width, card.height))
    rgb = np.asarray(column if column.mode == "RGB" else column.convert("RGB"))
    scale = min(FIELDS_MAX_WIDTH / column.width, FIELDS_MAX_HEIGHT / column.height)
    width = max(32, round(column.width * scale / 32) * 32)
    height = max(32, round(column.height * scale / 32) * 32)
    stream = io.BytesIO()
    Image.fromarray(resize(rgb, width, height, "lanczos3"), "RGB").save(stream, format="PNG")
    return stream.getvalue()


def is_inside(line: OcrLine, region: Rect | None, scale: float) -> bool:
    """Whether the centre of an OCR line (in resized coordinates) lies in a region of the card, edges included."""
    if region is None or line.width == 0:
        return False
    cx = (line.left + line.width / 2.0) / scale
    cy = (line.top + line.height / 2.0) / scale
    return region.left <= cx <= region.right and region.top <= cy <= region.bottom


def text_region(face: RectF, photo: Rect, width: int, height: int) -> Rect | None:
    """
    The fields of a Bangladesh NID are right of the portrait. Starts just past the face, so the first
    letters are not cut off. None if too little of the card lies there.
    """
    left = int(F32(face.x) + F32(face.width) + F32(face.width) * F32(0.25))
    top = max(0, int(photo.top - photo.height * 0.15))
    if width - left < width * 0.25 or height - top < photo.height * 0.5:
        return None
    return Rect.from_ltrb(left, top, width, height)


def scale_rect(box: Rect, scale: float, width: int, height: int) -> Rect:
    """A rectangle scaled to another size of the image, kept inside it."""
    return clamp(rect_f(box.x * scale, box.y * scale, box.width * scale, box.height * scale), width, height)


# ---------------------------------------------------------------- ImageSharp pixel algorithms


def luminance(rgb) -> np.ndarray:
    """Rgb24 -> L8 as ImageSharp converts it (CloneAs<L8>): BT.709 in float32, rounded half up."""
    pixels = np.asarray(rgb.convert("RGB") if isinstance(rgb, Image.Image) else rgb)
    if pixels.ndim == 2:
        return pixels.astype(np.uint8, copy=True)
    channels = pixels.astype(F32)
    value = channels[..., 0] * F32(0.2126) + channels[..., 1] * F32(0.7152) + channels[..., 2] * F32(0.0722) + F32(0.5)
    return value.astype(np.uint8)


def _to_bytes(values: np.ndarray) -> np.ndarray:
    """A 0..1 float32 value to a byte as ImageSharp packs it: v * 255 + 0.5, clamped, truncated."""
    return np.clip(values * F32(255) + F32(0.5), F32(0), F32(255)).astype(np.uint8)


def _bicubic(x: np.ndarray) -> np.ndarray:
    x = np.abs(x.astype(F32))
    near = ((F32(1.5) * x - F32(2.5)) * x * x) + F32(1)
    far = ((((F32(-0.5) * x) + F32(2.5)) * x) - F32(4)) * x + F32(2)
    return np.where(x <= 1, near, np.where(x < 2, far, F32(0))).astype(F32)


def _sinc(x: np.ndarray) -> np.ndarray:
    x = x.astype(F32)
    with np.errstate(invalid="ignore", divide="ignore"):
        scaled = x * F32(math.pi)
        # MathF.Sin is correctly rounded; numpy's float32 sin may be off by an ulp, so it is taken in double.
        result = (np.sin(scaled.astype(np.float64)).astype(F32) / scaled).astype(F32)
    result = np.where(np.abs(result) < F32(0.001), F32(0), result)
    return np.where(np.abs(x) > F32(0.001), result, F32(1)).astype(F32)


def _lanczos3(x: np.ndarray) -> np.ndarray:
    x = np.abs(x.astype(F32))
    return np.where(x < 3, _sinc(x) * _sinc(x / F32(3)), F32(0)).astype(F32)


_SAMPLERS = {"bicubic": (_bicubic, 2.0), "lanczos3": (_lanczos3, 3.0)}


def _tolerant_ceiling(a: float) -> float:
    return float(round(a)) if abs(math.remainder(a, 1)) < 1e-8 else float(math.ceil(a))


def _tolerant_floor(a: float) -> float:
    return float(round(a)) if abs(math.remainder(a, 1)) < 1e-8 else float(math.floor(a))


def _kernel_map(sampler: str, destination: int, source: int) -> tuple[np.ndarray, np.ndarray]:
    """ImageSharp's ResizeKernelMap: each destination pixel's first source index and float32 weights."""
    function, sampler_radius = _SAMPLERS[sampler]
    ratio = source / destination
    scale = max(ratio, 1.0)
    radius = int(_tolerant_ceiling(scale * sampler_radius))

    def build(i: int) -> tuple[int, np.ndarray]:
        center = ((i + 0.5) * ratio) - 0.5
        left = max(int(_tolerant_ceiling(center - radius)), 0)
        right = min(int(_tolerant_floor(center + radius)), source - 1)
        positions = np.arange(left, right + 1, dtype=np.float64)
        values = function(((positions - center) / scale).astype(F32)).astype(np.float64)
        total = float(np.cumsum(values)[-1]) if len(values) else 0.0
        if total > 0:
            values = values / total
        return left, values.astype(F32)

    kernels: list[tuple[int, np.ndarray]] = [None] * destination  # type: ignore[list-item]
    period = destination // math.gcd(source, destination)
    center0 = (ratio - 1) * 0.5
    first_non_negative_left = (radius - center0 - 1) / ratio
    corner = int(_tolerant_ceiling(first_non_negative_left))
    if abs(first_non_negative_left - corner) < 1e-8:
        corner += 1
    if 2 * (corner + period) < destination:
        # The periodic map: one period of kernels is built and repeated with a shifted start.
        start_repeated = corner + period
        for i in range(start_repeated):
            kernels[i] = build(i)
        bottom_start = destination - corner
        for i in range(start_repeated, bottom_start):
            center = ((i + 0.5) * ratio) - 0.5
            kernels[i] = (int(_tolerant_ceiling(center - radius)), kernels[i - period][1])
        for i in range(bottom_start, destination):
            kernels[i] = build(i)
    else:
        for i in range(destination):
            kernels[i] = build(i)

    length = max(len(w) for _, w in kernels)
    starts = np.array([left for left, _ in kernels], dtype=np.int64)
    weights = np.zeros((destination, length), dtype=F32)
    for i, (_, w) in enumerate(kernels):
        weights[i, : len(w)] = w
    return starts, weights


def _convolve_axis(values: np.ndarray, starts: np.ndarray, weights: np.ndarray, axis: int) -> np.ndarray:
    """Applies a kernel map along one axis, adding the products in kernel order in float32."""
    source = values.shape[axis]
    result = None
    for k in range(weights.shape[1]):
        index = np.minimum(starts + k, source - 1)  # weights past a kernel's end are zero
        taken = np.take(values, index, axis=axis)
        w = weights[:, k]
        shape = [1] * values.ndim
        shape[axis] = len(w)
        product = taken * w.reshape(shape)
        result = product if result is None else result + product
    return result


def resize(pixels: np.ndarray, width: int, height: int, sampler: str = "bicubic") -> np.ndarray:
    """ImageSharp's Resize of an L8 (H x W) or Rgb24 (H x W x 3) array; the default sampler is Bicubic."""
    source_height, source_width = pixels.shape[:2]
    if (source_width, source_height) == (width, height):
        return pixels.copy()
    # ImageSharp turns Rgb24 into floats by multiplying with 1/255 (its SIMD path), L8 by dividing by 255.
    values = pixels.astype(F32) * (F32(1) / F32(255)) if pixels.ndim == 3 else pixels.astype(F32) / F32(255)
    starts_x, weights_x = _kernel_map(sampler, width, source_width)
    starts_y, weights_y = _kernel_map(sampler, height, source_height)
    first = _convolve_axis(values, starts_x, weights_x, axis=1)
    return _to_bytes(_convolve_axis(first, starts_y, weights_y, axis=0))


def contrast(gray: np.ndarray, amount: float) -> np.ndarray:
    """ImageSharp's Contrast on L8: the colour matrix v * amount + (0.5 - 0.5 * amount)."""
    offset = F32(-0.5) * F32(amount) + F32(0.5)
    return _to_bytes(gray.astype(F32) / F32(255) * F32(amount) + offset)


def _sharpen_kernel(sigma: float) -> np.ndarray:
    radius = math.ceil(F32(sigma) * F32(3))
    size = radius * 2 + 1
    midpoint = F32((size - 1) / 2)
    sigma32 = F32(sigma)
    kernel = np.zeros(size, dtype=F32)
    total = F32(0)
    for i in range(size):
        x = F32(i) - midpoint
        left = F32(1) / (np.sqrt(F32(2) * F32(math.pi)) * sigma32)
        right = np.exp((-x * x) / (F32(2) * (sigma32 * sigma32)))
        kernel[i] = left * right
        total = F32(total + kernel[i])
    centre = int(midpoint)
    for i in range(size):
        kernel[i] = F32(2) * total - kernel[i] if i == centre else -kernel[i]
    return (kernel / total).astype(F32)


def _convolve_repeat(values: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """One pass of ImageSharp's two-pass convolution, edge pixels repeated, alpha (1) divided out."""
    radius = len(kernel) // 2
    size = values.shape[axis]
    total = None
    alpha = F32(0)
    for k, weight in enumerate(kernel):
        index = np.clip(np.arange(size) + k - radius, 0, size - 1)
        product = np.take(values, index, axis=axis) * weight
        total = product if total is None else total + product
        alpha = F32(alpha + weight)
    return total / alpha


def gaussian_sharpen(gray: np.ndarray, sigma: float) -> np.ndarray:
    """ImageSharp's GaussianSharpen on L8; the first (horizontal) pass is stored as bytes, as there."""
    kernel = _sharpen_kernel(sigma)
    first = _to_bytes(_convolve_repeat(gray.astype(F32) / F32(255), kernel, axis=1))
    return _to_bytes(_convolve_repeat(first.astype(F32) / F32(255), kernel, axis=0))


def adaptive_threshold(gray: np.ndarray, threshold_limit: float = 0.85) -> np.ndarray:
    """ImageSharp's AdaptiveThreshold (Bradley-Roth): black where a pixel is darker than 85% of its window."""
    height, width = gray.shape
    cluster = int(min(max(F32(width) / F32(16), 0), 255))
    integral = np.cumsum(np.cumsum(gray.astype(np.uint64), axis=0), axis=1)
    max_x, max_y = width - 1, height - 1
    xs = np.arange(width)
    ys = np.arange(height)
    x1 = np.clip(xs - cluster + 1, 0, max_x)
    x2 = np.minimum(xs + cluster + 1, max_x)
    y1 = np.clip(ys - cluster + 1, 0, max_y)
    y2 = np.minimum(ys + cluster + 1, max_y)
    count = ((x2 - x1)[None, :] * (y2 - y1)[:, None]).astype(np.uint64)
    # Unsigned arithmetic as in C#: the intermediate may wrap, the result does not.
    with np.errstate(over="ignore"):
        window = (
            integral[y2[:, None], x2[None, :]]
            - integral[y2[:, None], x1[None, :]]
            - integral[y1[:, None], x2[None, :]]
            + integral[y1[:, None], x1[None, :]]
        )
    darker = (gray.astype(np.uint64) * count).astype(F32) <= window.astype(F32) * F32(threshold_limit)
    return np.where(darker, np.uint8(0), np.uint8(255))
