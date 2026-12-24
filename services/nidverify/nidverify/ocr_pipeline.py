"""The OCR command: reads one card with the selected engines, one after another, then picks the best readings.

Steps, each in its own module:
  1. faces         turn the card upright and find the portrait (face-engines worker, once per request)
  2. sides         swap the two images or split one image holding both sides (card_splitter)
  3. quality       check each side and enlarge small ones (image-quality worker, once per request)
  4. per engine    prepare the passes (imaging), read them (the engine's worker), cut out photo and signature
                   (portrait), parse the fields (nid_parser)
  5. best          best reading of each field (best_picker), chosen values and the NID check (verification)
"""

from __future__ import annotations

import base64
import io
import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any

from PIL import Image

from . import (
    best_picker,
    card_splitter,
    imaging,
    nid_checks,
    nid_parser,
    portrait,
    tesseract,
    verification,
    workers,
)
from .config import (
    CARD_FACE_DETECTOR,
    FACE_FOLDER,
    QUALITY_FOLDER,
    InputError,
    OcrEngine,
    PassPlan,
    ocr_skip_reason,
)
from .inputs import b64, jpeg_bytes, png_bytes
from .models import (
    BackSide,
    CardImage,
    EngineReading,
    EngineRef,
    ExtractedImage,
    ImageQuality,
    MemoryUsage,
    ModelRun,
    NidExtractionResponse,
    NormalizedBox,
    OcrLine,
    OcrPass,
    OcrResponse,
    QualityReport,
    Rect,
    RectF,
    SideQuality,
    TextLine,
)
from .workers import WorkerError

log = logging.getLogger(__name__)

MIN_LINE_CONFIDENCE = 25


def elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


# ---------------------------------------------------------------- 1. faces


@dataclass
class Located:
    """The largest face, in the coordinates of the image after it was turned."""

    face: RectF | None
    rotation: int
    warnings: list[str] = field(default_factory=list)


def locate_faces(images: list[Image.Image]) -> list[Located | str]:
    """Finds the upright face on each image in one worker call. A string is the error for that image."""
    ops = [
        {"op": "detect", "engine": CARD_FACE_DETECTOR, "image": b64(jpeg_bytes(image)), "autoRotate": True}
        for image in images
    ]
    try:
        answer = workers.call(FACE_FOLDER, {"command": "run", "ops": ops}, "The face engines")
    except WorkerError as error:
        return [str(error)] * len(images)

    located: list[Located | str] = []
    for image, outcome in zip(images, answer.get("results", []), strict=False):
        if not outcome.get("ok"):
            located.append(outcome.get("error") or "Face detection failed.")
            continue
        result = outcome["result"]
        rotation = int(result.get("rotation") or 0)
        width = image.height if rotation in (90, 270) else image.width
        faces = result.get("faces") or []
        if not faces:
            located.append(Located(None, rotation))
            continue
        scale = width / result["width"]
        box = faces[0]["box"]
        located.append(
            Located(
                RectF(box["left"] * scale, box["top"] * scale, box["width"] * scale, box["height"] * scale), rotation
            )
        )
    return located


def turn(image: Image.Image, rotation: int) -> Image.Image:
    """Turns clockwise by 90, 180 or 270 degrees, as ImageSharp's Rotate does."""
    if rotation == 90:
        return image.transpose(Image.Transpose.ROTATE_270)
    if rotation == 180:
        return image.transpose(Image.Transpose.ROTATE_180)
    if rotation == 270:
        return image.transpose(Image.Transpose.ROTATE_90)
    return image


def apply(image: Image.Image, found: Located | str, warnings: list[str]) -> tuple[Image.Image, RectF | None]:
    """The image turned upright and its face; problems become warnings, since text can still be read."""
    if isinstance(found, str):
        log.warning("Face detection failed: %s", found)
        warnings.append(f"Photo and signature were not cut out. {found}")
        return image, None
    if found.rotation:
        image = turn(image, found.rotation)
        warnings.append(f"The image was rotated {found.rotation}° to make it upright.")
    if found.face is None:
        warnings.append("No face was found on the card. Use a sharp, well-lit image of the front side.")
    return image, found.face


def is_portrait(face: RectF | None, card_width: int) -> bool:
    """The front's portrait, not the small ghost image on the back of a smart card (well under a tenth wide)."""
    return face is not None and face.width >= card_width * 0.08


# ---------------------------------------------------------------- 2. sides


@dataclass
class Sides:
    front: Image.Image
    back: Image.Image | None
    face: RectF | None
    warnings: list[str]


def arrange(card: Image.Image, back: Image.Image | None) -> Sides:
    images = [card] if back is None else [card, back]
    found = locate_faces(images)

    front_warnings: list[str] = []
    upright, face = apply(card, found[0], front_warnings)
    if back is not None and not is_portrait(face, upright.width):
        turned_back, back_face = apply(back, found[1], [])
        if is_portrait(back_face, turned_back.width):
            # The two images were given the wrong way round.
            return Sides(
                turned_back, upright, back_face, ["The portrait was on the image given as the back, so the two sides were swapped."]
            )
        back = turned_back

    warnings = list(front_warnings)
    split = None if back is not None else card_splitter.split(upright, face)
    if split is None:
        return Sides(upright, back, face, warnings)

    front_box, back_box = split
    warnings.append("The image holds both sides of the card; they were read separately.")
    moved = None
    if face is not None and front_box.contains(round(face.x), round(face.y)):
        moved = RectF(face.x - front_box.x, face.y - front_box.y, face.width, face.height)
    return Sides(imaging.crop(upright, front_box), imaging.crop(upright, back_box), moved, warnings)


# ---------------------------------------------------------------- 3. quality


@dataclass
class Improved:
    """One side's quality report, and the enlarged image if it was enlarged."""

    quality: SideQuality | None
    larger: Image.Image | None
    warnings: list[str]


# Narrower than this, a card read without enlarging gets a warning. On the sample cards Qwen3-VL-4B read cards 337 to
# 402 px wide right but for a letter here and there, and made real mistakes only below 300 px.
SMALL_FOR_MODEL = 300


def as_is(check: Improved | None, side: str, engine_name: str) -> Improved | None:
    """The quality check without its enlarged image, for an engine that does not take upscaled cards."""
    if check is None or check.larger is None or check.quality is None:
        return check
    before = check.quality.before
    quality = replace(
        check.quality,
        after=None,
        scale=1,
        model=None,
        reason=f"{before.width} px wide; not enlarged, because {engine_name} reads the image as it is.",
    )
    # The width warning was left out because the enlargement reported the size. Such an engine (a vision-language
    # model) reads small cards well, so it only applies below SMALL_FOR_MODEL.
    small = (
        [f"{side[0].upper()}{side[1:]}: The image is only {before.width} px wide, so small letters may be misread."]
        if before.width < SMALL_FOR_MODEL
        else []
    )
    return Improved(quality, None, check.warnings + small)


def quality_of(data: dict[str, Any]) -> ImageQuality:
    return ImageQuality(
        data["width"], data["height"], data["sharpness"], data["brightness"], data["contrast"], list(data["issues"])
    )


def upscaler_for(engines: list[OcrEngine], upscaler: str) -> str:
    """
    The upscaler the quality check runs. When no engine takes the enlarged card, plain resizing (lanczos) is
    enough: the check still reports blur, light and size, without running a model for an image nobody reads.
    Measured with Qwen3-VL-4B on six small cards: FSRCNN made its readings worse, and EDSR took 29 s.
    """
    if upscaler == "off" or any(e.upscale for e in engines):
        return upscaler
    return "lanczos"


def improve(sides: Sides, widths: set[int], upscaler: str) -> dict[tuple[str, int], Improved]:
    """Checks each side at each width an engine reads at, in one worker call. Keyed by (side, width)."""
    if upscaler == "off" or not widths:
        return {}
    named = [("front", sides.front)] + ([("back", sides.back)] if sides.back is not None else [])
    items = [
        {"id": f"{name}-{width}", "data": b64(png_bytes(image)), "model": upscaler, "targetWidth": width}
        for name, image in named
        for width in sorted(widths)
    ]
    try:
        answer = workers.call(QUALITY_FOLDER, {"command": "enhance", "images": items}, "The image quality check")
    except WorkerError as error:
        log.warning("Image quality check failed: %s", error)
        return {
            (name, width): Improved(None, None, [f"The {name} image was not checked for quality. {error}"])
            for name, _ in named
            for width in widths
        }

    improved: dict[tuple[str, int], Improved] = {}
    for result in answer.get("results", []):
        name, width = result["id"].rsplit("-", 1)
        before = quality_of(result["before"])
        scale = int(result["scale"])
        # The size is already reported by the upscaling itself.
        warnings = [
            f"{name[0].upper()}{name[1:]}: {issue}" for issue in before.issues if scale == 1 or " px wide" not in issue
        ]
        report = SideQuality(
            before,
            quality_of(result["after"]) if result.get("after") else None,
            scale,
            result.get("model"),
            result["reason"],
            int(result["elapsedMs"]),
        )
        larger = None
        if result.get("image"):
            raw = base64.b64decode(result["image"].split(",", 1)[-1])
            larger = Image.open(io.BytesIO(raw)).convert("RGB")
        improved[(name, int(width))] = Improved(report, larger, warnings)
    return improved


# ---------------------------------------------------------------- 4. one engine


def ocr_height(card: Image.Image, engine: OcrEngine) -> int:
    """The height of a card resized to the width the engine reads at."""
    return max(1, round(card.height * (engine.card_width / card.width)))


def read(engine: OcrEngine, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Runs the engine on every image in one go: one process, so the model loads once."""
    if engine.folder is None:
        return tesseract.recognize(items)
    return workers.call(
        engine.folder, {"command": "ocr", "images": items}, engine.name, env=engine.worker_env, warm=engine.warm
    )


def lines_of(result: dict[str, Any]) -> list[OcrLine]:
    return [
        OcrLine(l["text"], l.get("confidence"), int(l["left"]), int(l["top"]), int(l["width"]), int(l["height"]))
        for l in result.get("lines", [])
    ]


def describe(ocr_pass: OcrPass, width: int, height: int) -> tuple[str, list[TextLine]]:
    """The text of one pass, as shown to the user. Some engines report text without positions."""
    display = [l for l in ocr_pass.lines if l.confidence is None or l.confidence >= MIN_LINE_CONFIDENCE]
    return (
        "\n".join(l.text for l in display),
        [
            TextLine(l.text, l.confidence, NormalizedBox(l.left / width, l.top / height, l.width / width, l.height / height))
            for l in display
            if l.width > 0
        ],
    )


def encode(card: Image.Image) -> CardImage:
    return CardImage(imaging.to_jpeg_data_url(card), card.width, card.height)


def cut(card: Image.Image, region: Rect | None) -> ExtractedImage | None:
    if region is None:
        return None
    return ExtractedImage(
        imaging.to_jpeg_data_url(imaging.crop(card, region), 600),
        NormalizedBox(region.x / card.width, region.y / card.height, region.width / card.width, region.height / card.height),
    )


def memory_of(answer: dict[str, Any]) -> MemoryUsage:
    m = answer.get("memory") or {}
    return MemoryUsage(float(m.get("processPeakMb") or 0), m.get("workersPeakMb"), m.get("gpuPeakMb"))


def extract(
    engine: OcrEngine,
    sides: Sides,
    improved: dict[tuple[str, int], Improved],
    upscaler: str,
    shared_ms: int,
) -> NidExtractionResponse:
    started = time.perf_counter()
    warnings = list(sides.warnings)
    card, back, face = sides.front, sides.back, sides.face

    # Quality: each side was checked, and enlarged if it was too small for OCR.
    front_check = improved.get(("front", engine.card_width))
    back_check = improved.get(("back", engine.card_width)) if back is not None else None
    if not engine.upscale:
        front_check, back_check = as_is(front_check, "front", engine.name), as_is(back_check, "back", engine.name)
    for check in (front_check, back_check):
        if check is not None:
            warnings.extend(check.warnings)
    if front_check is not None and front_check.larger is not None:
        times = front_check.larger.width / card.width
        if face is not None:
            face = RectF(face.x * times, face.y * times, face.width * times, face.height * times)
        card = front_check.larger
    if back_check is not None and back_check.larger is not None:
        back = back_check.larger

    # Photo and signature
    photo_box = signature_box = text_box = None
    if face is not None:
        regions = portrait.locate(card, face)
        photo_box, signature_box = regions.photo, regions.signature
        text_box = imaging.text_region(face, regions.photo, card.width, card.height)
        if signature_box is None:
            warnings.append("No signature was found below the photo.")

    if card.width < 600:
        warnings.append("The image is small; text recognition is more reliable at 1000 px wide or more.")

    # The passes: the front's, then the back's (Bangla only)
    scale = engine.card_width / card.width
    height = ocr_height(card, engine)
    # The passes that read the column beside the portrait need the portrait to be found.
    plans: list[PassPlan] = [
        p for p in engine.passes if p.variant not in ("beside-photo", "fields") or text_box is not None
    ]
    region = imaging.scale_rect(text_box, scale, engine.card_width, height) if text_box is not None else None
    front_images = {
        v: imaging.field_column(card, text_box)
        if v == "fields" and text_box is not None
        else imaging.preprocess(card, engine.card_width, height, v, region)
        for v in {p.variant for p in plans}
    }
    items = [item(f"front-{i}", p, front_images[p.variant]) for i, p in enumerate(plans)]

    back_plans = list(engine.back_passes) if back is not None else []
    if back is not None:
        back_height = ocr_height(back, engine)
        back_images = {
            v: imaging.preprocess(back, engine.card_width, back_height, v, None) for v in {p.variant for p in back_plans}
        }
        items += [item(f"back-{i}", p, back_images[p.variant]) for i, p in enumerate(back_plans)]

    try:
        answer = read(engine, items)
    except WorkerError as error:
        if back is None or error.input_error:
            raise
        # The front can still be read without the back.
        log.warning("Reading the front and back failed: %s", error)
        warnings.append(f"The back side could not be read. {error}")
        answer = read(engine, [i for i in items if i["id"].startswith("front-")])
        back_plans = []

    by_id = {r["id"]: r for r in answer.get("results", [])}
    results = [by_id[i["id"]] for i in items if i["id"] in by_id]
    front_results = [by_id[f"front-{i}"] for i in range(len(plans))]
    back_results = [by_id[f"back-{i}"] for i in range(len(back_plans)) if f"back-{i}" in by_id]

    # Ignore "text" that the engine hallucinates inside the portrait.
    passes = []
    for plan, result in zip(plans, front_results, strict=True):
        lines = lines_of(result)
        if plan.variant == "beside-photo" and region is not None:
            lines = [
                OcrLine(l.text, l.confidence, l.left + region.x, l.top + region.y, l.width, l.height) if l.width > 0 else l
                for l in lines
            ]
        passes.append(OcrPass(plan.name, [l for l in lines if not imaging.is_inside(l, photo_box, scale)]))

    warnings.extend(dict.fromkeys(w for r in results for w in r.get("warnings") or []))

    front_fields = nid_parser.parse(passes)
    if all(f.value is None for f in front_fields):
        warnings.append("No NID fields could be read. Crop tightly to the card and avoid glare.")
    else:
        nid = next(f for f in front_fields if f.key == "nidNumber")
        if nid.value is not None and not nid.valid:
            warnings.append("The NID number does not have 10, 13 or 17 digits; check it against the card.")

    back_passes = [OcrPass(p.name, lines_of(r)) for p, r in zip(back_plans, back_results, strict=False)]
    address = nid_parser.parse_address(back_passes)
    front_fields, address, to_check = nid_checks.review(
        passes, front_fields, address, engine.review_below, engine.first_pass_best
    )
    warnings.extend(to_check)
    if back_passes and address.value is None:
        warnings.append("No address could be read from the back. Check that it is upright and sharp.")
    elif back is None:
        warnings.append(
            "No back side was found, so the address was not read. Add the back as a second image, "
            "or photograph both sides with a gap between them."
        )

    raw_text, lines = describe(passes[0], engine.card_width, height)
    back_side = None
    if back is not None:
        back_text, back_lines = describe(
            back_passes[0] if back_passes else OcrPass("back", []), engine.card_width, ocr_height(back, engine)
        )
        back_side = BackSide(encode(back), back_text, back_lines)

    # Reading time without loading the model. Tesseract reads its passes in parallel.
    reading = sum(int(r.get("elapsedMs") or 0) for r in results)
    ocr_ms = elapsed_ms(started) if engine.folder is None else reading

    return NidExtractionResponse(
        engine=EngineRef(engine.id, engine.name, (answer.get("engine") or {}).get("version")),
        fields=[*front_fields, address],
        raw_text=raw_text,
        lines=lines,
        card=encode(card),
        photo=cut(card, photo_box),
        signature=cut(card, signature_box),
        back=back_side,
        warnings=warnings,
        elapsed_ms=shared_ms + elapsed_ms(started),
        ocr_elapsed_ms=ocr_ms,
        memory=memory_of(answer),
        quality=QualityReport(
            upscaler,
            front_check.quality if front_check else None,
            back_check.quality if back_check else None,
        ),
        load_ms=int(answer.get("loadMs") or 0),
    )


def item(item_id: str, plan: PassPlan, png: bytes) -> dict[str, Any]:
    return {"id": item_id, "data": b64(png), "languages": plan.languages, "task": plan.task, "psm": plan.psm}


# ---------------------------------------------------------------- the command


def run(
    card: Image.Image,
    back: Image.Image | None,
    engines: list[OcrEngine],
    upscaler: str,
    expected: dict[str, str],
) -> OcrResponse:
    started = time.perf_counter()
    skip = {e.id: ocr_skip_reason(e) for e in engines}
    runnable = [e for e in engines if skip[e.id] is None]

    sides = improved = None
    shared_ms = 0
    if runnable:
        prepare_started = time.perf_counter()
        sides = arrange(card, back)
        improved = improve(sides, {e.card_width for e in runnable}, upscaler_for(runnable, upscaler))
        shared_ms = elapsed_ms(prepare_started)

    runs: list[ModelRun[NidExtractionResponse]] = []
    for engine in engines:
        if skip[engine.id] is not None:
            runs.append(ModelRun.skipped(engine.id, engine.name, skip[engine.id]))
            continue
        try:
            runs.append(ModelRun.done(engine.id, engine.name, extract(engine, sides, improved, upscaler, shared_ms)))
        except (WorkerError, InputError) as error:
            runs.append(ModelRun.failed(engine.id, engine.name, str(error)))

    done = [(r.id, r.name, r.result) for r in runs if r.result is not None]
    best = best_picker.pick([EngineReading(i, result.fields, result.ocr_elapsed_ms) for i, _, result in done], expected)
    fields = verification.choose_fields(done, best, expected)
    return OcrResponse(runs, best, fields, verification.nid_read(len(done) > 0, fields), elapsed_ms(started))
