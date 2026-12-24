"""The document command: reads the pages of one KYC document with the selected engines, then picks the best readings.

Steps:
  1. quality       check each page and enlarge small ones (image-quality worker, once per request)
  2. per engine    resize each page to the engine's width, read every page in one worker call (the model loads
                   once), parse the fields of the document type (document_parser)
  3. best          best reading of each field (best_picker), the chosen values, and the checks (document_checks)

Unlike the NID card, a document has no portrait: no face detection, no turning upright, no splitting.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from typing import Any

from PIL import Image

from . import best_picker, document_checks, document_parser, imaging, verification, workers
from .config import QUALITY_FOLDER, InputError, OcrEngine, PassPlan, ocr_skip_reason
from .document_parser import DocumentType
from .inputs import b64, png_bytes
from .models import (
    DocumentExtraction,
    DocumentPage,
    DocumentResponse,
    EngineReading,
    EngineRef,
    ModelRun,
    OcrPass,
    SideQuality,
)
from .ocr_pipeline import Improved, describe, elapsed_ms, encode, item, lines_of, memory_of, quality_of, read
from .workers import WorkerError

log = logging.getLogger(__name__)


def plans_of(engine: OcrEngine) -> list[PassPlan]:
    """
    The engine's readings of a whole page: not the NID's column beside the portrait, and for Tesseract only its
    full-page passes (layout analysis, psm 3), as the sparse ones are for the card's scattered fields.
    """
    if engine.pages is not None:
        return list(engine.pages)
    return [p for p in engine.passes if p.variant not in ("beside-photo", "fields") and p.psm in (None, 3)]


# ---------------------------------------------------------------- 1. quality


def improve(pages: list[Image.Image], widths: set[int], upscaler: str) -> dict[tuple[int, int], Improved]:
    """Checks each page at each width an engine reads at, in one worker call. Keyed by (page index, width)."""
    if upscaler == "off" or not widths:
        return {}
    items = [
        {"id": f"page{n}-{width}", "data": b64(png_bytes(page)), "model": upscaler, "targetWidth": width}
        for n, page in enumerate(pages)
        for width in sorted(widths)
    ]
    try:
        answer = workers.call(QUALITY_FOLDER, {"command": "enhance", "images": items}, "The image quality check")
    except WorkerError as error:
        log.warning("Image quality check failed: %s", error)
        return {
            (n, width): Improved(None, None, [f"Page {n + 1} was not checked for quality. {error}"] if width == min(widths) else [])
            for n in range(len(pages))
            for width in widths
        }

    improved: dict[tuple[int, int], Improved] = {}
    for result in answer.get("results", []):
        name, width = result["id"].rsplit("-", 1)
        n = int(name.removeprefix("page"))
        before = quality_of(result["before"])
        scale = int(result["scale"])
        # A white page is always "very bright" with "low contrast" by the card's measures: only blur and size count.
        warnings = [
            f"Page {n + 1}: {issue}"
            for issue in before.issues
            if (scale == 1 or " px wide" not in issue) and "bright" not in issue and "contrast" not in issue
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
        improved[(n, int(width))] = Improved(report, larger, warnings)
    return improved


# ---------------------------------------------------------------- 2. one engine


def extract(
    engine: OcrEngine,
    document: DocumentType,
    pages: list[Image.Image],
    improved: dict[tuple[int, int], Improved],
    shared_ms: int,
) -> DocumentExtraction:
    started = time.perf_counter()
    warnings: list[str] = []
    plans = plans_of(engine)
    width = engine.card_width

    sized: list[tuple[Image.Image, int, SideQuality | None]] = []
    items: list[dict[str, Any]] = []
    for n, page in enumerate(pages):
        check = improved.get((n, width))
        if check is not None:
            warnings.extend(check.warnings)
            if check.larger is not None:
                page = check.larger
        height = max(1, round(page.height * width / page.width))
        sized.append((page, height, check.quality if check is not None else None))
        images = {v: imaging.preprocess(page, width, height, v, None) for v in {p.variant for p in plans}}
        items += [item(f"page{n}-{i}", p, images[p.variant]) for i, p in enumerate(plans)]

    answer = read(engine, items)
    by_id = {r["id"]: r for r in answer.get("results", [])}
    results = [by_id[i["id"]] for i in items if i["id"] in by_id]
    warnings.extend(dict.fromkeys(w for r in results for w in r.get("warnings") or []))

    # One pass per plan: the lines of every page, in page order.
    passes = [
        OcrPass(plan.name, [line for n in range(len(pages)) for line in lines_of(by_id.get(f"page{n}-{i}", {}))])
        for i, plan in enumerate(plans)
    ]
    fields = document_parser.parse(document, passes)
    found = document_parser.recognized(document, passes)
    if all(f.value is None for f in fields):
        warnings.append("No fields could be read. Use a sharp, straight, well-lit image, or the PDF itself.")
    if not found:
        warnings.append(f"The text does not look like a {document.title.lower()}.")

    document_pages = []
    for n, (page, height, quality) in enumerate(sized):
        first = OcrPass(plans[0].name, lines_of(by_id.get(f"page{n}-0", {})))
        raw_text, lines = describe(first, width, height)
        document_pages.append(DocumentPage(encode(page), raw_text, lines, quality))

    # Reading time without loading the model. Tesseract reads its passes in parallel.
    reading = sum(int(r.get("elapsedMs") or 0) for r in results)
    return DocumentExtraction(
        engine=EngineRef(engine.id, engine.name, (answer.get("engine") or {}).get("version")),
        document_type=document.id,
        fields=fields,
        pages=document_pages,
        recognized=found,
        warnings=warnings,
        elapsed_ms=shared_ms + elapsed_ms(started),
        ocr_elapsed_ms=elapsed_ms(started) if engine.folder is None else reading,
        memory=memory_of(answer),
        load_ms=int(answer.get("loadMs") or 0),
    )


# ---------------------------------------------------------------- the command


def run(
    document: DocumentType,
    pages: list[Image.Image],
    engines: list[OcrEngine],
    upscaler: str,
    nid: dict[str, str],
) -> DocumentResponse:
    """`nid` holds the NID's names (nameEn, nameBn) to compare with the document's; empty to skip that check."""
    started = time.perf_counter()
    skip = {e.id: ocr_skip_reason(e) for e in engines}
    runnable = [e for e in engines if skip[e.id] is None]

    improved: dict[tuple[int, int], Improved] = {}
    shared_ms = 0
    if runnable:
        prepare_started = time.perf_counter()
        improved = improve(pages, {e.card_width for e in runnable}, upscaler)
        shared_ms = elapsed_ms(prepare_started)

    runs: list[ModelRun[DocumentExtraction]] = []
    for engine in engines:
        if skip[engine.id] is not None:
            runs.append(ModelRun.skipped(engine.id, engine.name, skip[engine.id]))
            continue
        try:
            runs.append(ModelRun.done(engine.id, engine.name, extract(engine, document, pages, improved, shared_ms)))
        except (WorkerError, InputError) as error:
            runs.append(ModelRun.failed(engine.id, engine.name, str(error)))

    done = [(r.id, r.name, r.result) for r in runs if r.result is not None]
    best = best_picker.pick([EngineReading(i, result.fields, result.ocr_elapsed_ms) for i, _, result in done], {})
    fields = verification.choose_fields(done, best, {})  # type: ignore[arg-type] - it reads only .fields
    recognized = list(dict.fromkeys(k for _, _, result in done for k in result.recognized))
    return DocumentResponse(
        document.id,
        document.title,
        runs,
        best,
        fields,
        document_checks.document_read(document, len(done) > 0, fields, recognized),
        document_checks.name_match(document, fields, nid),
        elapsed_ms(started),
    )
