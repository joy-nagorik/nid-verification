"""Command line: python -m nidverify <ocr | document | face | liveness | health> [model options] < request.json

The models come from the options (the NID API passes them from its .env). The images come as JSON on stdin, or,
for ocr, document and face, as file paths. The document command reads an e-TIN certificate, a bank cheque or
statement, or a source-of-fund / income document, with the same OCR engines as the NID. The answer is one JSON object on stdout; logs go to stderr.

Exit codes: 0 done; 2 bad input ({"error": ...}); 1 failure ({"error": ...}).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from . import config, document_parser, document_pipeline, face_checks, health, ocr_pipeline
from .config import InputError
from .inputs import MAX_PAGES, check_size, decode_base64, load_card
from .models import to_json

log = logging.getLogger("nidverify")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="python -m nidverify", description=__doc__.split("\n\n")[0])
    commands = root.add_subparsers(dest="command", required=True)

    ocr = commands.add_parser("ocr", help="Read an NID card with the given OCR engines and pick the best readings.")
    ocr.add_argument("--engines", required=True, help="OCR engine ids, comma-separated, run in this order.")
    ocr.add_argument("--upscaler", default="fsrcnn", help=f"One of {', '.join(config.UPSCALERS)}.")
    ocr.add_argument("--front", type=Path, help="Front image file, instead of the JSON request on stdin.")
    ocr.add_argument("--back", type=Path, help="Back image file (optional).")
    ocr.add_argument("--expected", help="Correct field values as a JSON object (optional).")

    document = commands.add_parser(
        "document", help="Read an e-TIN certificate, bank cheque or statement, or income document, page by page."
    )
    document.add_argument(
        "--type", required=True, help=f"The document: {', '.join(document_parser.DOCUMENT_TYPES)}."
    )
    document.add_argument("--engines", required=True, help="OCR engine ids, comma-separated, run in this order.")
    document.add_argument("--upscaler", default="fsrcnn", help=f"One of {', '.join(config.UPSCALERS)}.")
    document.add_argument(
        "--page", type=Path, action="append", help="A page image file; repeat it for more pages, in order."
    )
    document.add_argument("--nid", help="The NID's names as a JSON object (nameEn, nameBn), to compare (optional).")

    face = commands.add_parser("face", help="Detect faces, compare the NID photo with a selfie, check liveness.")
    face.add_argument("--detectors", default="", help="Face detector ids, comma-separated.")
    face.add_argument("--matchers", default="", help="Face matcher ids, comma-separated.")
    face.add_argument("--passive", default="", help="Passive liveness engine id; empty for none.")
    face.add_argument("--id-image", type=Path, help="NID image file, instead of the JSON request on stdin.")
    face.add_argument("--selfie", type=Path, help="Selfie file.")
    face.add_argument("--same-person", choices=["true", "false"], help="Whether the two pictures show one person.")

    live = commands.add_parser("liveness", help="Judge camera frames of the live check (JSON on stdin).")
    live.add_argument("--checkers", required=True, help="Active liveness engine ids, comma-separated.")

    status = commands.add_parser("health", help="Whether each selected engine is installed and ready.")
    status.add_argument("--engines", default="", help="OCR engine ids the web app may choose from, or 'all'.")
    status.add_argument(
        "--default-engines", default=None, help="OCR engine ids ticked at first (default: --engines)."
    )
    status.add_argument("--upscaler", default="fsrcnn")
    status.add_argument("--detectors", default="")
    status.add_argument("--matchers", default="")
    status.add_argument("--passive", default="")
    status.add_argument("--checkers", default="")
    return root


def read_request() -> dict[str, Any]:
    text = sys.stdin.read()
    if not text.strip():
        raise InputError("Send the request as JSON on stdin, or give image files.")
    try:
        request = json.loads(text)
    except json.JSONDecodeError as error:
        raise InputError("The request on stdin is not valid JSON.") from error
    if not isinstance(request, dict):
        raise InputError("The request on stdin must be a JSON object.")
    return request


def read_file(path: Path | None, name: str) -> bytes | None:
    if path is None:
        return None
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise InputError(f"Could not read the {name} file: {error.strerror}.") from error
    check_size(raw, name)
    return raw


def parse_expected(value: Any, name: str = "expected") -> dict[str, str]:
    """Correct values as an object of field key to value; empty values are left out."""
    if value in (None, ""):
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise InputError(f"'{name}' must be a JSON object of field values.") from error
    if not isinstance(value, dict):
        raise InputError(f"'{name}' must be a JSON object of field values.")
    return {str(k): str(v) for k, v in value.items() if v is not None and str(v).strip()}


def optional_bool(value: Any, name: str) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise InputError(f"'{name}' must be true or false.")


def one_face(text: str | None, task: str) -> config.FaceEngine | None:
    chosen = config.select_face(text, task)
    if len(chosen) > 1:
        raise InputError(f"Choose one engine for the {task} task.")
    return chosen[0] if chosen else None


def run(args: argparse.Namespace) -> Any:
    if args.command == "ocr":
        engines = config.select_ocr(args.engines)
        upscaler = config.select_upscaler(args.upscaler)
        if args.front is not None:
            front, back, expected = read_file(args.front, "NID image"), read_file(args.back, "NID back image"), args.expected
        else:
            request = read_request()
            front = decode_base64(request.get("front"), "NID image")
            back = decode_base64(request.get("back"), "NID back image")
            expected = request.get("expected")
        if front is None:
            raise InputError("Send the NID image.")
        card = load_card(front, "NID image")
        back_card = load_card(back, "NID back image") if back is not None else None
        return ocr_pipeline.run(card, back_card, engines, upscaler, parse_expected(expected))

    if args.command == "document":
        return run_document(args)

    if args.command == "face":
        detectors = config.select_face(args.detectors, "detect")
        matchers = config.select_face(args.matchers, "match")
        passive = one_face(args.passive, "passive")
        if args.id_image is not None or args.selfie is not None:
            id_image, selfie = read_file(args.id_image, "NID image"), read_file(args.selfie, "selfie")
            same_person = optional_bool(args.same_person, "same-person")
        else:
            request = read_request()
            id_image = decode_base64(request.get("idImage"), "NID image")
            selfie = decode_base64(request.get("selfie"), "selfie")
            same_person = optional_bool(request.get("samePerson"), "samePerson")
        return face_checks.check_pictures(id_image, selfie, detectors, matchers, passive, same_person)

    if args.command == "liveness":
        checkers = config.select_face(args.checkers, "active")
        request = read_request()
        frames = request.get("frames") or []
        if not isinstance(frames, list):
            raise InputError("'frames' must be a list of base64 images.")
        decoded = [decode_base64(f, "camera frame") for f in frames]
        steps = request.get("steps") or []
        if isinstance(steps, str):
            steps = [s.strip() for s in steps.split(",")]
        if len(steps) != len(decoded):
            raise InputError("Send one step name for each frame.")
        return face_checks.check_live(
            [f for f in decoded if f is not None], steps, checkers, optional_bool(request.get("cameraLive"), "cameraLive")
        )

    offered = config.select_ocr(args.engines) if args.engines else []
    defaults = offered if args.default_engines is None else config.select_ocr(args.default_engines)
    return health.check(
        offered,
        defaults,
        config.select_upscaler(args.upscaler),
        config.select_face(args.detectors, "detect"),
        config.select_face(args.matchers, "match"),
        one_face(args.passive, "passive"),
        config.select_face(args.checkers, "active"),
    )


def run_document(args: argparse.Namespace) -> Any:
    document = document_parser.select(args.type)
    engines = config.select_ocr(args.engines)
    upscaler = config.select_upscaler(args.upscaler)
    if args.page:
        raws: list[bytes | None] = [read_file(path, f"page {n} image") for n, path in enumerate(args.page, 1)]
        nid = args.nid
    else:
        request = read_request()
        pages = request.get("pages")
        if not isinstance(pages, list):
            raise InputError("'pages' must be a list of base64 images, one per page.")
        if len(pages) > MAX_PAGES:
            raise InputError(f"Send at most {MAX_PAGES} pages.")
        raws = [decode_base64(page, f"page {n} image") for n, page in enumerate(pages, 1)]
        nid = request.get("nid")
    if not raws:
        raise InputError("Send at least one page of the document.")
    if len(raws) > MAX_PAGES:
        raise InputError(f"Send at most {MAX_PAGES} pages.")
    if any(raw is None for raw in raws):
        raise InputError("A page image is empty.")
    images = [load_card(raw, f"page {n}") for n, raw in enumerate(raws, 1) if raw is not None]
    return document_pipeline.run(document, images, engines, upscaler, parse_expected(nid, "nid"))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        stream=sys.stderr,
        level=os.getenv("NIDVERIFY_LOG_LEVEL", "WARNING").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parser().parse_args(argv)
    out = sys.stdout
    if hasattr(out, "reconfigure"):
        out.reconfigure(encoding="utf-8")
    code = 0
    try:
        # Only the answer goes to stdout; anything a library prints goes to the log.
        with contextlib.redirect_stdout(sys.stderr):
            answer = to_json(run(args))
    except InputError as error:
        answer, code = {"error": str(error)}, 2
    except Exception as error:  # noqa: BLE001 - the caller needs an answer, the log gets the details
        log.exception("The %s command failed", args.command)
        answer, code = {"error": f"The {args.command} command failed: {error}"}, 1

    out.write(json.dumps(answer, ensure_ascii=False))
    out.write("\n")
    out.flush()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
