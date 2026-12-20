"""Ranks the face libraries against each other and builds the verification summary (port of VerificationRules.cs).

For research: the summary is not proof of identity.
"""

from __future__ import annotations

import functools
import math
from decimal import ROUND_HALF_UP, Decimal

from .models import (
    ActiveLivenessResponse,
    BestResult,
    ChosenField,
    DetectionResult,
    FaceMatchResponse,
    ModelRun,
    NidExtractionResponse,
    PassiveLivenessResponse,
    VerificationCheck,
)
from .nid_parser import dotnet_trim

PASS = "pass"
FAIL = "fail"
REVIEW = "review"
PENDING = "pending"

Ranked = tuple[str, list[float]]


def leader(ranked: list[Ranked]) -> str | None:
    """
    The id that ranks first; ranks are numbers compared in order, higher first. None with fewer than two, or
    when the leaders tie on every number.
    """
    if len(ranked) < 2:
        return None
    ordered = _sort(ranked)
    return None if _compare(ordered[0][1], ordered[1][1]) == 0 else ordered[0][0]


def top(ranked: list[Ranked]) -> str | None:
    """The id that ranks first, even alone or tied (then the first in order); None if there are none."""
    return None if len(ranked) == 0 else _sort(ranked)[0][0]


def _sort(ranked: list[Ranked]) -> list[Ranked]:
    # Stable, so ties keep the order the libraries ran in.
    return sorted(ranked, key=functools.cmp_to_key(lambda a, b: _compare(a[1], b[1])))


def _compare(a: list[float], b: list[float]) -> int:
    for x, y in zip(a, b, strict=False):
        if x != y:
            return _compare_to(y, x)
    if len(b) < len(a):
        raise IndexError("rank lists differ in length")
    return 0


def _compare_to(x: float, y: float) -> int:
    """double.CompareTo: NaN is smaller than every number and equal to itself."""
    if x < y:
        return -1
    if x > y:
        return 1
    if x == y:
        return 0
    if math.isnan(x):
        return 0 if math.isnan(y) else -1
    return 1


def detection_rank(r: DetectionResult) -> list[float]:
    """
    Detectors' confidence scales differ, so they are compared on finding the faces (any on the card, exactly
    one on the selfie), then on speed.
    """
    found = (1 if r.id_image is not None and len(r.id_image.faces) > 0 else 0) + (
        1 if r.selfie is not None and len(r.selfie.faces) == 1 else 0
    )
    elapsed = (r.id_image.elapsed_ms if r.id_image is not None else 0) + (
        r.selfie.elapsed_ms if r.selfie is not None else 0
    )
    return [float(found), float(-elapsed)]


DETECTION_WHY = "Found a face on every picture (exactly one on yours), and was fastest of those that did"


def match_rank(data: FaceMatchResponse, all: list[FaceMatchResponse], same_person: bool | None) -> list[float]:
    """
    A correct verdict (once the user says whether it is the same person), a decided one, one the others share,
    then speed.
    """
    decided = 0 if data.verdict == "uncertain" else 1
    correct = 0 if same_person is None or decided == 0 else (1 if (data.verdict == "match") == same_person else 0)
    agreeing = sum(1 for m in all if m.verdict == data.verdict)
    return [float(correct), float(decided), float(agreeing), float(-data.elapsed_ms)]


def match_why(same_person: bool | None) -> str:
    return (
        "Gave a clear verdict that the other libraries share, and was fastest; mark “Same person?” to judge by correctness"
        if same_person is None
        else "Gave the correct verdict, and was fastest of those that did"
    )


def active_rank(data: ActiveLivenessResponse, camera_live: bool | None) -> list[float]:
    """
    The correct result (once the user says whether a live person was there), then the most steps judged that way
    (live if not said), then speed.
    """
    correct = 0 if camera_live is None else (1 if data.passed == camera_live else 0)
    wanted = True if camera_live is None else camera_live
    steps = sum(1 for s in data.steps if s.passed == wanted)
    return [float(correct), float(steps), float(-data.elapsed_ms)]


def active_why(camera_live: bool | None) -> str:
    return (
        "Recognised the most steps, then fastest; mark “Live person?” to judge by correctness"
        if camera_live is None
        else "Gave the correct result, then judged the most steps the same way, then fastest"
    )


def choose_fields(
    done: list[tuple[str, str, NidExtractionResponse]],
    best: BestResult,
    expected: dict[str, str],
) -> list[ChosenField]:
    """
    The value of each field: one the user entered, then the best reading across engines, then the only engine's
    reading. `done` is (id, name, result) in the order the engines ran.
    """
    if len(done) == 0:
        return []
    expected = expected if expected is not None else {}

    def name_of(id: str) -> str:
        return next((name for d_id, name, _ in done if d_id == id), id)

    order = [d[0] for d in done]

    def index_of(id: str) -> int:
        return order.index(id) if id in order else -1

    chosen_fields: list[ChosenField] = []
    for f in done[0][2].fields:
        if f.key == "spouseName":
            continue
        typed = dotnet_trim(expected[f.key]) if f.key in expected else ""
        chosen = best.fields.get(f.key)
        own = f if len(done) == 1 else None
        own_value = _non_empty(own.value if own is not None else None)
        if _non_empty(typed) is not None:
            value = typed
        elif chosen is not None and chosen.value is not None:
            value = chosen.value
        else:
            value = own_value

        # A reading several engines share is named after the best engine, if it is one of them.
        if chosen is None:
            lead = None
        elif best.engine is not None and best.engine in chosen.engines:
            lead = best.engine
        else:
            lead = sorted(chosen.engines, key=index_of)[0]

        if len(typed) > 0:
            source = "entered by you"
        elif lead is not None:
            source = name_of(lead)
        else:
            source = done[0][1] if own_value is not None else ""

        if len(typed) > 0:
            why = "The correct value you entered"
        elif chosen is not None:
            why = (
                f"Read this way by {', '.join(name_of(e) for e in chosen.engines)}: "
                f"{len(chosen.engines)} of the {chosen.read_by} engines that read this field"
            )
        else:
            why = "The only engine run"
        chosen_fields.append(ChosenField(f.key, f.label, value, source, why))
    return chosen_fields


def _non_empty(s: str | None) -> str | None:
    return None if not s else s


def nid_read(any_read: bool, fields: list[ChosenField]) -> VerificationCheck:
    label = "NID read"
    if not any_read:
        return VerificationCheck(label, REVIEW, "No engine could read the card")
    nid = next((f for f in fields if f.key == "nidNumber"), None)
    nid_value = nid.value if nid is not None else None
    return (
        VerificationCheck(label, REVIEW, "The NID number was not read")
        if nid_value is None
        else VerificationCheck(label, PASS, f"NID {nid_value}")
    )


def face_match(top: ModelRun[FaceMatchResponse] | None) -> VerificationCheck:
    """`top` is the best matcher's result, even if it ran alone; None if none ran."""
    label = "Face match"
    if top is None or top.result is None:
        return VerificationCheck(label, PENDING, "Add your picture to compare faces")
    m = top.result
    if m.verdict == "match":
        status, text = PASS, "same"
    elif m.verdict == "no_match":
        status, text = FAIL, "different"
    else:
        status, text = REVIEW, "uncertain"
    return VerificationCheck(label, status, f"{_one_decimal(m.match_percentage)}% {text}, {top.name}", top.id, m.warnings)


def real_picture(passive: ModelRun[PassiveLivenessResponse] | None) -> VerificationCheck:
    label = "Real picture"
    if passive is None or passive.result is None:
        return VerificationCheck(label, PENDING, "Add your picture for passive liveness")
    p = passive.result
    verdict = "Real" if p.live else "Spoof (photo/screen)"
    return VerificationCheck(
        label,
        PASS if p.live else FAIL,
        f"{verdict}: {_one_decimal(p.real_probability * 100)}% real, {passive.name}",
        passive.id,
        p.warnings,
    )


def live_person(checkers: list[ModelRun[ActiveLivenessResponse]]) -> VerificationCheck:
    label = "Live person"
    done = [c for c in checkers if c.result is not None]
    if len(done) == 0:
        return VerificationCheck(label, PENDING, "Optional: start the live check")
    statuses = [PASS if c.result.passed else FAIL for c in done]
    status = FAIL if all(s == FAIL for s in statuses) else PASS if all(s == PASS for s in statuses) else REVIEW
    detail = " · ".join(
        f"{c.name} {sum(1 for s in c.result.steps if s.passed)}/{len(c.result.steps)} steps" for c in done
    )
    return VerificationCheck(label, status, detail, done[0].id if len(done) == 1 else None)


def _one_decimal(value: float) -> str:
    """
    .NET's "0.0" format: the number to 15 significant digits, then rounded half away from zero, so 12.35 gives
    "12.4" (Python's own formatting rounds the exact binary value and gives "12.3").
    """
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    # Negative numbers that round to zero, and -0.0 itself, keep their sign, as in .NET.
    return str(Decimal(f"{value:.15g}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
