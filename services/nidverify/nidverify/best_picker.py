"""Picks the best reading of each NID field across OCR engines, and the best engine overall (port of BestPicker.cs).

Engines are only compared when there are at least two.
"""

from __future__ import annotations

import math
import unicodedata

from .models import BestReading, BestResult, EngineReading, NidField
from .nid_parser import DOTNET_WHITESPACE, dotnet_trim, upper_invariant


def pick(readings: list[EngineReading], expected: dict[str, str] | None) -> BestResult:
    """
    Each field takes the reading closest to the correct value if the user entered one; otherwise the one most
    engines agree on, then a valid one, then the most confident. The best engine is the most accurate against
    entered values, then the one with the most best readings, then the fastest.
    """
    expected = expected if expected is not None else {}
    fields: dict[str, BestReading] = {}
    if len(readings) < 2:
        return BestResult(fields, None, {})

    # The spouse field is shown only when a card has it, so engines are not compared on it.
    keys = [f.key for f in readings[0].fields if f.key != "spouseName"]
    for key in keys:
        read: list[tuple[str, NidField, str]] = []
        for r in readings:
            found = next((f for f in r.fields if f.key == key), None)
            if found is not None and found.value:
                read.append((r.engine, found, normalize(key, found.value)))
        if not read:
            continue

        truth = normalize(key, expected[key]) if key in expected else ""
        if len(truth) > 0:
            errors = [distance(norm, truth) for _, _, norm in read]
            fewest = min(errors)
            closest = [r for r, e in zip(read, errors, strict=True) if e == fewest]
            fields[key] = BestReading(closest[0][1].value, [r[0] for r in closest], len(read), True)
            continue

        groups: dict[str, list[tuple[str, NidField, str]]] = {}
        for r in read:
            groups.setdefault(r[2], []).append(r)
        # Stable ordering, so ties keep the engines' order.
        top = sorted(
            groups.values(),
            key=lambda g: (
                len(g),
                any(f.valid for _, f, _ in g),
                max((f.confidence if f.confidence is not None else 0) for _, f, _ in g),
            ),
            reverse=True,
        )[0]
        fields[key] = BestReading(top[0][1].value, [r[0] for r in top], len(read), False)

    counts = {r.engine: sum(1 for b in fields.values() if r.engine in b.engines) for r in readings}

    def accuracy(r: EngineReading) -> float:
        value = character_accuracy(r.fields, expected)
        return value if value is not None else -1

    # One stable sort on all three keys, like OrderByDescending...ThenBy: ties keep the readings' order.
    winner = sorted(readings, key=lambda r: (-accuracy(r), -counts[r.engine], r.ocr_elapsed_ms))[0]
    return BestResult(fields, winner.engine, counts)


def character_accuracy(fields: list[NidField], expected: dict[str, str]) -> float | None:
    """Character accuracy in percent over the fields with a correct value; None if there are none."""
    errors = 0
    length = 0
    for field in fields:
        truth = normalize(field.key, expected[field.key]) if field.key in expected else ""
        if len(truth) == 0:
            continue
        errors += distance(normalize(field.key, field.value or ""), truth)
        length += len(truth)

    # Rounded down, so an imperfect result never shows as 100%.
    return None if length == 0 else math.floor(max(0, 1 - errors / length) * 1000) / 10


def normalize(key: str, value: str) -> str:
    """Compares values regardless of case, spacing and Unicode form; NID numbers also ignore separators."""
    text = upper_invariant(DOTNET_WHITESPACE.sub(" ", dotnet_trim(unicodedata.normalize("NFC", value))))
    return text.replace(" ", "").replace("-", "") if key == "nidNumber" else text


def distance(a: str, b: str) -> int:
    """Levenshtein distance in Unicode characters (code points, as .NET's runes)."""
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            row[j] = min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (0 if a[i - 1] == b[j - 1] else 1))
        previous = row
    return previous[len(b)]
