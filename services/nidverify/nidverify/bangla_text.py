"""Bangla text as OCR engines write it: safe Unicode clean-up, and orthographic clusters with their edit distance.

A cluster is what a reader sees as one letter: a consonant or conjunct with its vowel sign and marks. OCR errors
in Bangla are mostly one cluster wrong, so distances are counted in clusters, not in code points.
"""

from __future__ import annotations

import re
import unicodedata

HASANTA = "\u09cd"
NUKTA = "\u09bc"
VISARGA = "\u0983"

_ALWAYS_INVISIBLE = re.compile("[\u200b\ufeff\u00ad\u2060]")
# A zero-width joiner or non-joiner only means something next to a hasanta.
_STRAY_JOINER = re.compile(f"(?<!{HASANTA})[\u200c\u200d](?!{HASANTA})")
_OLD_KHANDA_TA = re.compile(f"\u09a4{HASANTA}\u200d")
# The nukta belongs right after its letter; engines sometimes write it after the vowel sign.
_LATE_NUKTA = re.compile(f"([\u09a1\u09a2\u09af])([\u09be-\u09cc{HASANTA}\u09d7]+){NUKTA}")
_REPEATED_MARK = re.compile(f"([\u0981-\u0983{NUKTA}\u09be-{HASANTA}\u09d7])\\1+")
# In a name, a colon after a Bangla letter stands for the visarga of an abbreviation: "মো:" is "মোঃ".
_COLON_AS_VISARGA = re.compile("(?<=[\u0980-\u09ff])[ \t]*[:\uff1a\ufe55\ua789]")

_CONSONANT = "\u0995-\u09b9\u09ce\u09dc\u09dd\u09df"
_CLUSTER = re.compile(
    f"[{_CONSONANT}]{NUKTA}?(?:{HASANTA}[\u200c\u200d]?[{_CONSONANT}]{NUKTA}?)*{HASANTA}?"
    "[\u09be-\u09cc\u09d7\u0981-\u0983\u200c\u200d]*"
    "|[\u0985-\u0994][\u0981-\u0983]*"
    "|.",
    re.DOTALL,
)


def clean(text: str) -> str:
    """The same text without what cannot be seen or is written the wrong way round. Never changes a letter."""
    text = unicodedata.normalize("NFC", text)
    text = _ALWAYS_INVISIBLE.sub("", text)
    text = _OLD_KHANDA_TA.sub("\u09ce", text)
    text = _STRAY_JOINER.sub("", text)
    # The Assamese ra is not used in Bangladesh; engines confuse it with র.
    text = text.replace("\u09f0", "\u09b0")
    text = _LATE_NUKTA.sub(lambda m: m.group(1) + NUKTA + m.group(2), text)
    return _REPEATED_MARK.sub(r"\1", text)


def clean_name(text: str) -> str:
    """clean(), and a colon that stands for a visarga becomes one. For a name with its label already cut off."""
    return _COLON_AS_VISARGA.sub(VISARGA, clean(text))


def clusters(text: str) -> list[str]:
    return _CLUSTER.findall(unicodedata.normalize("NFC", text))


def distance(a: list[str] | str, b: list[str] | str) -> int:
    """Edit distance between two sequences."""
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            row[j] = min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (a[i - 1] != b[j - 1]))
        previous = row
    return previous[-1]


def cluster_distance(a: str, b: str) -> int:
    return distance(clusters(a), clusters(b))
