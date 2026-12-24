"""Turns OCR lines from a Bangladesh NID into named fields (port of NidParser.cs and NidParser.Address.cs).

The front: "Label: value" (laminated card) and label-above-value (smart card) layouts. The back: the address,
which runs over several lines.

Regex notes for the port. .NET and Python `re` are both backtracking engines with leftmost-first alternation, so
the patterns are the same, except for these character classes, which are spelled out to match .NET exactly:
- `\\s` / `\\S`: .NET's whitespace has no U+001C..U+001F, Python's does; `_S` / `_NS` are .NET's set.
- `\\p{L}`: Python `re` has no Unicode properties; `_LETTER` lists the letters of the Basic Multilingual Plane.
  .NET matches UTF-16 code units, and the halves of a character outside it are not letters there either.
- `\\b`: .NET's word characters include non-spacing marks (Bangla signs such as the virama), Python's do not; the one
  `\\b` (always followed by a Latin letter) is a look-behind for .NET's boundary word characters.
- `\\d` matches any Unicode decimal digit in both (Bangla digits included).
"""

from __future__ import annotations

import calendar
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone

from . import bangla_text
from .models import NidField, OcrPass


def _bmp_class(test) -> str:
    """The characters of the Basic Multilingual Plane that pass `test`, as the inside of a regex class."""
    parts: list[str] = []
    start = None
    for code in range(0x10001):
        inside = code < 0x10000 and test(chr(code))
        if inside and start is None:
            start = code
        elif not inside and start is not None:
            end = code - 1
            parts.append(f"\\u{start:04x}" if start == end else f"\\u{start:04x}-\\u{end:04x}")
            start = None
    return "".join(parts)


# .NET's \s and char.IsWhiteSpace: [\f\n\r\t\v\x85\p{Z}].
_WS_CHARS = "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
_SPACE_SET = "\\t\\n\\v\\f\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000"
_S = f"[{_SPACE_SET}]"
_NS = f"[^{_SPACE_SET}]"
_LETTER = _bmp_class(lambda c: unicodedata.category(c)[0] == "L")
_NOT_LETTER = f"[^{_LETTER}]"
# .NET's \b word characters: \p{L}, \p{Mn}, \p{Nd}, \p{Pc}, and ZWNJ / ZWJ.
_BOUNDARY_WORD = _bmp_class(
    lambda c: unicodedata.category(c) in ("Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Nd", "Pc") or c in "\u200c\u200d"
)
_WORD_START = f"(?<![{_BOUNDARY_WORD}])"


def _rx(pattern: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(
        pattern.replace("{s}", _SPACE_SET)
        .replace("{S}", _S).replace("{NS}", _NS).replace("{NL}", _NOT_LETTER).replace("{B}", _WORD_START),
        flags,
    )


NAME_BN = "nameBn"
NAME_EN = "nameEn"
FATHER = "fatherName"
MOTHER = "motherName"
SPOUSE = "spouseName"
DOB = "dateOfBirth"
NID = "nidNumber"

FIELDS: list[tuple[str, str]] = [
    (NAME_BN, "Name (Bangla)"),
    (NAME_EN, "Name (English)"),
    (FATHER, "Father's name"),
    (MOTHER, "Mother's name"),
    (SPOUSE, "Husband / wife"),
    (DOB, "Date of birth"),
    (NID, "NID number"),
]

HEADER_WORDS = [
    "GOVERNMENT", "REPUBLIC", "BANGLADESH", "NATIONAL", "CARD",
    "বাংলাদেশ", "সরকার", "পরিচয়", "প্রজাতন্ত্রী", "জাতীয়",
]

MAX_ADDRESS_LINES = 4

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", ""]


@dataclass(frozen=True)
class _Candidate:
    key: str
    value: str
    confidence: float | None
    valid: bool
    from_label: bool


@dataclass(frozen=True)
class _Line:
    text: str
    confidence: float | None


# ---------------------------------------------------------------- regexes

# Only labels that are a whole word at the very end of a line which has other text before them.
_TRAILING_LABEL = _rx(r"(?<={NS}){S}+(?P<label>পিতা|পিত|মাতা|স্বামী|স্ত্রী){S}*[:;ঃ]?$")
_WHITESPACE = _rx(r"{S}+")
# .NET's \s+, for the other modules.
DOTNET_WHITESPACE = _WHITESPACE
_NON_DIGIT = re.compile(r"[^0-9]")
_NOT_BANGLA_NAME = re.compile("[^\u0980-\u09e5\u09f0-\u09ff\u200c\u200d .()\\-]")
_NOT_ENGLISH_NAME = re.compile(r"[^A-Za-z .'()\-]")
_UPPER_CASE_NAME = re.compile(r"^(?=(?:.*[A-Z]){5})[A-Z][A-Z.'\-]*(?: +[A-Z.'()\-]+)+\.?$")
_LOOSE_NUMBER = re.compile(r"(?<!\d)\d(?:[ \-]?\d){9,16}(?!\d)")
_NAMED_MONTH_DATE = _rx(
    r"(?P<d>(?<!\d)[0-3Oo]?[0-9Oo])[{s}\-/.,]*(?P<m>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|[O0]ct|N[o0]v|Dec)"
    r"[A-Za-z]*[{s}\-/.,]*(?P<y>(?:19|2[0Oo])[0-9Oo]{2})",
    re.IGNORECASE,
)
_NUMERIC_DATE = _rx(r"(?<!\d)(?P<d>\d{1,2}){S}*[\-/.]{S}*(?P<m>\d{1,2}){S}*[\-/.]{S}*(?P<y>(?:19|20)\d{2})(?!\d)")
_DOB_LABEL = _rx(r"(?:Date{S}*o[ft]{S}*B[il1]r[tl]h|জন্ম{S}*তারিখ){S}*[:;ঃ.\-]*", re.IGNORECASE)
_NID_LABEL = _rx(
    r"(?<![A-Za-z])(?:N[I1l]D(?:{S}*(?:N[o0]|Number))?|[I1l]D{S}*(?:N[o0]|Number))(?![A-Za-z]){S}*[:;.\-]*",
    re.IGNORECASE,
)
_FATHER_LABEL = _rx(
    "^{NL}{0,3}(?:পিতার{S}*নাম|পিতা|পিত(?![\u0985-\u09d7])|Father(?:'?s)?(?:{S}*Name)?(?![A-Za-z])){S}*[:;ঃ।.\\-]*",
    re.IGNORECASE,
)
_MOTHER_LABEL = _rx(
    "^{NL}{0,3}(?:মাতার{S}*নাম|মাতা|Mother(?:'?s)?(?:{S}*Name)?(?![A-Za-z])){S}*[:;ঃ।.\\-]*", re.IGNORECASE
)
_SPOUSE_LABEL = _rx(
    "^{NL}{0,3}(?:স্বামী(?:{S}*/{S}*স্ত্রী)?|স্ত্রী|(?:Husband|Wife|Spouse)(?:'?s)?(?:{S}*Name)?(?![A-Za-z]))"
    "{S}*[:;ঃ।.\\-]*",
    re.IGNORECASE,
)
_NAME_BN_LABEL = _rx("^{NL}{0,3}নাম(?![\u0985-\u09d7]){S}*[:;ঃ।.\\-]*")
_NAME_EN_LABEL = _rx(r"^{NL}{0,3}(?:[A-Za-z]{1,2}{S}+)?Na(?:m|rn)e(?![A-Za-z]){S}*[:;.\-]*", re.IGNORECASE)

# Engines often misread the first letter (রিকানা, প্রিকানা); such a word counts only when a colon follows.
_ADDRESS_LABEL = _rx(
    "^{NL}{0,3}(?:বর্তমান{S}*)?(?:ঠিকানা?|[\u0995-\u09b9](?:\u09cd[\u0995-\u09b9])?িকানা(?={S}*[:;ঃ])){S}*[:;ঃ।.\\-]*"
)

# The English labels, also with their first word misread, and the machine-readable lines. Those are
# sometimes read as Bangla without their "<" marks, but still show a run of digits no address has.
_AFTER_ADDRESS = _rx(
    r"রক্তের|রক্ত{S}*গ্রুপ|Blood|(?:{B}[A-Za-z]+{S}+)?Group{S}*[:;]|জন্ম{S}*স্থান|Place{S}*of{S}*Birth"
    r"|(?:{B}[A-Za-z]+{S}+)?of{S}*Birth|প্রদানের|প্রদানকারী|Issue{S}*Date|I<BGD|[A-Z0-9]*<<|{NS}*\d{8}",
    re.IGNORECASE,
)

# ---------------------------------------------------------------- .NET string helpers


def dotnet_trim(text: str, chars: str = _WS_CHARS) -> str:
    """string.Trim: without arguments it removes .NET whitespace."""
    return text.strip(chars)


def upper_invariant(text: str) -> str:
    """Upper case one character at a time, as ToUpperInvariant and OrdinalIgnoreCase do (no "ß" -> "SS")."""
    return "".join(u if len(u := c.upper()) == 1 else c for c in text)


def _is_ascii_letter(c: str) -> bool:
    return "A" <= c <= "Z" or "a" <= c <= "z"


def _is_ascii_digit(c: str) -> bool:
    return "0" <= c <= "9"


def _is_letter_or_digit(c: str) -> bool:
    category = unicodedata.category(c)
    return category[0] == "L" or category == "Nd"


def _max_nullable(values) -> float | None:
    """Enumerable.Max over double?: nulls are skipped; null if there is no value."""
    present = [v for v in values if v is not None]
    return max(present) if present else None


# ---------------------------------------------------------------- front


def parse(passes: list[OcrPass]) -> list[NidField]:
    candidates = [c for p in passes for c in _parse_pass(p)]

    fields: list[NidField] = []
    for key, label in FIELDS:
        # Prefer labelled, valid values that several OCR passes agree on.
        groups: dict[str, list[_Candidate]] = {}
        for c in candidates:
            if c.key == key:
                groups.setdefault(c.value, []).append(c)

        best = None
        best_score = None
        for value, group in groups.items():
            confidence = _max_nullable(c.confidence for c in group)
            valid = any(c.valid for c in group)
            score = (
                (confidence if confidence is not None else 0)
                + (len(group) - 1) * 8
                + (40 if any(c.from_label for c in group) else 0)
                + (50 if valid else 0)
            )
            # Stable: the first of equal scores wins.
            if best_score is None or score > best_score:
                best, best_score = (value, confidence, valid), score

        # No value scores 0; a value from an engine without confidence keeps null.
        if best is None:
            fields.append(NidField(key, label, None, 0.0, False))
        else:
            fields.append(NidField(key, label, best[0], best[1], best[2]))
    return fields


def _parse_pass(ocr_pass: OcrPass) -> list[_Candidate]:
    lines = [
        _Line(text, line.confidence)
        for line in ocr_pass.lines
        for text in _split_at_trailing_label(_normalize(line.text))
    ]
    lines = [line for line in lines if len(line.text) > 0]
    found: list[_Candidate] = []

    for i in range(len(lines)):
        label = _match_label(lines[i].text)
        if label is None:
            continue
        key, remainder = label

        candidate = _build(key, remainder, lines[i].confidence, from_label=True)

        # Smart-card layout: the value sits on the line below its label.
        if candidate is None and i + 1 < len(lines) and _match_label(lines[i + 1].text) is None:
            candidate = _build(key, lines[i + 1].text, lines[i + 1].confidence, from_label=True)

        if candidate is not None:
            found.append(candidate)

        # Some engines join the date of birth and the NID number into one line.
        if key == DOB:
            second = _NID_LABEL.search(remainder)
            if second is not None:
                nid = _build(NID, remainder[second.end():], lines[i].confidence, from_label=True)
                if nid is not None:
                    found.append(nid)

    found.extend(_fallbacks(lines))
    found.extend(_parents_by_position(lines))
    return found


def _parents_by_position(lines: list[_Line]) -> list[_Candidate]:
    """
    The parents' labels on smart cards are tiny and faint, so engines often drop or misread them. Their
    names are still the Bangla lines between the English name and the date of birth, father first.
    """
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if not _is_header(line.text)
            and (_UPPER_CASE_NAME.search(line.text) is not None or _label_key(line.text) == NAME_EN)
        ),
        -1,
    )
    if start < 0:
        return []
    # A "Name" label on its own line: the English name is the line below.
    first = _match_label(lines[start].text)
    if first is not None and first[0] == NAME_EN and _clean_english(first[1]) is None:
        start += 1

    labelled: set[str] = set()
    names: list[_Line] = []
    i = start + 1
    while i < len(lines):
        text = lines[i].text
        if _DOB_LABEL.search(text) or _NID_LABEL.search(text) or _find_date(text) is not None:
            break

        label = _match_label(text)
        if label is not None:
            key, remainder = label
            labelled.add(key)
            # Its value is on the next line, which the label has already claimed.
            if _build(key, remainder, None, from_label=True) is None:
                i += 1
        # Vision-language models sometimes repeat the father's line where the mother's label is.
        elif _mostly_bangla(text):
            name = _clean_bangla(text)
            if name is not None and _looks_like_name(name) and all(n.text != name for n in names):
                names.append(replace(lines[i], text=name))
        i += 1

    slots = [k for k in (FATHER, MOTHER) if k not in labelled]
    # With a line missing, there is no telling whose name is left: a wrong field is worse than none.
    if len(names) < len(slots):
        return []
    # A single word among more lines than names is more likely a label the model rewrote ("মোহাম্মদ").
    if len(names) > len(slots):
        kept = ([n for n in names if " " in n.text] + [n for n in names if " " not in n.text])[: len(slots)]
        names = sorted(kept, key=names.index)

    # A single word is kept, but loses to a full name from another pass.
    return [_Candidate(key, line.text, line.confidence, " " in line.text, False) for key, line in zip(slots, names, strict=False)]


def _looks_like_name(value: str) -> bool:
    """Not a single short word, which is more likely a misread label ("শিতা") than a name."""
    return " " in value or len(value) >= 5


def _split_at_trailing_label(text: str) -> list[str]:
    """
    Vision-language models may append the next field's label to a value ("MD. NAME পিতা"). Moves it to
    its own line, so the value stays clean and the following line is read as that label's value.
    """
    match = _TRAILING_LABEL.search(text)
    return [text[: match.start()], match.group("label")] if match else [text]


def _fallbacks(lines: list[_Line]) -> list[_Candidate]:
    """Guesses for values whose label was not recognised."""
    found: list[_Candidate] = []
    for i in range(len(lines)):
        text, confidence = lines[i].text, lines[i].confidence
        if _is_header(text):
            continue

        found_date = _find_date(text)
        if found_date is not None:
            found.append(_Candidate(DOB, found_date, confidence, True, False))
        else:
            number = _LOOSE_NUMBER.search(text)
            if number is not None:
                digits = _NON_DIGIT.sub("", number.group(0))
                if _is_valid_nid_length(len(digits)):
                    found.append(_Candidate(NID, digits, confidence, True, False))

        if _UPPER_CASE_NAME.search(text):
            found.append(_Candidate(NAME_EN, text.strip(" ."), confidence, True, False))

            # The Bangla name is printed directly above the English one (skipping the "Name" label).
            for j in range(i - 1, max(0, i - 2) - 1, -1):
                if _match_label(lines[j].text) is not None:
                    continue
                if not _is_header(lines[j].text) and _mostly_bangla(lines[j].text):
                    bn = _clean_bangla(lines[j].text)
                    if bn is not None:
                        found.append(_Candidate(NAME_BN, bn, lines[j].confidence, True, False))
                break
    return found


def _label_key(text: str) -> str | None:
    label = _match_label(text)
    return None if label is None else label[0]


def _match_label(text: str) -> tuple[str, str] | None:
    dob = _DOB_LABEL.search(text)
    if dob is not None:
        return DOB, text[dob.end():]
    nid = _NID_LABEL.search(text)
    if nid is not None:
        return NID, text[nid.end():]

    # Order matters: "পিতার নাম" must not be read as "নাম".
    for key, regex in (
        (FATHER, _FATHER_LABEL),
        (MOTHER, _MOTHER_LABEL),
        (SPOUSE, _SPOUSE_LABEL),
        (NAME_BN, _NAME_BN_LABEL),
        (NAME_EN, _NAME_EN_LABEL),
    ):
        m = regex.search(text)
        if m is not None:
            return key, text[m.end():]

    return None


def _build(key: str, raw: str, confidence: float | None, from_label: bool) -> _Candidate | None:
    if key == DOB:
        found_date = _find_date(raw)
        return None if found_date is None else _Candidate(key, found_date, confidence, True, from_label)

    if key == NID:
        digits = _NON_DIGIT.sub("", _repair_digits(raw))
        return None if len(digits) < 8 else _Candidate(key, digits, confidence, _is_valid_nid_length(len(digits)), from_label)

    if key == NAME_BN:
        bn = _clean_bangla(raw)
        return None if bn is None else _Candidate(key, bn, confidence, True, from_label)

    if key == NAME_EN:
        en = _clean_english(raw)
        return None if en is None else _Candidate(key, en, confidence, True, from_label)

    name = _clean_bangla(raw) if _mostly_bangla(raw) else _clean_english(raw)
    return None if name is None else _Candidate(key, name, confidence, True, from_label)


def _normalize(text: str) -> str:
    return dotnet_trim(_WHITESPACE.sub(" ", unicodedata.normalize("NFC", text).replace("|", " ")))


def _is_header(text: str) -> bool:
    upper = upper_invariant(text)
    return any(upper_invariant(unicodedata.normalize("NFC", w)) in upper for w in HEADER_WORDS)


def _is_valid_nid_length(length: int) -> bool:
    return length in (10, 13, 17)


def _is_bangla(c: str) -> bool:
    return "\u0980" <= c <= "\u09ff"


def _mostly_bangla(text: str) -> bool:
    bangla = sum(1 for c in text if _is_bangla(c))
    latin = sum(1 for c in text if _is_ascii_letter(c))
    return bangla > latin


def _clean_bangla(raw: str) -> str | None:
    # The label is already cut off, so a colon after a Bangla letter is a visarga: "মো: রহিম" is "মোঃ রহিম".
    value = _WHITESPACE.sub(" ", _NOT_BANGLA_NAME.sub(" ", bangla_text.clean_name(raw))).strip(" .-ঃ")
    # U+0985..U+09B9 are Bangla vowels and consonants.
    return value if sum(1 for c in value if "\u0985" <= c <= "\u09b9") >= 2 else None


def _clean_english(raw: str) -> str | None:
    words = [w for w in _WHITESPACE.sub(" ", _NOT_ENGLISH_NAME.sub(" ", raw)).strip(" .-'").split(" ") if w]

    # Drop speckle noise that OCR appends after the name.
    while len(words) > 1 and len(words[-1]) <= 2 and not any("A" <= c <= "Z" for c in words[-1]):
        words.pop()

    value = " ".join(words)
    return value if sum(1 for c in value if _is_ascii_letter(c)) >= 3 else None


_REPAIRS = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "i": "1", "!": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "B": "8",
})


def _repair_digits(text: str) -> str:
    """Converts Bangla digits and fixes letters OCR confuses with digits."""
    tokens = [t for t in _to_ascii_digits(text).split(" ") if t]
    # Only repair tokens that are already mostly numeric.
    return " ".join(
        token if sum(1 for c in token if _is_ascii_digit(c)) * 2 < len(token) else token.translate(_REPAIRS)
        for token in tokens
    )


_BANGLA_DIGITS = str.maketrans({chr(0x09E6 + d): str(d) for d in range(10)})


def _to_ascii_digits(text: str) -> str:
    return text.translate(_BANGLA_DIGITS)


def _find_date(text: str) -> str | None:
    """Returns the first plausible date in the text as yyyy-MM-dd."""
    ascii_text = _to_ascii_digits(text)
    match = _NAMED_MONTH_DATE.search(ascii_text)
    if match is None:
        match = _NUMERIC_DATE.search(ascii_text)
    if match is None:
        return None

    def digits(s: str) -> str:
        return s.replace("O", "0").replace("o", "0")

    month_text = match.group("m")
    if not all(_is_ascii_digit(c) for c in month_text):
        month_text = month_text.replace("0", "O")  # "0ct" -> "Oct"
        prefix = upper_invariant(month_text[:3])
        month = next((i for i, n in enumerate(_MONTHS) if upper_invariant(n) == prefix), -1) + 1
    else:
        month = int(month_text)

    day = int(digits(match.group("d")))
    year = int(digits(match.group("y")))
    if month < 1 or month > 12 or day < 1 or day > calendar.monthrange(year, month)[1]:
        return None

    found = date(year, month, day)
    if found > datetime.now(timezone.utc).date() or year < 1900:
        return None
    return found.strftime("%Y-%m-%d")


# ---------------------------------------------------------------- back


def parse_address(back_passes: list[OcrPass]) -> NidField:
    """Reads the address from the back of the card, where it runs over several lines."""
    # Prefer a Bangla value that several OCR passes agree on.
    groups: dict[str, list[_Line]] = {}
    for p in back_passes:
        found = _find_address(p)
        if found is not None:
            groups.setdefault(found.text, []).append(found)

    def sort_key(item):
        value, group = item
        confidence = _max_nullable(a.confidence for a in group)
        # .NET orders a null confidence below every number.
        return (_mostly_bangla(value), len(group), confidence is not None, confidence or 0, len(value))

    if not groups:
        return NidField("address", "Address", None, 0.0, False)
    # sorted() with reverse=True stays stable, so equal keys keep the passes' order, like OrderByDescending.
    value, group = sorted(groups.items(), key=sort_key, reverse=True)[0]
    confidence = _max_nullable(a.confidence for a in group)
    return NidField("address", "Address", value, confidence, _mostly_bangla(value))


def _find_address(ocr_pass: OcrPass) -> _Line | None:
    """The lines from the address label up to whatever is printed after the address, joined."""
    parts: list[str] = []
    confidences: list[float | None] = []
    started = False

    for line in ocr_pass.lines:
        text = _normalize(line.text)
        if not started:
            label = _ADDRESS_LABEL.search(text)
            if label is None:
                continue
            started = True
            text = text[label.end() - label.start():]
        elif not any(_is_bangla(c) for c in text) and any(_is_ascii_letter(c) for c in text):
            break  # English labels, the barcode or the machine-readable lines

        end = _AFTER_ADDRESS.search(text)
        if end is not None:
            text = text[: end.start()]

        if any(_is_letter_or_digit(c) for c in text):
            parts.append(text)
            confidences.append(line.confidence)

        if end is not None or len(parts) == MAX_ADDRESS_LINES:
            break

    value = _WHITESPACE.sub(" ", " ".join(parts)).strip(" ,-:;।")
    # U+0985..U+09B9 are Bangla vowels and consonants.
    if sum(1 for c in value if "\u0985" <= c <= "\u09b9") < 2:
        return None
    present = [c for c in confidences if c is not None]
    # Enumerable.Average over double?: nulls are skipped; null if there is no value.
    return _Line(value, sum(present) / len(present) if present else None)
