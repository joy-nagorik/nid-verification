"""Turns OCR text from KYC documents into named fields.

Three documents, each with its own fields:
  etin    the NBR e-TIN certificate: TIN, names, addresses, taxes circle and zone, issue date
  bank    a bank cheque leaf or a bank statement: bank, branch, account name and number, routing number, and the
          cheque number (cheque) or the period and balances (statement)
  income  a source-of-fund or income document: salary certificate, pay slip, tax return, trade licence and so on

Most fields follow a label ("Account No: ..."), on the same line or the next. Patterns cover the rest: the TIN's 12
digits, amounts, dates, and the digits of a cheque's MICR line. Vision-language models may answer in Markdown or
HTML (tables especially); that markup is removed first.
"""

from __future__ import annotations

import calendar
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timezone

from .config import InputError
from .models import NidField, OcrPass
from .nid_parser import _find_date as _day_first_date  # the NID's date reader: "05 Mar 1990", "05/03/1990"


@dataclass(frozen=True)
class DocumentType:
    id: str
    title: str
    # The label of the check that says whether the document was read.
    check_label: str
    fields: tuple[tuple[str, str], ...]
    # Phrases (lower case) that show a page is this kind of document.
    keywords: tuple[str, ...]
    # The field with the person's (or account holder's) name, compared with the NID.
    name_key: str


ETIN = DocumentType(
    "etin",
    "e-TIN certificate",
    "e-TIN read",
    (
        ("tinNumber", "TIN"),
        ("name", "Name"),
        ("fatherName", "Father's / husband's name"),
        ("motherName", "Mother's name"),
        ("currentAddress", "Current address"),
        ("permanentAddress", "Permanent address"),
        ("taxesCircle", "Taxes circle"),
        ("taxesZone", "Taxes zone"),
        ("status", "Taxpayer status"),
        ("issueDate", "Issue date"),
    ),
    (
        "tin certificate",
        "taxpayer's identification number",
        "taxpayer identification number",
        "national board of revenue",
        "registered taxpayer",
        "taxes circle",
        "taxes zone",
        "e-tin",
        "জাতীয় রাজস্ব বোর্ড",
        "করদাতা",
    ),
    "name",
)

BANK = DocumentType(
    "bank",
    "Bank cheque or statement",
    "Bank document read",
    (
        ("documentKind", "Document"),
        ("bankName", "Bank"),
        ("branch", "Branch"),
        ("accountName", "Account name"),
        ("accountNumber", "Account number"),
        ("routingNumber", "Routing number"),
        ("chequeNumber", "Cheque number"),
        ("statementPeriod", "Statement period"),
        ("openingBalance", "Opening balance"),
        ("closingBalance", "Closing balance"),
        ("currency", "Currency"),
    ),
    (
        "bank",
        "account",
        "a/c",
        "cheque",
        "routing",
        "statement",
        "balance",
        "branch",
        "or bearer",
        "ব্যাংক",
        "হিসাব",
    ),
    "accountName",
)

INCOME = DocumentType(
    "income",
    "Source of fund or income document",
    "Income document read",
    (
        ("documentKind", "Document"),
        ("name", "Name"),
        ("organization", "Employer / organisation"),
        ("designation", "Designation"),
        ("tinNumber", "TIN"),
        ("monthlyIncome", "Monthly income"),
        ("annualIncome", "Annual income"),
        ("period", "Period / assessment year"),
        ("issueDate", "Issue date"),
    ),
    (
        "salary",
        "income",
        "pay slip",
        "payslip",
        "assessment year",
        "return of income",
        "trade licen",
        "remittance",
        "pension",
        "rent",
        "employee",
        "designation",
        "আয়",
        "বেতন",
    ),
    "name",
)

DOCUMENT_TYPES: dict[str, DocumentType] = {t.id: t for t in (ETIN, BANK, INCOME)}


def select(text: str | None) -> DocumentType:
    value = (text or "").strip().lower()
    if value not in DOCUMENT_TYPES:
        raise InputError(f"Unknown document type '{value}'. Use one of: {', '.join(DOCUMENT_TYPES)}.")
    return DOCUMENT_TYPES[value]


# ---------------------------------------------------------------- lines


@dataclass(frozen=True)
class _Line:
    text: str
    confidence: float | None


@dataclass(frozen=True)
class _Value:
    value: str
    confidence: float | None
    valid: bool


_HTML_CELL = re.compile(r"</t[dh]>\s*<t[dh][^>]*>", re.IGNORECASE)
_HTML_TAG = re.compile(r"<[^>]+>")
_HTML_BREAK = re.compile(r"</tr>|<br\s*/?>|</p>|</div>|</h\d>", re.IGNORECASE)
_MARKUP = re.compile(r"\*\*|__|`|^#{1,6}\s*|^\s*[•*]\s+|^\s*-\s+(?=\D)")
_TABLE_RULE = re.compile(r":?-{2,}:?")
_SPACES = re.compile(r"[ \t\u00a0]+")


def clean_line(text: str) -> str:
    """One line without Markdown or HTML; a table row "| Account No | 123 |" becomes "Account No: 123"."""
    text = unicodedata.normalize("NFC", text)
    text = _HTML_TAG.sub(" ", _HTML_CELL.sub(" | ", text))
    text = _MARKUP.sub("", text.strip())
    if "|" in text:
        cells = [c.strip() for c in text.strip().strip("|").split("|")]
        cells = [c for c in cells if c and not _TABLE_RULE.fullmatch(c)]
        text = ": ".join(cells) if len(cells) == 2 else "  ".join(cells)
    return _SPACES.sub(" ", text).strip()


def lines_of(ocr_pass: OcrPass) -> list[_Line]:
    lines: list[_Line] = []
    for line in ocr_pass.lines:
        for part in _HTML_BREAK.split(line.text.replace("\r", "\n")):
            for piece in part.split("\n"):
                text = clean_line(piece)
                if text:
                    lines.append(_Line(text, line.confidence))
    return lines


# ---------------------------------------------------------------- labels


@dataclass(frozen=True)
class _Label:
    key: str
    rx: re.Pattern[str]


@dataclass(frozen=True)
class _Hit:
    start: int
    end: int  # after the label and its separator
    key: str
    separated: bool


def _labels(spec: list[tuple[str, str]]) -> list[_Label]:
    """
    Keys starting with "_" are labels that only end the value before them ("Address:", "Date:"). In a pattern the
    longer alternatives come first: "Name of the Assessee" before "Name", which would match first.
    """
    return [_Label(key, re.compile(rf"(?<![A-Za-z0-9])(?:{pattern})(?![A-Za-z])", re.IGNORECASE)) for key, pattern in spec]


_SEPARATOR = re.compile(r"\s*(?:[:;：=]|[-–—](?!\s*\d)|\.(?=\s))+\s*")
# What may come before a label at the start of a line: "3.", "(b)", "•".
_NUMBERING = re.compile(r"\W{0,3}(?:\(?\d{1,2}\s*[.)]\s*|\(?[a-z]\)\s*)?\W{0,2}", re.IGNORECASE)


def _hits(text: str, labels: list[_Label]) -> list[_Hit]:
    """
    The labels in a line. A label needs a colon or similar after it, unless it starts the line. A label inside a
    longer one ("Name" in "Account Name") does not count.
    """
    found: list[_Hit] = []
    for label in labels:
        for match in label.rx.finditer(text):
            separator = _SEPARATOR.match(text, match.end())
            at_start = _NUMBERING.fullmatch(text[: match.start()]) is not None
            if separator is None and not at_start:
                continue
            end = separator.end() if separator is not None else match.end()
            found.append(_Hit(match.start(), end, label.key, separator is not None))

    found.sort(key=lambda h: (h.start, -(h.end - h.start)))
    kept: list[_Hit] = []
    for hit in found:
        if any(hit.start < k.end and k.start < hit.end for k in kept):
            continue
        kept.append(hit)
    return sorted(kept, key=lambda h: h.start)


def labelled(lines: list[_Line], labels: list[_Label], multiline: frozenset[str] = frozenset()) -> dict[str, list[_Value]]:
    """
    Every value given after a label, by key, in reading order. The value is the rest of the line up to the next
    label, or the next line when the label ends its line. Keys in `multiline` (addresses) also take up to two more
    lines, until a line with a label.
    """
    hits = [_hits(line.text, labels) for line in lines]
    found: dict[str, list[_Value]] = {}
    for i, line in enumerate(lines):
        for j, hit in enumerate(hits[i]):
            if hit.key.startswith("_"):
                continue
            stop = hits[i][j + 1].start if j + 1 < len(hits[i]) else len(line.text)
            value = line.text[hit.end : stop].strip(" :;,|-–")
            k = i + 1
            if not value:
                # Without a colon, a label must have its value beside it.
                if not hit.separated or k >= len(lines) or hits[k]:
                    continue
                value, k = lines[k].text, k + 1
            if hit.key in multiline:
                extra = 0
                while k < len(lines) and extra < 2 and not hits[k] and j + 1 >= len(hits[i]):
                    value = f"{value}, {lines[k].text}"
                    k, extra = k + 1, extra + 1
            found.setdefault(hit.key, []).append(_Value(value, line.confidence, True))
    return found


# ---------------------------------------------------------------- values

_BANGLA_DIGITS = str.maketrans({chr(0x09E6 + d): str(d) for d in range(10)})
_DIGIT_RUN = re.compile(r"\d[\d \-]*\d|\d")
_ORDINAL = re.compile(r"(?<=\d)(?:st|nd|rd|th)\b", re.IGNORECASE)
_MONTH_FIRST = re.compile(
    r"(?P<m>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+(?P<d>\d{1,2}),?\s+(?P<y>(?:19|20)\d{2})",
    re.IGNORECASE,
)
_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
_AMOUNT = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|(?<![\d.,])\d+(?:\.\d{1,2})?")
_NAME_STOP = re.compile(r"\s{2,}|\s+(?:S/O|D/O|W/O|C/O|Son\s+of|Daughter\s+of|Wife\s+of)\b|,", re.IGNORECASE)
_NOT_NAME = re.compile(r"[^A-Za-z\u0980-\u09ff .'’\-()]")
_BANGLA = re.compile(r"[\u0980-\u09ff]")


def to_ascii(text: str) -> str:
    return text.translate(_BANGLA_DIGITS)


def digits_of(text: str, lengths: range) -> str | None:
    """The first run of digits (spaces and dashes allowed inside) with a length in `lengths`."""
    for run in _DIGIT_RUN.findall(to_ascii(text)):
        digits = re.sub(r"\D", "", run)
        if len(digits) in lengths:
            return digits
    return None


def date_of(text: str) -> str | None:
    """The first plausible date as yyyy-MM-dd: "05 Mar 2024", "05/03/2024", "March 5, 2024", "5th March 2024"."""
    text = _ORDINAL.sub("", to_ascii(text))
    found = _day_first_date(text)
    if found is not None:
        return found
    match = _MONTH_FIRST.search(text)
    if match is None:
        return None
    month = _MONTHS.index(match.group("m").upper()[:3]) + 1
    day, year = int(match.group("d")), int(match.group("y"))
    if day < 1 or day > calendar.monthrange(year, month)[1]:
        return None
    value = date(year, month, day)
    return None if value > datetime.now(timezone.utc).date() else value.isoformat()


def amount_of(text: str) -> str | None:
    """The first amount of money, as "85,000.00". Dates, and small numbers without a decimal point, are skipped."""
    text = to_ascii(text)
    for match in _AMOUNT.finditer(text):
        token = match.group(0)
        after = text[match.end() : match.end() + 2]
        before = text[max(0, match.start() - 2) : match.start()]
        if re.match(r"[/\-.]\d", after) or re.match(r"\d[/\-.]", before):
            continue
        value = float(token.replace(",", ""))
        if value <= 0 or ("," not in token and "." not in token and value < 100):
            continue
        return f"{value:,.2f}"
    return None


def name_of(text: str) -> str | None:
    """A person's or company's name: what comes before "S/O", a comma or a wide gap, letters only."""
    text = _NAME_STOP.split(text, maxsplit=1)[0]
    text = _SPACES.sub(" ", _NOT_NAME.sub("", text)).strip(" .-'’()")
    letters = sum(c.isalpha() for c in text)
    return text if letters >= 3 and len(text) <= 80 else None


def text_of(text: str, longest: int = 160) -> str | None:
    text = _SPACES.sub(" ", text).strip(" .,:;-|")
    return text if 2 <= len(text) <= longest else None


def _first(values: list[_Value] | None, build) -> _Value | None:
    """The first value that builds into a valid one, else the first that builds at all."""
    built: list[_Value] = []
    for v in values or []:
        result = build(v.value)
        if result is None:
            continue
        value, valid = result if isinstance(result, tuple) else (result, True)
        built.append(_Value(value, v.confidence, valid))
    return next((b for b in built if b.valid), built[0] if built else None)


def _tin(text: str) -> tuple[str, bool] | None:
    tin = digits_of(text, range(12, 13))
    if tin is not None:
        return tin, True
    other = digits_of(text, range(9, 16))
    return (other, False) if other is not None else None


def _account(text: str) -> tuple[str, bool] | None:
    digits = digits_of(text, range(6, 25))
    return (digits, 8 <= len(digits) <= 20) if digits is not None else None


def _routing(text: str) -> tuple[str, bool] | None:
    digits = digits_of(text, range(5, 12))
    return (digits, len(digits) == 9) if digits is not None else None


def _kind(text: str, kinds: list[tuple[str, tuple[str, ...]]]) -> str | None:
    """The kind whose phrases appear most often in the (lower-case) text; the first on a tie."""
    scores = [(sum(text.count(p) for p in phrases), -i, kind) for i, (kind, phrases) in enumerate(kinds)]
    best = max(scores)
    return best[2] if best[0] > 0 else None


def _built(value: str | None) -> _Value | None:
    return _Value(value, None, True) if value is not None else None


# ---------------------------------------------------------------- e-TIN certificate

_TIN_LABEL = r"(?:e-?\s*)?TIN(?:\s*(?:No|Number))?\.?|Taxpayer['’]?s?\s*Identification\s*Number(?:\s*\(TIN\))?"
_PREVIOUS_TIN_LABEL = r"(?:Previous|Old)\s*TIN(?:\s*(?:No|Number))?\.?"

_ETIN_LABELS = _labels(
    [
        ("_previousTin", _PREVIOUS_TIN_LABEL),
        ("tinNumber", _TIN_LABEL),
        ("name", r"Name\s*of\s*(?:the\s*)?(?:Taxpayer|Assessee)|Taxpayer['’]?s?\s*Name|Name"),
        ("fatherName", r"Father['’]?s?\s*(?:/\s*Husband['’]?s?\s*)?Name(?:\s*/\s*Husband['’]?s?\s*Name)?"),
        ("motherName", r"Mother['’]?s?\s*Name"),
        ("currentAddress", r"(?:Current|Present|Mailing)\s*Address"),
        ("permanentAddress", r"Permanent\s*Address"),
        ("taxesCircle", r"Taxes\s*Circle|Circle"),
        ("taxesZone", r"Taxes\s*Zone|Zone"),
        ("status", r"(?:Taxpayer['’]?s?\s*)?Status"),
        ("issueDate", r"(?:Issue\s*)?Date(?:\s*of\s*Issue)?"),
    ]
)
_CERTIFY_NAME = re.compile(r"certify\s+that\s+(.{3,80}?)\s+is\s+a\s+registered", re.IGNORECASE)
_CIRCLE = re.compile(r"Taxes\s*Circle\s*[-–:]?\s*(\d{1,3}(?:\s*\([A-Za-z .\-]+\))?)", re.IGNORECASE)
_ZONE = re.compile(r"Taxes\s*Zone\s*[-–:]?\s*(\d{1,2}(?:\s*,\s*[A-Za-z]+)?)", re.IGNORECASE)
_TIN_WORD = re.compile(r"(?<![A-Za-z])TIN(?![A-Za-z])", re.IGNORECASE)
_PREVIOUS = re.compile(r"previous|old", re.IGNORECASE)


def _parse_etin(lines: list[_Line], text: str) -> dict[str, _Value]:
    found = labelled(lines, _ETIN_LABELS, frozenset({"currentAddress", "permanentAddress"}))
    out: dict[str, _Value | None] = {
        "tinNumber": _first(found.get("tinNumber"), _tin),
        "name": _first(found.get("name"), name_of),
        "fatherName": _first(found.get("fatherName"), name_of),
        "motherName": _first(found.get("motherName"), name_of),
        "currentAddress": _first(found.get("currentAddress"), lambda t: text_of(t, 200)),
        "permanentAddress": _first(found.get("permanentAddress"), lambda t: text_of(t, 200)),
        "taxesCircle": _first(found.get("taxesCircle"), text_of),
        "taxesZone": _first(found.get("taxesZone"), text_of),
        "status": _first(found.get("status"), lambda t: text_of(t, 60)),
        "issueDate": _first(found.get("issueDate"), date_of),
    }
    if out["tinNumber"] is None or not out["tinNumber"].valid:
        # A line with "TIN" on it, else any 12 digits on the page; never the previous TIN.
        current = [_Value(l.text, l.confidence, True) for l in lines if not _PREVIOUS.search(l.text)]
        near = [v for v in current if _TIN_WORD.search(v.value)]
        twelve = lambda t: digits_of(t, range(12, 13))  # noqa: E731
        out["tinNumber"] = _first(near, twelve) or _first(current, twelve) or out["tinNumber"]
    if out["name"] is None and (match := _CERTIFY_NAME.search(text.replace("\n", " "))):
        out["name"] = _built(name_of(match.group(1)))
    if out["taxesCircle"] is None and (match := _CIRCLE.search(text)):
        out["taxesCircle"] = _built(text_of(match.group(1)))
    if out["taxesZone"] is None and (match := _ZONE.search(text)):
        out["taxesZone"] = _built(text_of(match.group(1)))
    return {k: v for k, v in out.items() if v is not None}


# ---------------------------------------------------------------- bank cheque or statement

_BANK_LABELS = _labels(
    [
        ("bankName", r"Bank['’]?s?\s*Name|Name\s*of\s*(?:the\s*)?Bank"),
        ("branch", r"Branch(?:\s*Name)?|Name\s*of\s*(?:the\s*)?Branch"),
        (
            "accountName",
            r"A/?C\.?\s*(?:Name|Title)|Account\s*(?:Name|Title|Holder(?:['’]?s)?(?:\s*Name)?)|Customer\s*Name"
            r"|Name\s*of\s*(?:the\s*)?Account(?:\s*Holder)?|Name",
        ),
        (
            "accountNumber",
            r"A/?C\.?\s*(?:No|Number|#)\.?|Account\s*(?:No|Number|#)\.?|Acc(?:t|ount)?\.?\s*No\.?|হিসাব\s*(?:নং|নম্বর)",
        ),
        ("routingNumber", r"Routing\s*(?:No|Number|Code)?\.?"),
        ("chequeNumber", r"(?:Cheque|Check|Chq)\.?\s*(?:No|Number|#)\.?"),
        ("statementPeriod", r"Statement\s*Period|Period|Statement\s*From|From"),
        ("openingBalance", r"Opening\s*Balance|Balance\s*(?:B/?F|Brought\s*Forward|Forward)|Beginning\s*Balance"),
        (
            "closingBalance",
            r"Closing\s*Balance|Ending\s*Balance|Balance\s*C/?F|Available\s*Balance|Current\s*Balance|Ledger\s*Balance",
        ),
        ("currency", r"Currency"),
        ("_address", r"(?:Customer\s*)?Address"),
        ("_date", r"(?:Statement\s*|Print(?:ing)?\s*)?Date"),
        ("_type", r"(?:Account|A/?C)\s*Type|Product(?:\s*Name)?"),
    ]
)
_BANK_KINDS = [
    (
        "Bank statement",
        ("statement", "opening balance", "closing balance", "transaction", "debit", "credit", "withdrawal", "deposit"),
    ),
    ("Cheque", ("cheque", "pay to", "or bearer", "or order", "a/c payee", "taka", "the sum of", "signature")),
]
_BANK_WORD = re.compile(r"^Bank[,.:;]?$", re.IGNORECASE)
_BANK_SUFFIX = {"LIMITED", "LTD", "PLC", "BANGLADESH", "(BANGLADESH)", "ASIA", "AL-FALAH", "ALFALAH"}
_NOT_BANK_WORD = {"THE", "YOUR", "OUR", "OF", "BY", "TO", "AND", "FROM", "IN", "AT", "FOR", "STATEMENT", "ACCOUNT",
                  "A/C", "NAME", "BANK", "CUSTOMER", "DEAR"}
_BRANCH = re.compile(r"((?:[A-Z][A-Za-z.'\-]*[ \t]+){1,3})Branch\b")
_PERIOD_SPLIT = re.compile(r"\s+(?:to|till|until|upto)\s*:?\s+|\s+[-–—]\s+", re.IGNORECASE)
_CURRENCY = [
    ("BDT", re.compile(r"\bBDT\b|\bTaka\b|\bTk\.?(?=\s|\d)|৳", re.IGNORECASE)),
    ("USD", re.compile(r"\bUSD\b|US\$")),
    ("EUR", re.compile(r"\bEUR\b|€")),
    ("GBP", re.compile(r"\bGBP\b|£")),
]


def bank_name_of(lines: list[_Line]) -> _Value | None:
    """A name ending in "Bank" (with Limited, PLC and the like after it), or "Bank Asia": capitalised words only."""
    for line in lines:
        words = line.text.split()
        for i, word in enumerate(words):
            if not _BANK_WORD.match(word):
                continue
            start = i
            while start > 0 and i - start < 5 and words[start - 1][:1].isupper() and (
                words[start - 1].strip(",.:;").upper() not in _NOT_BANK_WORD
            ):
                start -= 1
            end = i + 1
            while end < len(words) and end - i <= 2 and words[end].strip(",.:;").upper() in _BANK_SUFFIX:
                end += 1
            own = [w for w in words[start:i] + words[i + 1 : end] if w.strip(",.:;()").upper() not in _NOT_BANK_WORD]
            if own:
                return _Value(" ".join(words[start:end]).strip(",;:"), line.confidence, True)
    return None


def micr_of(lines: list[_Line]) -> dict[str, _Value]:
    """
    The cheque's machine-readable bottom line: groups of digits with few letters. In Bangladesh it holds the
    cheque number (7 digits), the routing number (9) and the account number (usually 13).
    """
    for line in reversed(lines):
        text = to_ascii(line.text)
        groups = re.findall(r"\d+", text)
        count = sum(len(g) for g in groups)
        letters = sum(c.isalpha() for c in text)
        if len(groups) < 3 or count < 20 or letters > count / 4 or "," in text or "/" in text:
            continue
        found: dict[str, _Value] = {}
        routing = next((g for g in groups if len(g) == 9), None)
        if routing is not None:
            found["routingNumber"] = _Value(routing, line.confidence, True)
        account = max((g for g in groups if 10 <= len(g) <= 17), key=len, default=None)
        if account is not None:
            found["accountNumber"] = _Value(account, line.confidence, True)
        cheque = next((g for g in groups if 6 <= len(g) <= 8), None)
        if cheque is not None:
            found["chequeNumber"] = _Value(cheque, line.confidence, True)
        return found
    return {}


def period_of(text: str) -> tuple[str, bool] | None:
    dates = [d for part in _PERIOD_SPLIT.split(text) if (d := date_of(part)) is not None]
    if len(dates) >= 2:
        return f"{dates[0]} to {dates[1]}", True
    return (dates[0], False) if dates else None


def _parse_bank(lines: list[_Line], text: str) -> dict[str, _Value]:
    found = labelled(lines, _BANK_LABELS)
    kind = _kind(text.lower(), _BANK_KINDS)
    out: dict[str, _Value | None] = {
        "documentKind": _built(kind),
        "bankName": _first(found.get("bankName"), name_of) or bank_name_of(lines),
        "branch": _first(found.get("branch"), name_of),
        "accountName": _first(found.get("accountName"), name_of),
        "accountNumber": _first(found.get("accountNumber"), _account),
        "routingNumber": _first(found.get("routingNumber"), _routing),
        "chequeNumber": _first(found.get("chequeNumber"), lambda t: digits_of(t, range(5, 11))),
        "statementPeriod": _first(found.get("statementPeriod"), period_of),
        "openingBalance": _first(found.get("openingBalance"), amount_of),
        "closingBalance": _first(found.get("closingBalance"), amount_of),
        "currency": _first(found.get("currency"), lambda t: text_of(t, 10)),
    }
    if out["branch"] is None and (match := _BRANCH.search(text)):
        out["branch"] = _built(name_of(match.group(1)))
    # The MICR line is only looked for on a cheque: a statement's transaction rows also hold long numbers.
    if kind == "Cheque":
        for key, value in micr_of(lines).items():
            if out[key] is None or not out[key].valid:
                out[key] = value
    if out["currency"] is None:
        out["currency"] = _built(next((code for code, rx in _CURRENCY if rx.search(text)), None))
    return {k: v for k, v in out.items() if v is not None}


# ---------------------------------------------------------------- source of fund or income

_INCOME_LABELS = _labels(
    [
        (
            "name",
            r"Name\s*of\s*(?:the\s*)?(?:Employee|Assessee|Taxpayer|Proprietor|Owner|Applicant)|Employee['’]?s?\s*Name"
            r"|Assessee['’]?s?\s*Name|Taxpayer['’]?s?\s*Name|Name",
        ),
        (
            "organization",
            r"Employer(?:['’]?s)?(?:\s*Name)?|Organi[sz]ation(?:\s*Name)?|Company(?:\s*Name)?"
            r"|Name\s*of\s*(?:the\s*)?(?:Employer|Organi[sz]ation|Company|Business|Firm|Institution)"
            r"|Business\s*Name|Firm['’]?s?\s*Name",
        ),
        ("designation", r"Designation|Position|Job\s*Title"),
        ("_previousTin", _PREVIOUS_TIN_LABEL),
        ("tinNumber", _TIN_LABEL),
        (
            "monthlyIncome",
            r"Gross\s*(?:Monthly\s*)?(?:Salary|Pay|Income)|Monthly\s*(?:Gross\s*)?(?:Salary|Income|Rent|Pay)"
            r"|Net\s*(?:Pay|Salary)(?:\s*Payable)?|Total\s*(?:Monthly\s*)?(?:Salary|Pay|Earnings)|Salary\s*per\s*month",
        ),
        (
            "annualIncome",
            r"Total\s*(?:Taxable\s*)?Income|Annual\s*(?:Gross\s*)?(?:Salary|Income)|Yearly\s*(?:Salary|Income)"
            r"|Gross\s*Annual\s*(?:Salary|Income)|Income\s*per\s*annum",
        ),
        ("period", r"Assessment\s*Year|Income\s*Year|Pay\s*Period|Salary\s*(?:Month|Period)|Period|For\s*the\s*month\s*of"),
        ("issueDate", r"(?:Issue\s*)?Date|Dated"),
        ("_address", r"Address"),
        ("_allowance", r"Basic(?:\s*(?:Salary|Pay))?|House\s*Rent(?:\s*Allowance)?|Medical(?:\s*Allowance)?|Conveyance"),
    ]
)
_INCOME_KINDS = [
    ("Salary certificate", ("salary certificate", "gross salary", "basic salary", "house rent", "designation",
                            "employee", "employed", "salary")),
    ("Pay slip", ("pay slip", "payslip", "salary slip", "net pay", "earnings", "deductions", "pay period")),
    ("Income tax return", ("return of income", "assessment year", "acknowledgement", "it-11ga", "total income",
                           "tax payable", "income tax")),
    ("Bank statement", ("bank statement", "statement of account", "opening balance", "closing balance")),
    ("Trade licence / business", ("trade licence", "trade license", "business", "proprietor", "city corporation",
                                  "partnership")),
    ("Rental income", ("rent agreement", "tenancy", "tenant", "landlord", "monthly rent", "rental")),
    ("Remittance", ("remittance", "wage earner", "inward", "foreign")),
    ("Pension", ("pension", "pensioner")),
    ("Savings / investment", ("sanchayapatra", "savings certificate", "fixed deposit", "dividend", "interest")),
]
_CERTIFY_PERSON = re.compile(
    r"certif(?:y|ied)\s+that\s+(?:(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+)?([A-Z][A-Za-z.'\- ]{2,60}?)"
    r"(?:\s*,|\s+(?:son|daughter|wife|S/O|D/O|W/O|is|has|was|bearing|holding)\b)",
)
_EMPLOYED_AT = re.compile(
    r"(?:employed|working|serving)\s+(?:with|at|in|for)\s+(?:the\s+)?([A-Z][A-Za-z&.'\- ]{2,80}?)"
    r"(?:\s+(?:as|since|from|on)\b|[.,]|$)",
)
_WORKING_AS = re.compile(
    r"(?:working|employed|serving)\s+(?:\w+\s+){0,6}?as\s+(?:an?\s+)?([A-Z][A-Za-z&'\- ]{2,50}?)"
    r"(?:\s+(?:since|from|in|at|of|with)\b|[.,]|$)"
)
_COMPANY = re.compile(r"\b(?:Limited|Ltd\.?|PLC|Company|Corporation|Group|Industries)\b", re.IGNORECASE)
_PER_MONTH = re.compile(r"per\s+month|monthly|/\s*month|a\s+month", re.IGNORECASE)
_PER_YEAR = re.compile(r"per\s+annum|yearly|annual|/\s*year|a\s+year", re.IGNORECASE)
_YEARS = re.compile(r"((?:19|20)\d{2})\s*[-–/]\s*((?:19|20)?\d{2})(?!\d)")
_ASSESSMENT_YEAR = re.compile(r"Assessment\s*Year[^0-9]{0,5}((?:19|20)\d{2}\s*[-–/]\s*\d{2,4})", re.IGNORECASE)


def _period(text: str) -> str | None:
    match = _YEARS.search(to_ascii(text))
    if match is not None:
        return f"{match.group(1)}-{match.group(2)[-2:]}"
    return text_of(text, 40)


def _amount_line(lines: list[_Line], rx: re.Pattern[str]) -> _Value | None:
    line = next((l for l in lines if rx.search(l.text) and amount_of(l.text)), None)
    return _Value(amount_of(line.text), line.confidence, True) if line is not None else None


def _parse_income(lines: list[_Line], text: str) -> dict[str, _Value]:
    found = labelled(lines, _INCOME_LABELS)
    out: dict[str, _Value | None] = {
        "documentKind": _built(_kind(text.lower(), _INCOME_KINDS)),
        "name": _first(found.get("name"), name_of),
        "organization": _first(found.get("organization"), name_of),
        "designation": _first(found.get("designation"), lambda t: text_of(t, 60)),
        "tinNumber": _first(found.get("tinNumber"), _tin),
        "monthlyIncome": _first(found.get("monthlyIncome"), amount_of),
        "annualIncome": _first(found.get("annualIncome"), amount_of),
        "period": _first(found.get("period"), _period),
        "issueDate": _first(found.get("issueDate"), date_of),
    }
    flat = _SPACES.sub(" ", text.replace("\n", " "))
    if out["name"] is None and (match := _CERTIFY_PERSON.search(flat)):
        out["name"] = _built(name_of(match.group(1)))
    if out["organization"] is None:
        match = _EMPLOYED_AT.search(flat)
        if match is not None:
            out["organization"] = _built(name_of(match.group(1)))
        else:
            # A letterhead: a company name among the first lines.
            head = next((l for l in lines[:6] if _COMPANY.search(l.text) and name_of(l.text)), None)
            out["organization"] = _Value(name_of(head.text), head.confidence, True) if head else None
    if out["designation"] is None and (match := _WORKING_AS.search(flat)):
        out["designation"] = _built(text_of(match.group(1), 60))
    out["monthlyIncome"] = out["monthlyIncome"] or _amount_line(lines, _PER_MONTH)
    out["annualIncome"] = out["annualIncome"] or _amount_line(lines, _PER_YEAR)
    if out["period"] is None and (match := _ASSESSMENT_YEAR.search(flat)):
        out["period"] = _built(_period(match.group(1)))
    return {k: v for k, v in out.items() if v is not None}


# ---------------------------------------------------------------- the reading

_PARSERS = {"etin": _parse_etin, "bank": _parse_bank, "income": _parse_income}


def recognized(document: DocumentType, passes: list[OcrPass]) -> list[str]:
    """The document type's phrases found in the text, in the type's order."""
    text = "\n".join(l.text for p in passes for l in lines_of(p)).lower()
    return [k for k in document.keywords if k in text]


def parse(document: DocumentType, passes: list[OcrPass]) -> list[NidField]:
    """
    Every field of the document type, in its order. Each pass (the pages of one reading, in order) is parsed on its
    own; a field takes the first valid value of the passes, else the first value.
    """
    readings: list[dict[str, _Value]] = []
    for ocr_pass in passes:
        lines = lines_of(ocr_pass)
        readings.append(_PARSERS[document.id](lines, "\n".join(l.text for l in lines)))

    fields: list[NidField] = []
    for key, label in document.fields:
        values = [r[key] for r in readings if key in r]
        chosen = next((v for v in values if v.valid), values[0] if values else None)
        if chosen is None:
            fields.append(NidField(key, label, None, None, False))
        else:
            fields.append(NidField(key, label, chosen.value, chosen.confidence, chosen.valid))
    return fields


def is_bangla(text: str) -> bool:
    return _BANGLA.search(text) is not None
