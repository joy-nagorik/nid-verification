"""The checks of a KYC document: was it read, and does its name match the NID's. For research: not proof.

"Read" asks for each type's key value (the TIN, the account number, an income amount and the kind of document) and
for the page to look like that type. The name is compared with the NID's name in the same script.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

from .document_parser import DocumentType, is_bangla
from .models import ChosenField, VerificationCheck
from .verification import FAIL, PASS, PENDING, REVIEW

NAME_MATCH = "Name matches NID"
# Name similarity (0..1): from PASS_SIMILARITY the names match; under REVIEW_SIMILARITY they differ.
PASS_SIMILARITY = 0.9
REVIEW_SIMILARITY = 0.7

# Forms of "Mohammad" count as one word; titles are left out.
_SAME_WORD = {"MD": "MD", "MOHAMMAD": "MD", "MOHAMMED": "MD", "MUHAMMAD": "MD", "MOHAMMOD": "MD", "MOHD": "MD",
              "মোঃ": "মোঃ", "মোহাম্মদ": "মোঃ", "মুহাম্মদ": "মোঃ"}
_TITLES = {"MR", "MRS", "MS", "MISS", "DR", "MST", "MOST", "MOSAMMAT", "MOSAMMOT", "MRS.", "মোছাঃ", "মোসাম্মৎ", "জনাব"}
_PUNCTUATION = re.compile(r"[.,:;'’\-()/]+")


def _values(fields: list[ChosenField]) -> dict[str, str]:
    return {f.key: f.value for f in fields if f.value}


def _digits(value: str | None) -> str:
    return re.sub(r"\D", "", value or "")


def document_read(
    document: DocumentType, any_read: bool, fields: list[ChosenField], recognized: list[str]
) -> VerificationCheck:
    label = document.check_label
    if not any_read:
        return VerificationCheck(label, REVIEW, "No engine could read the document")
    values = _values(fields)
    looks_right = len(recognized) > 0

    if document.id == "etin":
        tin = values.get("tinNumber")
        valid = len(_digits(tin)) == 12
        if valid and looks_right:
            return VerificationCheck(label, PASS, f"TIN {tin}")
        if valid:
            return VerificationCheck(label, REVIEW, f"TIN {tin} read, but the page does not look like an e-TIN certificate")
        if looks_right:
            return VerificationCheck(label, REVIEW, "The 12-digit TIN was not read")
        return VerificationCheck(label, REVIEW, "This does not look like an e-TIN certificate")

    if document.id == "bank":
        account = values.get("accountNumber")
        kind = values.get("documentKind", "Bank document")
        bank = values.get("bankName")
        if account and 8 <= len(_digits(account)) <= 20 and looks_right:
            return VerificationCheck(label, PASS, f"{kind}: account {account}" + (f", {bank}" if bank else ""))
        if not looks_right:
            return VerificationCheck(label, REVIEW, "This does not look like a bank cheque or statement")
        return VerificationCheck(label, REVIEW, f"{kind}: the account number was not read")

    kind = values.get("documentKind")
    monthly, annual = values.get("monthlyIncome"), values.get("annualIncome")
    income = f"{monthly} a month" if monthly else f"{annual} a year" if annual else None
    if kind and income:
        return VerificationCheck(label, PASS, f"{kind}: {income}")
    if kind:
        return VerificationCheck(label, REVIEW, f"{kind}, but no income amount was read")
    if income:
        return VerificationCheck(label, REVIEW, f"Income {income} read, but the kind of document is unclear")
    return VerificationCheck(label, REVIEW, "No income or source of fund was read")


def _words(name: str) -> list[str]:
    text = unicodedata.normalize("NFC", name).upper()
    words = [w for w in _PUNCTUATION.sub(" ", text).split() if w]
    return [_SAME_WORD.get(w, w) for w in words if w not in _TITLES]


def similarity(a: str, b: str) -> float:
    """1.0 for the same words in any order; otherwise how alike the letters are, in order or with sorted words."""
    first, second = _words(a), _words(b)
    if not first or not second:
        return 0.0
    if sorted(first) == sorted(second):
        return 1.0
    in_order = difflib.SequenceMatcher(None, " ".join(first), " ".join(second)).ratio()
    sorted_words = difflib.SequenceMatcher(None, " ".join(sorted(first)), " ".join(sorted(second))).ratio()
    return max(in_order, sorted_words)


def name_match(document: DocumentType, fields: list[ChosenField], nid: dict[str, str]) -> VerificationCheck:
    """`nid` holds the NID's names: nameEn and nameBn, as the OCR command chose them."""
    name = _values(fields).get(document.name_key)
    if not name:
        return VerificationCheck(NAME_MATCH, PENDING, "The name on the document was not read")
    bangla = is_bangla(name)
    nid_name = nid.get("nameBn" if bangla else "nameEn")
    if not nid_name:
        return VerificationCheck(NAME_MATCH, PENDING, "Extract the NID data to compare names")

    score = similarity(name, nid_name)
    detail = f"{name} · NID: {nid_name} ({round(score * 100)}% alike)"
    if score >= PASS_SIMILARITY:
        return VerificationCheck(NAME_MATCH, PASS, detail)
    if score >= REVIEW_SIMILARITY:
        return VerificationCheck(NAME_MATCH, REVIEW, detail)
    return VerificationCheck(NAME_MATCH, FAIL, detail)
