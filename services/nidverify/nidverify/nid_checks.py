"""After the fields of an NID are parsed: settles readings that differ, repairs what is certain, and marks the
fields a person should compare with the card.

Nothing here invents text. A value is only replaced by another reading of the same card, by the fixed spelling of
a label printed on every card, or by the visarga of a title that cannot be anything else. Everything else is a
mark (NidField.needs_review) with its reason, shown as "check" beside the value: also an address whose district,
upazila and postcode do not fit together in the list of places (places.py).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace

from . import bangla_text, name_check, nid_parser, places
from .models import NidField, OcrPass

BANGLA_NAMES = (nid_parser.NAME_BN, nid_parser.FATHER, nid_parser.MOTHER, nid_parser.SPOUSE)

# Very common parts of Bangladeshi names, in the spellings cards use. Only used to choose between two readings of
# the same word: a list like this must never rewrite a name, because a rarer name is one letter from a common one.
COMMON_NAME_PARTS = frozenset(
    """
    আঃ আকতার আকন্দ আক্তার আখতার আজাদ আজিজ আতাউর আতিকুর আনিছুর আনিসুর আনোয়ার আনোয়ারা আবদুল আবু আবুল আব্দুর
    আব্দুল আব্দুস আমিন আমেনা আয়েশা আরা আরিফ আরিফুল আল আলম আলমগীর আলহাজ্ব আলি আলী আশরাফ আশরাফুল আহমদ আহমেদ
    আহম্মদ আহাম্মদ ইউসুফ ইদ্রিস ইব্রাহিম ইয়াসমিন ইসমাইল ইসলাম উদ্দিন উদ্দীন উম্মে উল উল্যাহ উল্লাহ এনামুল
    এমদাদুল ওমর ওয়াহাব ওসমান ওহাব কবির করিম কাজী কাদের কামরুল কামাল কালাম কাশেম কুমার কুলসুম খন্দকার খলিল খাঁ
    খাঁন খাতুন খাদিজা খান খানম খালেক গাজী গোলাম ঘোষ চন্দ্র চৌধুরী ছালাম ছিদ্দিক জব্বার জমাদ্দার জয়নাল জলিল জসিম
    জাকির জান্নাতুল জাফর জামাল জাহাঙ্গীর জাহান জাহানারা জাহিদ জাহিদুল জিয়াউর জুয়েল জেসমিন জোহরা ডাঃ তানিয়া
    তারেক তালুকদার তাসলিমা দত্ত দাস দে দেবী দেলোয়ার নজরুল নাছির নাসরিন নাসিমা নাসির নাহার নুর নুরজাহান নুরুল
    নূর নূরুল নেছা নেসা পাটোয়ারী পারভিন পারভীন পাল প্রামাণিক প্রামানিক ফকির ফজলুল ফরিদ ফাতেমা ফারজানা ফারুক
    ফেরদৌস ফেরদৌসী বকর বক্কর বর্মন বাচ্চু বানু বাবু বাবুল বারেক বালা বিবি বিশ্বাস বেগম বেপারী ব্যাপারী ভূঁইয়া
    ভূইয়া মজিবর মজিবুর মজুমদার মণ্ডল মতিউর মতিন মনির মনিরুল মনোয়ারা মন্ডল মমতাজ মরিয়ম মশিউর মাকসুদা মাতুব্বর
    মান্নান মামুন মালেক মাসুদ মাসুম মাহবুব মাহমুদ মাহমুদা মিজানুর মিঞা মিয়া মির্জা মিলন মীর মুন্সি মুন্সী
    মুহাম্মদ মৃধা মোঃ মোকছেদ মোখলেছুর মোছাঃ মোছাম্মৎ মোজাম্মেল মোতালেব মোল্যা মোল্লা মোশারফ মোসাঃ মোসাম্মৎ
    মোস্তফা মোস্তাফিজুর মোহাম্মদ মোহাম্মাদ রফিক রফিকুল রশিদ রহমান রহিম রহিমা রাজু রাজ্জাক রানা রানী রাবেয়া রায়
    রাশিদা রাশেদা রাসেল রিনা রিপন রুবেল রুমা রুহুল রেহানা রোকেয়া রোজিনা লতিফ লাইলী লাকী লিটন লুৎফর শফিক শফিকুল
    শহিদ শহিদুল শহীদ শহীদুল শামসুল শারমিন শাহ শাহজাহান শাহানা শাহিদা শাহিন শাহীন শিউলী শিকদার শিরিন শীল শেখ
    শেফালী শ্রী শ্রীমতি সরকার সরদার সর্দার সাইদুর সাইফুল সাত্তার সামাদ সালমা সালাম সালেহা সাহা সিকদার সিদ্দিক
    সিরাজ সিরাজুল সুফিয়া সুমন সুমাইয়া সুলতানা সেলিম সৈয়দ সৈয়দা সোহাগ সোহেল স্বপন হক হাওলাদার হাজী হানিফ
    হান্নান হাফিজ হাফিজুর হাবিব হাবিবুর হামিদ হারুন হালিমা হাসান হাসিনা হাসেম হোসনে হোসাইন হোসেইন হোসেন
    """.split()
)

# Titles written without their visarga: none of the bare forms is a name.
_BARE_TITLES = {"মো": "মোঃ", "মোছা": "মোছাঃ", "মোসা": "মোসাঃ", "আ": "আঃ"}
_MENS_TITLES = {"মোঃ", "মোহাঃ", "মুহাঃ", "মোহাম্মদ", "মুহাম্মদ"}
_WOMENS_TITLES = {"মোছাঃ", "মোসাঃ", "মোছাম্মৎ", "মোসাম্মৎ"}

# The labels printed inside the address on every card, in the order they appear.
ADDRESS_LABELS = ("বাসা/হোল্ডিং", "গ্রাম/রাস্তা", "ডাকঘর")
_COLON = re.compile("([:;])")
# A word of Bangla letters with one slash in it and no digit (a house number such as ১২/ক has one).
_SLASH_WORD = re.compile("(?<![\u0980-\u09ff/])[\u0980-\u09e5]+/[\u0980-\u09e5]+(?![\u0980-\u09ff/])")
_BANGLA_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def review(
    passes: list[OcrPass],
    fields: list[NidField],
    address: NidField,
    review_below: float | None = None,
    first_pass_best: bool = False,
) -> tuple[list[NidField], NidField, list[str]]:
    """
    The front's fields and the address after the checks, and the warnings to show.

    passes: the front's readings, as given to nid_parser.parse. first_pass_best: the passes are views of the same
    card by one model and the first is the sharpest for the Bangla names; fields they read differently are
    marked, and for a Bangla name the first pass's reading is kept.
    """
    # Only for an engine whose passes are views of equal standing; the passes of the others differ by design.
    compare = first_pass_best and len(passes) > 1
    readings = [{f.key: f for f in nid_parser.parse([p])} for p in passes] if compare else []
    by_key = {f.key: f for f in fields}
    name_en = by_key[nid_parser.NAME_EN].value if nid_parser.NAME_EN in by_key else None
    reasons: dict[str, list[str]] = {f.key: [] for f in fields}

    for key, field in list(by_key.items()):
        if field.value is None:
            continue
        seen = list(dict.fromkeys(r[key].value for r in readings if key in r and r[key].value is not None))
        if key in BANGLA_NAMES:
            value, confidence = field.value, field.confidence
            if len(seen) > 1:
                first = readings[0][key]
                if first.value is not None:
                    value, confidence = first.value, first.confidence
                value = _settle(key, value, seen, name_en)
                reasons[key].append("the readings differ: " + " / ".join(seen))
            value = _with_visarga(value)
            by_key[key] = field = replace(field, value=value, confidence=confidence)
        elif len({_plain(v) for v in seen}) > 1:
            reasons[key].append("the readings differ: " + " / ".join(seen))
        if review_below is not None and field.confidence is not None and field.confidence < review_below:
            reasons[key].append(f"low confidence ({field.confidence:.0f}%)")

    _check_name_against_english(by_key, reasons)
    _check_between_fields(by_key, reasons)

    address, address_reasons = _review_address(address, review_below)

    checked = [
        replace(f, needs_review=True, review_reason="; ".join(reasons[f.key])) if reasons[f.key] else f
        for f in (by_key[f.key] for f in fields)
    ]
    if address_reasons:
        address = replace(address, needs_review=True, review_reason="; ".join(address_reasons))
    marked = [f.label for f in [*checked, address] if f.needs_review and f.value is not None]
    warnings = [f"Compare with the card: {', '.join(marked)}."] if marked else []
    return checked, address, warnings


# ---------------------------------------------------------------- names


def _plain(value: str) -> str:
    """A Latin value without its case, dots and spaces: "MD. ALI" and "M.D. Ali" are one reading."""
    return re.sub(r"[\W_]+", "", value).casefold()


def _settle(key: str, value: str, seen: list[str], name_en: str | None) -> str:
    """The reading to keep when the passes read a Bangla name differently."""
    if key == nid_parser.NAME_BN and name_en:
        # The reading that sounds like the English name on the same card, if only one does.
        sounding = [v for v in seen if name_check.cross_check(name_en, v)[0] == "match"]
        if len(sounding) == 1:
            return sounding[0]
    # Word by word: where the kept reading has an unknown word and another reading a very common name part.
    words = value.split(" ")
    for other in seen:
        other_words = other.split(" ")
        if other == value or len(other_words) != len(words):
            continue
        words = [
            theirs if ours != theirs and ours not in COMMON_NAME_PARTS and theirs in COMMON_NAME_PARTS else ours
            for ours, theirs in zip(words, other_words, strict=True)
        ]
    return " ".join(words)


def _with_visarga(name: str) -> str:
    """A title at the start of a name, written without its visarga or with a dot, gets it: "মো রহিম" is "মোঃ রহিম"."""
    first, _, rest = name.partition(" ")
    title = _BARE_TITLES.get(first.rstrip("."))
    return f"{title} {rest}" if title is not None and rest else name


def _check_name_against_english(by_key: dict[str, NidField], reasons: dict[str, list[str]]) -> None:
    name_bn, name_en = by_key.get(nid_parser.NAME_BN), by_key.get(nid_parser.NAME_EN)
    if name_bn is None or name_en is None or not name_bn.value or not name_en.value:
        return
    verdict, _ = name_check.cross_check(name_en.value, name_bn.value)
    if verdict == "mismatch":
        reasons[nid_parser.NAME_BN].append("it does not sound like the English name")
    elif verdict == "vowel":
        reasons[nid_parser.NAME_BN].append("a vowel differs from the English name")


def _check_between_fields(by_key: dict[str, NidField], reasons: dict[str, list[str]]) -> None:
    value = lambda key: by_key[key].value if key in by_key else None  # noqa: E731
    name, father, mother = value(nid_parser.NAME_BN), value(nid_parser.FATHER), value(nid_parser.MOTHER)

    # A vision-language model sometimes writes one line of the card twice.
    if father and father == mother:
        reasons[nid_parser.FATHER].append("the same as the mother's name")
        reasons[nid_parser.MOTHER].append("the same as the father's name")
    for key, parent in ((nid_parser.FATHER, father), (nid_parser.MOTHER, mother)):
        if name and parent == name:
            reasons[key].append("the same as the card holder's name")

    if mother and mother.split(" ")[0] in _MENS_TITLES:
        reasons[nid_parser.MOTHER].append("it starts with a man's title")
    if father and father.split(" ")[0] in _WOMENS_TITLES:
        reasons[nid_parser.FATHER].append("it starts with a woman's title")

    # A 17-digit number starts with the year of birth.
    number, born = value(nid_parser.NID), value(nid_parser.DOB)
    if number and born and len(number) == 17 and number[:2] in ("19", "20") and number[:4] != born[:4]:
        reasons[nid_parser.NID].append(f"it starts with {number[:4]}, but the year of birth is {born[:4]}")
        reasons[nid_parser.DOB].append(f"the NID number starts with {number[:4]}")


# ---------------------------------------------------------------- address


def _review_address(address: NidField, review_below: float | None) -> tuple[NidField, list[str]]:
    if address.value is None:
        return address, []
    value = bangla_text.clean(address.value)
    if _repeats(value):
        # The model found no address and filled the line with a phrase over and over.
        return replace(address, value=None, confidence=0.0, valid=False), []
    value = canonical_labels(value)
    reasons = []
    if review_below is not None and address.confidence is not None and address.confidence < review_below:
        reasons.append(f"low confidence ({address.confidence:.0f}%)")
    if not re.search("[০-৯0-9]{4}", value):
        reasons.append("no postcode was read")
    reasons.extend(places.check(value))
    return replace(address, value=value), reasons


def canonical_labels(address: str) -> str:
    """
    The address with its three fixed labels in their printed spelling. Engines misread them often
    ("হোড়িং", "রাজ্য", "ডাকয়র"). Only the word before a colon is compared, in the cards' order, so a place
    name is never touched.
    """
    parts = _COLON.split(address)
    out: list[str] = []
    next_label = 0
    for n in range(0, len(parts) - 1, 2):
        chunk = parts[n]
        cut = max(chunk.rfind(","), chunk.rfind("।")) + 1
        head, label = chunk[:cut], chunk[cut:].strip()
        best: tuple[int, int] | None = None
        for k in range(next_label, len(ADDRESS_LABELS)):
            printed = ADDRESS_LABELS[k]
            d = bangla_text.cluster_distance(label.replace(" ", ""), printed)
            # A word with a slash before a colon can only be one of the two slash labels, so it may be further off.
            limit = (3 if "/" in label else 2) if "/" in printed else 1
            if d <= limit and (best is None or d < best[0]):
                best = (d, k)
        if best is not None:
            label, next_label = ADDRESS_LABELS[best[1]], best[1] + 1
        out.append(head + (" " if head.strip() else "") + label + ":")
    out.append(parts[-1] if len(parts) % 2 else "")
    return _SLASH_WORD.sub(_slash_label, re.sub(r"\s+", " ", "".join(out)).strip())


def _slash_label(match: re.Match[str]) -> str:
    """A Bangla word with a slash that a comma follows instead of a colon: still one of the two slash labels."""
    word = match.group(0)
    near = [label for label in ADDRESS_LABELS[:2] if bangla_text.cluster_distance(word, label) <= 3]
    return near[0] if len(near) == 1 or (near and near[0] == word) else (
        min(near, key=lambda label: bangla_text.cluster_distance(word, label)) if near else word
    )


def _repeats(text: str) -> bool:
    """Whether some pair of words comes four times or more: a model repeating itself, not an address."""
    words = text.split()
    pairs = Counter(zip(words, words[1:], strict=False))
    return bool(pairs) and max(pairs.values()) >= 4
