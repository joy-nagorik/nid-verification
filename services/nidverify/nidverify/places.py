"""
Checks the end of an NID address (upazila, district, postcode) against Bangladesh's list of places,
bangladesh-geocode (data/bd_places.json, built by scripts/build_places.py).

It only marks. Cards often spell a place differently from the list (one letter of a district, a vowel sign of an
upazila): on the test cards 4 of 9 addresses did. So a reading is never rewritten to the list's spelling, and names
are compared loosely, with the letters such spellings differ by folded together.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from . import bangla_text

DATA = Path(__file__).with_name("data") / "bd_places.json"

# Letters that spellings of one place name differ by, folded to one letter each (after NFC, which splits off the
# nukta of ড় ঢ় য়, dropped below with the hasanta, chandrabindu and visarga).
_FOLD = str.maketrans({"ী": "ি", "ূ": "ু", "ঈ": "ই", "ঊ": "উ", "ণ": "ন", "ষ": "স", "শ": "স", "ৎ": "ত", "ং": "ঙ"})
_DROP = re.compile("[\u09bc\u09cd\u0981\u0983\u200c\u200d\\s\\-.]")
_CITY = "সিটি"
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_TO_BANGLA = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
_POSTCODE = re.compile("(?<![০-৯0-9])[০-৯0-9]{4}(?![০-৯0-9])")


@dataclass(frozen=True)
class District:
    name: str
    upazilas: tuple[str, ...]
    city_corporations: tuple[str, ...]


@dataclass(frozen=True)
class Postcode:
    # Indexes into Places.districts
    districts: frozenset[int]
    # The upazilas of its post offices, where the list links an office to one by its postal thana
    upazilas: tuple[str, ...]


@dataclass(frozen=True)
class Places:
    districts: tuple[District, ...]
    postcodes: dict[str, Postcode]


@cache
def places() -> Places:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    districts = tuple(
        District(d["bn"], tuple(d["upazilas"]), tuple(d["cityCorporations"])) for d in data["districts"]
    )
    postcodes = {
        code: Postcode(frozenset(found["districts"]), tuple(found["upazilas"]))
        for code, found in data["postcodes"].items()
    }
    return Places(districts, postcodes)


def loose(name: str) -> str:
    """The name with the letters that spellings of it differ by folded together."""
    return _DROP.sub("", unicodedata.normalize("NFC", name).translate(_FOLD))


def _same(read: str, listed: str) -> bool:
    a, b = loose(read), loose(listed)
    if a == b:
        return True
    # One more letter off for a longer name; none for a short one, where one letter makes another place.
    return len(b) >= 5 and bangla_text.distance(a, b) <= 1


def find_district(name: str) -> int | None:
    found = [n for n, d in enumerate(places().districts) if _same(name, d.name)]
    return found[0] if len(found) == 1 else None


def check(address: str) -> list[str]:
    """
    The reasons to compare the address with the card: its district is not a district, its upazila is not in that
    district, or its postcode is not one of that district or upazila (with the upazila's postcode one digit away,
    if there is just one: a misread digit is the usual cause). Empty when they fit together, or when the address
    does not end in places (no comma after the post office).
    """
    tail = address.rsplit(":", 1)[-1]
    parts = [p.strip() for p in re.split("[,،।]", tail) if p.strip()]
    if len(parts) < 2:
        return []
    every = places()
    district_name = parts[-1]
    district = find_district(district_name)
    if district is None:
        return [f"{district_name} is not a district in the list of places"]
    reasons = []
    listed = every.districts[district]
    before = parts[-2]
    upazila = None
    if _CITY in before:
        if listed.city_corporations and not any(_same(before, c) for c in listed.city_corporations):
            reasons.append(f"{before} is not in {listed.name} district")
    elif not _POSTCODE.search(before):
        upazila = next((u for u in listed.upazilas if _same(before, u)), None)
        if upazila is None:
            elsewhere = any(_same(before, u) for d in every.districts for u in d.upazilas)
            reasons.append(
                f"{before} is not an upazila of {listed.name} district"
                if elsewhere
                else f"{before} is not an upazila in the list of places"
            )
    codes = _POSTCODE.findall(address)
    if codes:
        read = codes[-1]
        found = every.postcodes.get(read.translate(_DIGITS))
        if found is None:
            reasons.append(f"the postcode {read} is not in the list of places" + _near(read, upazila, district))
        elif district not in found.districts:
            reasons.append(f"the postcode {read} is not in {listed.name} district" + _near(read, upazila, district))
        elif upazila is not None and found.upazilas and upazila not in found.upazilas:
            # A postal thana does not always match an upazila (two of nine test cards), so only when a postcode of
            # this upazila is a digit away: a misread digit, then.
            near = _near(read, upazila, None)
            if near:
                reasons.append(f"the postcode {read} is not in {upazila} upazila" + near)
    return reasons


def _near(read: str, upazila: str | None, district: int | None) -> str:
    """
    "; it may be X": the one postcode a digit away from the one read, of the upazila or else of the district, if
    there is just one.
    """
    plain = read.translate(_DIGITS)
    pools = []
    if upazila is not None:
        pools.append(lambda found: upazila in found.upazilas)
    if district is not None:
        pools.append(lambda found: district in found.districts)
    for belongs in pools:
        near = [
            code
            for code, found in places().postcodes.items()
            if belongs(found) and sum(a != b for a, b in zip(code, plain, strict=True)) == 1
        ]
        if len(near) == 1:
            return "; it may be " + (near[0].translate(_TO_BANGLA) if read[0] in "০১২৩৪৫৬৭৮৯" else near[0])
        if near:
            return ""
    return ""
