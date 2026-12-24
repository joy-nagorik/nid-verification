"""Builds nidverify/data/bd_places.json from bangladesh-geocode (MIT), at a fixed commit.

    python scripts/build_places.py              from the copy in scripts/bangladesh-geocode
    python scripts/build_places.py --download   fetches that copy again from GitHub first, at COMMIT

The copy keeps all of the list's tables (unions, post office names) though the file built uses only some of them.

The file holds Bangladesh's districts with their upazilas and city corporations (Bangla names, as the list spells
them) and, for each postcode, the districts and upazilas it is in. nidverify.places uses it to check the end of an
NID address.
"""

import csv
import io
import json
import sys
import unicodedata
import urllib.request
from pathlib import Path

REPOSITORY = "nuhil/bangladesh-geocode"
COMMIT = "708b2db722bef3d79776f43551e01ac03d999fd3"
OUT = Path(__file__).resolve().parents[1] / "nidverify" / "data"
COPY = Path(__file__).resolve().parent / "bangladesh-geocode"
FILES = (
    "LICENSE",
    "README.md",
    "divisions/divisions.csv",
    "districts/districts.csv",
    "upazilas/upazilas.csv",
    "unions/unions.csv",
    "city_corporations/city_corporations.csv",
    "postcodes/postcodes.csv",
)


def download() -> None:
    for path in FILES:
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{path}"
        with urllib.request.urlopen(url, timeout=60) as answer:  # noqa: S310 (a fixed https URL)
            data = answer.read()
        (COPY / path).parent.mkdir(parents=True, exist_ok=True)
        (COPY / path).write_bytes(data)
    (COPY / "COMMIT").write_text(COMMIT + "\n")


def fetch(path: str) -> str:
    return (COPY / path).read_text(encoding="utf-8")


def rows(path: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(fetch(path))))


def bangla(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def main() -> None:
    if "--download" in sys.argv[1:]:
        download()
    copied = (COPY / "COMMIT").read_text().strip() if (COPY / "COMMIT").exists() else None
    if copied != COMMIT:
        raise SystemExit(f"{COPY} is not the list at {COMMIT}: run with --download")
    # Columns, from the repository's README (the files have no header row).
    districts = {r[0]: {"bn": bangla(r[3]), "en": r[2].strip(), "upazilas": [], "cityCorporations": []}
                 for r in rows("districts/districts.csv")}
    upazilas = {}
    for r in rows("upazilas/upazilas.csv"):  # id, district_id, name, bn_name, ...
        districts[r[1]]["upazilas"].append(bangla(r[3]))
        upazilas[r[0]] = bangla(r[3])
    for r in rows("city_corporations/city_corporations.csv"):  # id, division_id, district_id, name, bn_name, ...
        districts[r[2]]["cityCorporations"].append(bangla(r[4]))
    order = sorted(districts, key=int)
    index = {key: n for n, key in enumerate(order)}
    # For each postcode, the districts and the upazilas its post offices are in. An upazila only where the list
    # links the office to one by its postal thana's name: a link by coordinates was wrong on a test card, and
    # offices in a city corporation have none.
    postcodes: dict[str, tuple[set[int], set[str]]] = {}
    for r in rows("postcodes/postcodes.csv"):  # id, division_id, district_id, upazila_id, cc_id, thana, office, code
        if r[2] and r[7].strip():
            found = postcodes.setdefault(r[7].strip(), (set(), set()))
            found[0].add(index[r[2]])
            if r[3] and r[10] == "thana_name":  # ..., lat, lon, link_method
                found[1].add(upazilas[r[3]])

    OUT.mkdir(exist_ok=True)
    data = {
        "source": f"https://github.com/{REPOSITORY} at {COMMIT} (MIT License, see bangladesh-geocode-LICENSE)",
        "districts": [districts[key] for key in order],
        "postcodes": {
            code: {"districts": sorted(d), "upazilas": sorted(u)} for code, (d, u) in sorted(postcodes.items())
        },
    }
    (OUT / "bd_places.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    (OUT / "bangladesh-geocode-LICENSE").write_text(fetch("LICENSE"))
    print(f"{len(order)} districts, {len(upazilas)} upazilas, {len(postcodes)} postcodes -> {OUT / 'bd_places.json'}")


if __name__ == "__main__":
    main()
