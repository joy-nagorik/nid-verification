"""Port of BestPickerTests.cs."""

from nidverify import best_picker
from nidverify.models import EngineReading, NidField


def field(key: str, value: str | None, confidence: float | None = 90, valid: bool = True) -> NidField:
    return NidField(key, key, value, confidence, valid)


def reading(engine: str, ms: int, *fields: NidField) -> EngineReading:
    return EngineReading(engine, list(fields), ms)


def test_compares_only_from_two_engines():
    best = best_picker.pick([reading("tesseract", 10, field("nameEn", "KARIM"))], None)

    assert best.fields == {}
    assert best.engine is None


def test_takes_the_reading_most_engines_agree_on():
    best = best_picker.pick(
        [
            reading("tesseract", 10, field("nameEn", "KAR1M")),
            reading("easyocr", 20, field("nameEn", "Karim ")),
            reading("paddleocr-vl", 30, field("nameEn", "KARIM")),
        ],
        None,
    )

    name = best.fields["nameEn"]
    assert name.value == "Karim "
    assert name.engines == ["easyocr", "paddleocr-vl"]
    assert name.read_by == 3
    assert name.checked is False


def test_breaks_a_tie_by_validity_then_confidence():
    best = best_picker.pick(
        [
            reading("tesseract", 10, field("dateOfBirth", "01 Jan 199O", 99, valid=False)),
            reading("easyocr", 20, field("dateOfBirth", "01 Jan 1990", 40)),
        ],
        None,
    )

    assert best.fields["dateOfBirth"].value == "01 Jan 1990"


def test_prefers_the_value_closest_to_an_entered_correct_value():
    best = best_picker.pick(
        [
            reading("tesseract", 10, field("nidNumber", "123 456 7890")),
            reading("easyocr", 20, field("nidNumber", "1234567899")),
            reading("paddleocr-vl", 30, field("nidNumber", "1234567899")),
        ],
        {"nidNumber": "1234-567-890"},
    )

    nid = best.fields["nidNumber"]
    assert nid.value == "123 456 7890"
    assert nid.checked is True
    assert best.engine == "tesseract"


def test_best_engine_holds_most_best_readings_then_is_fastest():
    best = best_picker.pick(
        [
            reading("tesseract", 5, field("nameEn", "KARIM"), field("dateOfBirth", "01 Jan 1999")),
            reading("easyocr", 50, field("nameEn", "KARIM"), field("dateOfBirth", "01 Jan 1990")),
            reading("paddleocr-vl", 40, field("nameEn", "KARIM"), field("dateOfBirth", "01 Jan 1990")),
        ],
        None,
    )

    assert best.counts["tesseract"] == 1
    assert best.counts["easyocr"] == 2
    assert best.engine == "paddleocr-vl"


def test_leaves_out_the_spouse_and_unread_fields():
    best = best_picker.pick(
        [
            reading("tesseract", 10, field("spouseName", "X"), field("fatherName", None)),
            reading("easyocr", 20, field("spouseName", "X"), field("fatherName", "")),
        ],
        None,
    )

    assert best.fields == {}


def test_character_accuracy_rounds_down_and_counts_bangla_characters():
    expected = {"nameBn": "করিম"}

    assert best_picker.character_accuracy([field("nameBn", "করিম")], expected) == 100
    assert best_picker.character_accuracy([field("nameBn", "করিল")], expected) == 75
    assert best_picker.character_accuracy([field("nameBn", "করিম")], {}) is None


# ---------------------------------------------------------------- port-specific checks (not in the C# tests)


def test_normalize_ignores_case_spacing_and_unicode_form():
    assert best_picker.normalize("nameEn", "  ka\u0301rim\u00a0 uddin ") == "KÁRIM UDDIN"
    assert best_picker.normalize("nidNumber", "123 456-7890") == "1234567890"
    # One character at a time, like ToUpperInvariant: "ß" stays one character.
    assert best_picker.normalize("nameEn", "straße") == "STRAßE"


def test_distance_counts_characters():
    assert best_picker.distance("", "abc") == 3
    assert best_picker.distance("kitten", "sitting") == 3
    assert best_picker.distance("করিম", "করিল") == 1


def test_accuracy_never_goes_below_zero_and_is_floored():
    assert best_picker.character_accuracy([field("nameEn", "XXXXXXXX")], {"nameEn": "AB"}) == 0
    assert best_picker.character_accuracy([field("nameEn", "ABC")], {"nameEn": "ABCDEFG"}) == 42.8
