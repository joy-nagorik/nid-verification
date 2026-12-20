"""Port of NidAddressTests.cs. All addresses below are invented test data."""

import pytest

from nidverify import nid_parser
from nidverify.models import NidField, OcrLine, OcrPass

FIRST = "ঠিকানা: বাসা/হোল্ডিং: ১২/ক, গ্রাম/রাস্তা:"
SECOND = "নমুনানগর, ডাকঘর: পরীক্ষাপুর - ১২০৭,"
THIRD = "উদাহরণগঞ্জ, ঢাকা"
FULL = "বাসা/হোল্ডিং: ১২/ক, গ্রাম/রাস্তা: নমুনানগর, ডাকঘর: পরীক্ষাপুর - ১২০৭, উদাহরণগঞ্জ, ঢাকা"


def ocr_pass(confidence: float | None, *lines: str) -> OcrPass:
    return OcrPass("test", [OcrLine(t, confidence, 0, i * 50, 500, 40) for i, t in enumerate(lines)])


def parse(*lines: str) -> NidField:
    return nid_parser.parse_address([ocr_pass(90, *lines)])


def test_joins_the_lines_after_the_label():
    field = parse("এই কার্ডটি সরকারের সম্পত্তি", FIRST, SECOND, THIRD, "রক্তের গ্রুপ / Blood Group: B+")

    assert field.key == "address"
    assert field.label == "Address"
    assert field.value == FULL
    assert field.confidence == 90
    assert field.valid is True


def test_reads_a_label_on_its_own_line():
    assert parse("ঠিকানা:", THIRD).value == THIRD


# Engines often misread the first letter of the label; these are readings seen in testing.
@pytest.mark.parametrize("label", ["রিকানা:", "প্রিকানা:", "টিকানা ঃ"])
def test_reads_a_label_with_a_misread_first_letter(label):
    assert parse(f"{label} {THIRD}").value == THIRD


@pytest.mark.parametrize("line", ["মালিকানা: নমুনা ব্যক্তি", "রিকানা নমুনা ব্যক্তি"])
def test_does_not_take_a_similar_word_for_the_label(line):
    assert parse(line).value is None


@pytest.mark.parametrize(
    "next_line",
    [
        "রক্তের গ্রুপ:",
        "Blood Group: Place of Birth: DHAKA",
        "জন্মস্থান: ঢাকা",
        "প্রদানের তারিখ: ০১/০১/২০২০",
        "Issue Date: 01 Jan 2020",
        "I<BGD123456789<0<<<<<<<<<<<<<<",
        "SAMPLE<<PERSON<<<<<<<<<<<<<<<<",
    ],
)
def test_stops_before_what_follows_the_address(next_line):
    assert parse(f"ঠিকানা: {THIRD}", next_line, "অন্য লেখা").value == THIRD


# Tesseract reads parts of the lines below the address as Bangla and loses the "<" marks.
@pytest.mark.parametrize(
    "next_line",
    [
        "হর্ব৪6০123456789ব25রবরববব",
        "900101511321023786ৃবর্বব",
        "৯০০১০১৫১১৩২১ ববব",
        "a Group: © Place of Birth: ঢাকা",
        "Pname of Birth: ঢাকা",
    ],
)
def test_stops_at_misread_text_below_the_address(next_line):
    assert parse(f"ঠিকানা: {THIRD}", next_line, "অন্য লেখা").value == THIRD


def test_cuts_off_the_next_item_joined_to_the_same_line():
    assert parse(f"ঠিকানা: {THIRD} Blood Group: B+", "অন্য লেখা").value == THIRD


def test_skips_a_noise_line():
    assert parse(FIRST, "~ .", SECOND, THIRD).value == FULL


def test_stops_at_misread_latin_text():
    assert parse(f"ঠিকানা: {THIRD}", "IBGD1234 lllll", "অন্য লেখা").value == THIRD


def test_takes_at_most_four_lines():
    assert parse("ঠিকানা: এক", "দুই", "তিন", "চার", "পাঁচ").value == "এক দুই তিন চার"


@pytest.mark.parametrize("line", ["রক্তের গ্রুপ:", "নাম: নমুনা ব্যক্তি", "ঠিকানা:"])
def test_finds_nothing_without_an_address(line):
    field = parse(line)

    assert field.value is None
    assert field.confidence == 0
    assert field.valid is False


def test_finds_nothing_without_a_back_image():
    assert nid_parser.parse_address([]).value is None


def test_value_agreed_by_more_passes_wins():
    field = nid_parser.parse_address(
        [
            ocr_pass(80, "ঠিকানা: উদাহরণগঞ্জ, ঢাকা"),
            ocr_pass(78, "ঠিকানা: উদাহরণগঞ্জ, ঢাকা"),
            ocr_pass(95, "ঠিকানা: উদাহরণগজ, ঢাকা"),
        ]
    )

    assert field.value == "উদাহরণগঞ্জ, ঢাকা"


def test_keeps_null_confidence():
    assert nid_parser.parse_address([ocr_pass(None, f"ঠিকানা: {THIRD}")]).confidence is None


# ---------------------------------------------------------------- port-specific checks (not in the C# tests)


def test_averages_the_confidence_of_the_lines_it_joins():
    field = nid_parser.parse_address(
        [OcrPass("t", [OcrLine("ঠিকানা: এক", 80, 0, 0, 1, 1), OcrLine("দুই", None, 0, 0, 1, 1), OcrLine("তিন", 90, 0, 0, 1, 1)])]
    )

    assert field.value == "এক দুই তিন"
    assert field.confidence == 85


def test_a_confident_pass_beats_one_without_confidence_when_they_tie():
    field = nid_parser.parse_address([ocr_pass(None, "ঠিকানা: উদাহরণগঞ্জ"), ocr_pass(10, "ঠিকানা: নমুনানগর")])

    assert field.value == "নমুনানগর"
