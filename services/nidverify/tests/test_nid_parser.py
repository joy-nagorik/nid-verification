"""Port of NidParserTests.cs. All names and numbers below are invented test data."""

from nidverify import nid_parser
from nidverify.models import OcrLine, OcrPass


def parse(*lines: str) -> dict[str, str | None]:
    fields = nid_parser.parse([OcrPass("test", [OcrLine(t, 90, 0, i * 50, 500, 40) for i, t in enumerate(lines)])])
    return {f.key: f.value for f in fields}


def test_reads_laminated_card_with_inline_labels():
    f = parse(
        "গণপ্রজাতন্ত্রী বাংলাদেশ সরকার",
        "Government of the People's Republic of Bangladesh",
        "National ID Card / জাতীয় পরিচয় পত্র",
        "নাম: মোঃ নমুনা ব্যক্তি",
        "Name: MD. SAMPLE PERSON",
        "পিতা: মোঃ পরীক্ষা মিয়া",
        "মাতা: নমুনা বেগম",
        "Date of Birth: 05 Mar 1990",
        "ID NO: 1990123456789",
    )

    assert f["nameBn"] == "মোঃ নমুনা ব্যক্তি"
    assert f["nameEn"] == "MD. SAMPLE PERSON"
    assert f["fatherName"] == "মোঃ পরীক্ষা মিয়া"
    assert f["motherName"] == "নমুনা বেগম"
    assert f["dateOfBirth"] == "1990-03-05"
    assert f["nidNumber"] == "1990123456789"
    assert f["spouseName"] is None


def test_reads_smart_card_with_labels_above_values():
    f = parse(
        "National ID Card",
        "নাম",
        "নমুনা আক্তার",
        "Name",
        "NAMUNA AKTER",
        "পিতা",
        "পরীক্ষা আলী",
        "মাতা",
        "উদাহরণ বেগম",
        "Date of Birth 21 Dec 1985",
        "NID No. 123 456 7890",
    )

    assert f["nameBn"] == "নমুনা আক্তার"
    assert f["nameEn"] == "NAMUNA AKTER"
    assert f["fatherName"] == "পরীক্ষা আলী"
    assert f["motherName"] == "উদাহরণ বেগম"
    assert f["dateOfBirth"] == "1985-12-21"
    assert f["nidNumber"] == "1234567890"


def test_reads_parents_by_position_when_their_labels_are_lost():
    # Smart-card labels are tiny: one engine dropped পিতা and misread মাতা as "মো".
    f = parse(
        "জাতীয় পরিচয়পত্র / National ID Card",
        "নমুনা আক্তার",
        "Name",
        "NAMUNA AKTER",
        "পরীক্ষা আলী",
        "মো",
        "উদাহরণ বেগম",
        "Date of Birth 21 Dec 1985",
        "NID No 123 456 7890",
    )

    assert f["fatherName"] == "পরীক্ষা আলী"
    assert f["motherName"] == "উদাহরণ বেগম"


def test_reads_the_father_by_position_when_only_the_mother_label_is_read():
    # Another engine read পিতা as "fore" but kept মাতা.
    f = parse("Name", "NAMUNA AKTER", "fore", "পরীক্ষা আলী", "মাতা", "উদাহরণ বেগম", "ate ot 8m 21 Dec 1985")

    assert f["fatherName"] == "পরীক্ষা আলী"
    assert f["motherName"] == "উদাহরণ বেগম"


def test_does_not_take_a_misread_label_for_a_parent():
    f = parse("Name", "NAMUNA AKTER", "শিতা", "পরীক্ষা আলী", "মাতা", "উদাহরণ বেগম", "Date of Birth 21 Dec 1985")

    assert f["fatherName"] == "পরীক্ষা আলী"
    assert f["motherName"] == "উদাহরণ বেগম"


def test_does_not_guess_which_parent_a_lone_unlabelled_name_belongs_to():
    # The father's line was lost entirely; the one name left could be either parent.
    f = parse("Name", "NAMUNA AKTER", "উদাহরণ বেগম", "Date of Birth 21 Dec 1985")

    assert f["fatherName"] is None
    assert f["motherName"] is None


def test_skips_a_parent_line_the_engine_repeated_in_place_of_a_label():
    f = parse(
        "Name", "NAMUNA AKTER", "মোহাম্মদ পরীক্ষা আলী", "মোহাম্মদ পরীক্ষা আলী", "উদাহরণ বেগম", "Date of Birth 21 Dec 1985"
    )

    assert f["fatherName"] == "মোহাম্মদ পরীক্ষা আলী"
    assert f["motherName"] == "উদাহরণ বেগম"


def test_prefers_full_names_over_a_single_word_that_replaced_a_label():
    f = parse("Name", "NAMUNA AKTER", "মোহাম্মদ পরীক্ষা আলী", "মোহাম্মদ", "উদাহরণ বেগম", "Date of Birth 21 Dec 1985")

    assert f["fatherName"] == "মোহাম্মদ পরীক্ষা আলী"
    assert f["motherName"] == "উদাহরণ বেগম"


def test_reads_date_and_number_joined_on_one_line():
    f = parse("Date of Birth: 05 Mar 1990 ID NO: 1990123456789")

    assert f["dateOfBirth"] == "1990-03-05"
    assert f["nidNumber"] == "1990123456789"


def test_separates_a_label_appended_to_the_previous_value():
    f = parse("Name", "NAMUNA AKTER পিত", "পরীক্ষা আলী মাতা", "উদাহরণ বেগম")

    assert f["nameEn"] == "NAMUNA AKTER"
    assert f["fatherName"] == "পরীক্ষা আলী"
    assert f["motherName"] == "উদাহরণ বেগম"


def test_repairs_common_digit_confusions_and_bangla_digits():
    assert parse("NID No: l23 456 789O")["nidNumber"] == "1234567890"
    assert parse("NID No: ১২৩ ৪৫৬ ৭৮৯০")["nidNumber"] == "1234567890"
    assert parse("Date of Birth: O1 0ct 2OOO")["dateOfBirth"] == "2000-10-01"


def test_falls_back_to_patterns_when_labels_are_unreadable():
    f = parse(
        "Government of the People's Republic of Bangladesh",
        "~~ নমুনা ব্যক্তি",
        "%~ ==",
        "SAMPLE PERSON",
        "05/03/1990",
        "123 456 7890",
    )

    assert f["nameEn"] == "SAMPLE PERSON"
    assert f["dateOfBirth"] == "1990-03-05"
    assert f["nidNumber"] == "1234567890"


def test_header_text_is_never_taken_as_a_value():
    f = parse("GOVERNMENT OF THE PEOPLE'S REPUBLIC OF BANGLADESH", "NATIONAL ID CARD")

    assert all(v is None for v in f.values())


def test_flags_a_number_with_the_wrong_length():
    fields = nid_parser.parse([OcrPass("test", [OcrLine("NID No: 12345678", 80, 0, 0, 100, 20)])])

    (nid,) = [f for f in fields if f.key == "nidNumber"]
    assert nid.value == "12345678"
    assert nid.valid is False


def test_rejects_impossible_and_future_dates():
    assert parse("Date of Birth: 31 Feb 1990")["dateOfBirth"] is None
    assert parse("Date of Birth: 01 Jan 2099")["dateOfBirth"] is None


def test_value_agreed_by_more_passes_wins():
    def ocr_pass(number: str, confidence: float) -> OcrPass:
        return OcrPass("p", [OcrLine(f"NID No: {number}", confidence, 0, 0, 100, 20)])

    fields = nid_parser.parse([ocr_pass("1234567890", 80), ocr_pass("1234567890", 78), ocr_pass("1234567896", 88)])

    assert next(f for f in fields if f.key == "nidNumber").value == "1234567890"


def test_reads_fields_from_an_engine_without_confidence():
    fields = nid_parser.parse([OcrPass("test", [OcrLine("NID No: 123 456 7890", None, 0, 0, 100, 20)])])

    (nid,) = [f for f in fields if f.key == "nidNumber"]
    assert nid.value == "1234567890"
    assert nid.confidence is None
    assert next(f for f in fields if f.key == "nameEn").confidence == 0


# ---------------------------------------------------------------- port-specific checks (not in the C# tests)


def test_returns_the_fields_in_the_card_order():
    keys = [f.key for f in nid_parser.parse([])]

    assert keys == ["nameBn", "nameEn", "fatherName", "motherName", "spouseName", "dateOfBirth", "nidNumber"]


def test_reads_month_names_with_a_zero_for_the_letter_o():
    # "N0v" becomes "NOv", which matches "Nov" regardless of case.
    assert parse("Date of Birth: 01 N0v 1990")["dateOfBirth"] == "1990-11-01"
    assert parse("Date of Birth: 01 nov 1990")["dateOfBirth"] == "1990-11-01"


def test_label_prefix_counts_dotnet_non_letters():
    # Up to three characters that are not letters may precede a label; Bangla vowel signs are not letters.
    assert parse("১২৩পিতা: পরীক্ষা আলী")["fatherName"] == "পরীক্ষা আলী"
    assert parse("~~পিতা: পরীক্ষা আলী")["fatherName"] == "পরীক্ষা আলী"
