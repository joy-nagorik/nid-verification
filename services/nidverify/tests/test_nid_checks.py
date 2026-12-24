"""The checks after parsing: which reading is kept, what is repaired, what is marked. All names are invented."""

from nidverify import bangla_text, config, nid_checks, nid_parser
from nidverify.models import NidField, OcrLine, OcrPass

NO_ADDRESS = NidField("address", "Address", None, 0.0, False)


def card(name="মোঃ রহিম উদ্দিন", english="MD. RAHIM UDDIN", father="আব্দুল করিম", mother="মোছাঃ রহিমা বেগম", confidence=99.0):
    lines = [
        f"নাম: {name}", f"Name: {english}", f"পিতা: {father}", f"মাতা: {mother}",
        "Date of Birth: 05 Mar 1990", "ID NO: 1234567890",
    ]
    return OcrPass("p", [OcrLine(text, confidence, 0, 0, 0, 0) for text in lines])


def review(*passes, **options):
    fields, address, warnings = nid_checks.review(list(passes), nid_parser.parse(list(passes)), NO_ADDRESS, **options)
    return {f.key: f for f in fields}, warnings


def test_readings_that_agree_are_not_marked():
    fields, warnings = review(card(), card(), first_pass_best=True)

    assert not any(f.needs_review for f in fields.values())
    assert warnings == []


def test_a_field_read_differently_is_marked_and_the_first_pass_kept():
    sharp, whole = card(father="আব্দুল করিম"), card(father="আব্দুল কবিম", confidence=99.9)

    fields, warnings = review(sharp, whole, first_pass_best=True)

    father = fields["fatherName"]
    assert father.value == "আব্দুল করিম"  # not the more confident reading of the whole card
    assert father.needs_review
    assert father.review_reason == "the readings differ: আব্দুল করিম / আব্দুল কবিম"
    assert warnings == ["Compare with the card: Father's name."]
    assert not fields["motherName"].needs_review


def test_a_common_name_part_from_the_other_reading_replaces_an_unknown_word():
    sharp, whole = card(father="রফিকুল হসলাম"), card(father="রহিমুল ইসলাম")

    fields, _ = review(sharp, whole, first_pass_best=True)

    assert fields["fatherName"].value == "রফিকুল ইসলাম"
    assert fields["fatherName"].needs_review


def test_the_bangla_name_that_sounds_like_the_english_one_is_kept():
    sharp, whole = card(name="মোঃ বহিম উদ্দিন"), card(name="মোঃ রহিম উদ্দিন")

    fields, _ = review(sharp, whole, first_pass_best=True)

    assert fields["nameBn"].value == "মোঃ রহিম উদ্দিন"


def test_a_bangla_name_unlike_the_english_name_is_marked():
    fields, _ = review(card(name="মোঃ বহিম উদ্দিন"))

    assert fields["nameBn"].needs_review
    assert fields["nameBn"].review_reason == "it does not sound like the English name"
    assert fields["nameBn"].valid  # the mark does not change which reading is chosen


def test_other_engines_passes_are_not_compared():
    fields, _ = review(card(father="আব্দুল করিম"), card(father="আব্দুল কবিম"))

    assert not fields["fatherName"].needs_review


def test_a_title_gets_its_visarga():
    fields, _ = review(card(name="মো: রহিম উদ্দিন", father="আ. করিম", mother="মোছা রহিমা বেগম"))

    assert fields["nameBn"].value == "মোঃ রহিম উদ্দিন"
    assert fields["fatherName"].value == "আঃ করিম"
    assert fields["motherName"].value == "মোছাঃ রহিমা বেগম"


def test_parents_with_one_name_and_wrong_titles_are_marked():
    fields, _ = review(card(father="মোঃ করিম মিয়া", mother="মোঃ করিম মিয়া"))

    assert "the same as the mother's name" in fields["fatherName"].review_reason
    assert "it starts with a man's title" in fields["motherName"].review_reason


def test_low_confidence_is_marked_only_for_an_engine_with_a_measured_limit():
    assert not review(card(confidence=90.0))[0]["nameBn"].needs_review
    assert review(card(confidence=90.0), review_below=95)[0]["nameBn"].review_reason == "low confidence (90%)"


def test_a_17_digit_number_must_start_with_the_year_of_birth():
    lines = ["Name: MD. RAHIM UDDIN", "Date of Birth: 05 Mar 1990", "ID NO: 19911234567890123"]
    fields, _ = review(OcrPass("p", [OcrLine(text, 99.0, 0, 0, 0, 0) for text in lines]))

    assert fields["nidNumber"].review_reason == "it starts with 1991, but the year of birth is 1990"


def address(value, confidence=99.0, **options):
    field = NidField("address", "Address", value, confidence, True)
    return nid_checks.review([], [], field, **options)[1]


def test_address_labels_get_their_printed_spelling():
    read = "বাসা/হোড়িং: ১২, গ্রাম/রাজ্য: নমুনানগর, ডাকয়র: পরীক্ষাপুর - ১২০৭, উদাহরণগঞ্জ, ঢাকা"

    assert address(read).value == "বাসা/হোল্ডিং: ১২, গ্রাম/রাস্তা: নমুনানগর, ডাকঘর: পরীক্ষাপুর - ১২০৭, উদাহরণগঞ্জ, ঢাকা"
    assert address("বাসু/হেডিং: -, গ্রাম/রাস্তা: নমুনানগর, ডাকঘর: পরীক্ষাপুর - ১২০৭").value.startswith("বাসা/হোল্ডিং: -")


def test_a_label_followed_by_a_comma_is_still_a_label():
    assert address("গ্রাম/রাজ্য, নমুনা দক্ষিণ, ডাকঘর: পরীক্ষাপুর - ১২০৭").value == "গ্রাম/রাস্তা, নমুনা দক্ষিণ, ডাকঘর: পরীক্ষাপুর - ১২০৭"


def test_a_right_address_and_its_place_names_are_left_alone():
    right = "বাসা/হোল্ডিং: ১২/ক, গ্রাম/রাস্তা: ডাকঘর পাড়া, ডাকঘর: পরীক্ষাপুর - ১৩৫০, ধামরাই, ঢাকা"

    assert address(right).value == right
    assert not address(right).needs_review


def test_an_address_that_repeats_itself_is_dropped():
    looping = " ".join(["নমুনা সরকার কার্যালয়ের সামনে অবস্থিত"] * 5)

    assert address(looping).value is None


def test_an_address_without_a_postcode_is_marked():
    assert address("গ্রাম/রাস্তা: নমুনানগর, ধামরাই, ঢাকা").review_reason == "no postcode was read"


# Real districts, upazilas and postcodes (bangladesh-geocode), with invented villages and post offices.
PLACED = "গ্রাম/রাস্তা: নমুনাপাড়া, ডাকঘর: পরীক্ষাপুর - {code}, {upazila}, {district}"


def placed(code="১৩৫০", upazila="ধামরাই", district="ঢাকা"):
    return address(PLACED.format(code=code, upazila=upazila, district=district))


def test_an_address_whose_places_fit_together_is_not_marked():
    assert not placed().needs_review
    # Spelled differently from the list, as cards often are, and left as read.
    assert not placed(upazila="ধামরায়").needs_review
    assert placed(district="গাজিপুর", upazila="কালিয়াকৈর", code="১৭৫০").value.endswith("কালিয়াকৈর, গাজিপুর")
    assert not placed(district="গাজিপুর", upazila="কালিয়াকৈর", code="১৭৫০").needs_review
    city = "বাসা/হোল্ডিং: ১২, গ্রাম/রাস্তা: রোড নং-২, ডাকঘর: পরীক্ষাপুর - ১২০৯, ধানমন্ডি, ঢাকা দক্ষিণ সিটি কর্পোরেশন, ঢাকা"
    assert not address(city).needs_review


def test_a_district_or_upazila_that_does_not_fit_is_marked_and_kept():
    assert placed(district="নমুনাপুর").review_reason == "নমুনাপুর is not a district in the list of places"
    assert placed(upazila="কালিয়াকৈর").review_reason == "কালিয়াকৈর is not an upazila of ঢাকা district"
    assert placed(upazila="উদাহরণগঞ্জ").review_reason == "উদাহরণগঞ্জ is not an upazila in the list of places"
    assert placed(upazila="উদাহরণগঞ্জ").value.endswith("উদাহরণগঞ্জ, ঢাকা")


def test_a_postcode_that_does_not_fit_is_marked_with_the_one_a_digit_away():
    # Another district's (Kaliakair, Gazipur); Dhamrai's 1350 is a digit away.
    assert placed(code="১৭৫০").review_reason == "the postcode ১৭৫০ is not in ঢাকা district; it may be ১৩৫০"
    # Savar's, in the same district.
    assert placed(code="১৩৪০").review_reason == "the postcode ১৩৪০ is not in ধামরাই upazila; it may be ১৩৫০"
    # Not a postcode; 1350 and 1351 are both a digit away, so neither is suggested.
    assert placed(code="১৩৫২").review_reason == "the postcode ১৩৫২ is not in the list of places"
    assert placed(code="১৩৪০").value == PLACED.format(code="১৩৪০", upazila="ধামরাই", district="ঢাকা")


def test_invisible_characters_and_a_late_nukta_are_cleaned():
    assert bangla_text.clean("র\u200cহিম") == "রহিম"
    assert bangla_text.clean("\u09f0হিম") == "রহিম"
    assert bangla_text.clean("বাড\u09bf\u09bc") == "বাড\u09bc\u09bf"
    assert bangla_text.clean("ক\u09cd\u200dষ") == "ক\u09cd\u200dষ"  # a joiner beside a hasanta has a meaning
    assert bangla_text.cluster_distance("হোড়িং", "হোল্ডিং") == 1


def test_qwen_4b_reads_the_fields_only_and_documents_read_the_whole_page():
    from nidverify import document_pipeline

    engine = config.OCR_ENGINES["qwen3-vl-4b"]

    assert [(p.variant, p.task) for p in engine.passes] == [("fields", "nid-front"), ("color", "nid-front")]
    assert [(p.variant, p.task) for p in engine.back_passes] == [("color", "nid-back")]
    assert [(p.variant, p.task) for p in document_pipeline.plans_of(engine)] == [("color", "ocr")]
    # The other engines keep reading the back with their Bangla passes.
    assert [p.name for p in config.OCR_ENGINES["tesseract"].back_passes] == ["mixed", "mixed-binary"]


def test_the_field_column_is_cut_at_full_size_and_enlarged():
    import io

    from PIL import Image

    from nidverify import imaging
    from nidverify.models import Rect

    small = Image.new("RGB", (400, 250), "white")
    column = Image.open(io.BytesIO(imaging.field_column(small, Rect(120, 50, 280, 200))))

    # From a little left of the region to the card's right and bottom edge, about four times larger.
    assert column.width % 32 == 0 and column.height % 32 == 0
    assert column.width == imaging.FIELDS_MAX_WIDTH
    assert column.height <= imaging.FIELDS_MAX_HEIGHT


def test_english_readings_that_differ_only_in_case_or_dots_are_not_marked():
    fields, warnings = review(card(english="MD. RAHIM UDDIN"), card(english="M.D. Rahim UDDIN"), first_pass_best=True)

    assert not fields["nameEn"].needs_review
    assert warnings == []
