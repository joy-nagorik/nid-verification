"""Port of VerificationRulesTests.cs."""

from nidverify import best_picker, verification
from nidverify.models import (
    ActiveLivenessResponse,
    ActiveLivenessStep,
    CardImage,
    DetectionResult,
    EngineReading,
    EngineRef,
    FaceDetectResponse,
    FaceInfo,
    FaceMatchResponse,
    FaceRegion,
    MemoryUsage,
    ModelRun,
    NidExtractionResponse,
    NidField,
    NormalizedBox,
    PassiveLivenessResponse,
    QualityReport,
)

MEMORY = MemoryUsage(100, None)
FACE = FaceInfo("data:,", 0.9, 120, 1)


def match(verdict: str, ms: int, percent: float = 80) -> FaceMatchResponse:
    return FaceMatchResponse(0.5, percent, verdict, 0.4, 0.25, FACE, FACE, [], ms, MEMORY)


def active(ms: int, *steps: bool) -> ActiveLivenessResponse:
    return ActiveLivenessResponse(
        all(steps), [ActiveLivenessStep(f"s{i}", s, "", 5, 5, None) for i, s in enumerate(steps)], ms, MEMORY
    )


def test_leader_needs_two_and_a_clear_winner():
    assert verification.leader([("a", [1, -5])]) is None
    assert verification.leader([("a", [1, -5]), ("b", [1, -5])]) is None
    assert verification.leader([("a", [1, -9]), ("b", [1, -5])]) == "b"
    assert verification.top([("a", [1, -5]), ("b", [1, -5])]) == "a"


def test_detection_ranks_finding_the_faces_before_speed():
    def found(faces: int, ms: int) -> FaceDetectResponse:
        return FaceDetectResponse([FaceRegion(NormalizedBox(0, 0, 1, 1), 0.9, 100, []) for _ in range(faces)], ms, MEMORY)

    slow_but_right = verification.detection_rank(DetectionResult(found(1, 50), found(1, 50)))
    fast_but_two_on_selfie = verification.detection_rank(DetectionResult(found(1, 5), found(2, 5)))

    assert verification.leader([("fast", fast_but_two_on_selfie), ("right", slow_but_right)]) == "right"


def test_matching_prefers_a_correct_then_decided_then_shared_verdict():
    a = match("match", 300)
    b = match("uncertain", 100)
    c = match("no_match", 50)
    everything = [a, b, c]

    def ranks(same):
        return [
            ("a", verification.match_rank(a, everything, same)),
            ("b", verification.match_rank(b, everything, same)),
            ("c", verification.match_rank(c, everything, same)),
        ]

    # Without an answer, a and c are both decided and alone in their verdict: the faster one wins.
    assert verification.leader(ranks(None)) == "c"
    assert verification.leader(ranks(True)) == "a"


def test_face_match_check_follows_the_verdict():
    run = ModelRun.done("insightface", "InsightFace", match("no_match", 10, 12.34))

    check = verification.face_match(run)

    assert (check.status, check.detail, check.engine) == ("fail", "12.3% different, InsightFace", "insightface")
    assert verification.face_match(None).status == "pending"


def test_real_picture_check_reports_the_probability():
    run = ModelRun.done("minifasnet", "MiniFASNet", PassiveLivenessResponse(False, 0.123, FACE, ["dark"], 10, MEMORY))

    check = verification.real_picture(run)

    assert (check.status, check.detail) == ("fail", "Spoof (photo/screen): 12.3% real, MiniFASNet")
    assert check.notes == ["dark"]


def test_live_person_check_combines_the_libraries():
    passed = ModelRun.done("faceaisharp", "FaceAiSharp", active(10, True, True))
    failed = ModelRun.done("face-landmarker", "Landmarker", active(10, True, False))
    error = ModelRun.failed("x", "X", "down")

    assert verification.live_person([passed, error]).status == "pass"
    assert verification.live_person([passed, failed]).status == "review"
    assert verification.live_person([passed, failed]).detail == "FaceAiSharp 2/2 steps · Landmarker 1/2 steps"
    assert verification.live_person([error]).status == "pending"


def test_active_ranking_prefers_the_correct_result_once_marked():
    all_steps = active(50, True, True)
    no_steps = active(10, False, False)

    assert (
        verification.leader(
            [("all", verification.active_rank(all_steps, None)), ("none", verification.active_rank(no_steps, None))]
        )
        == "all"
    )
    assert (
        verification.leader(
            [("all", verification.active_rank(all_steps, False)), ("none", verification.active_rank(no_steps, False))]
        )
        == "none"
    )


def test_chosen_fields_take_an_entered_value_then_the_best_reading():
    def read(id: str, nid: str, name: str) -> NidExtractionResponse:
        return NidExtractionResponse(
            EngineRef(id, id, None),
            [
                NidField("nidNumber", "NID number", nid, 90, True),
                NidField("nameEn", "Name", name, 90, True),
                NidField("spouseName", "Spouse", None, None, False),
            ],
            "", [], CardImage("data:,", 1, 1), None, None, None, [], 10, 5, MEMORY,
            QualityReport("off", None, None),
        )

    done = [
        ("tesseract", "Tesseract OCR", read("tesseract", "111", "KARIM")),
        ("easyocr", "EasyOCR", read("easyocr", "222", "KARIM")),
    ]
    expected = {"nidNumber": " 333 "}
    best = best_picker.pick([EngineReading(d[0], d[2].fields, d[2].ocr_elapsed_ms) for d in done], expected)

    fields = verification.choose_fields(done, best, expected)

    assert [f.key for f in fields] == ["nidNumber", "nameEn"]
    assert (fields[0].value, fields[0].source) == ("333", "entered by you")
    assert fields[1].value == "KARIM"
    assert fields[1].source == ("EasyOCR" if best.engine == "easyocr" else "Tesseract OCR")
    assert verification.nid_read(True, fields).detail == "NID 333"
    assert verification.nid_read(False, []).status == "review"


# ---------------------------------------------------------------- port-specific checks (not in the C# tests)


def test_one_engine_gives_its_own_reading():
    response = NidExtractionResponse(
        EngineRef("tesseract", "Tesseract OCR", None),
        [NidField("nidNumber", "NID number", "1234567890", 90, True), NidField("nameEn", "Name", None, 0, False)],
        "", [], CardImage("data:,", 1, 1), None, None, None, [], 10, 5, MEMORY, QualityReport("off", None, None),
    )
    best = best_picker.pick([EngineReading("tesseract", response.fields, 5)], None)

    fields = verification.choose_fields([("tesseract", "Tesseract OCR", response)], best, {})

    assert [(f.value, f.source, f.why) for f in fields] == [
        ("1234567890", "Tesseract OCR", "The only engine run"),
        (None, "", "The only engine run"),
    ]
    assert verification.nid_read(True, fields).status == "pass"
    assert verification.choose_fields([], best, {}) == []


def test_ranked_reasons_and_detection_why():
    assert verification.DETECTION_WHY.startswith("Found a face on every picture")
    assert "mark “Same person?”" in verification.match_why(None)
    assert verification.match_why(True) == "Gave the correct verdict, and was fastest of those that did"
    assert "mark “Live person?”" in verification.active_why(None)
    assert verification.active_why(False).startswith("Gave the correct result")


def test_percentages_round_like_dotnet():
    # 12.35 is just below 12.35 in binary; .NET rounds 15 significant digits half away from zero.
    run = ModelRun.done("x", "X", match("match", 1, 12.35))

    assert verification.face_match(run).detail == "12.4% same, X"
    assert verification.face_match(ModelRun.done("x", "X", match("uncertain", 1, 12.25))).status == "review"
    assert verification.face_match(ModelRun.done("x", "X", match("uncertain", 1, 12.25))).detail == "12.3% uncertain, X"
