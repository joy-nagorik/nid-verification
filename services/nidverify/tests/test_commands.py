"""The commands end to end, with the engine workers replaced by fakes. All names and numbers are invented."""

from __future__ import annotations

import base64
import io
import json

import pytest
from PIL import Image

from nidverify import cli, config, ocr_pipeline, tesseract, workers

CARD_LINES = [
    "Government of the People's Republic of Bangladesh",
    "Name: MD. SAMPLE PERSON",
    "Date of Birth: 05 Mar 1990",
    "ID NO: 1990123456789",
]


def card_b64(width: int = 1200, height: int = 760) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (235, 235, 225)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


class FakeWorkers:
    """Answers like the face-engines, image-quality and OCR workers, and records every request."""

    def __init__(self, ocr_fails: bool = False) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.ocr_fails = ocr_fails

    def __call__(self, folder: str, request: dict, name: str, timeout: int | None = None) -> dict:
        self.requests.append((folder, request))
        if folder == config.FACE_FOLDER:
            if request["command"] == "health":
                return {"ok": True, "engines": [{"id": "faceaisharp", "name": "FaceAiSharp", "available": True,
                                                 "version": "1", "model": "SCRFD", "runtime": "onnx", "error": None}]}
            return {"results": [self.face_op(op) for op in request["ops"]]}
        if folder == config.QUALITY_FOLDER:
            if request["command"] == "health":
                return {"ok": True, "engine": {"name": "image-quality", "version": "1", "models": ["fsrcnn"]}}
            quality = {"width": 1200, "height": 760, "sharpness": 300.0, "brightness": 200.0, "contrast": 40.0,
                       "issues": []}
            return {"results": [{"id": i["id"], "before": quality, "after": None, "scale": 1, "model": None,
                                 "reason": "Large enough.", "image": None, "elapsedMs": 5} for i in request["images"]]}
        if self.ocr_fails:
            raise workers.WorkerError(f"{name} failed: out of memory")
        if request["command"] == "health":
            return {"ok": True, "engine": {"name": name, "version": "4.2", "model": "m", "languages": ["bn", "en"],
                                           "device": "cpu"}, "error": None}
        lines = [{"text": t, "confidence": 90.0, "left": 400, "top": 100 + 60 * i, "width": 600, "height": 40}
                 for i, t in enumerate(CARD_LINES)]
        return {
            "engine": {"name": name, "version": "4.2"},
            "loadMs": 3000,
            "results": [{"id": i["id"], "width": 1200, "height": 760, "lines": lines, "elapsedMs": 700,
                         "warnings": []} for i in request["images"]],
            "memory": {"processPeakMb": 2048.0, "workersPeakMb": None, "gpuPeakMb": None},
        }

    @staticmethod
    def face_op(op: dict) -> dict:
        if op["op"] == "detect":
            return {"ok": True, "result": {"width": 1200, "height": 760, "rotation": 0, "faces": [], "elapsedMs": 30,
                                           "memory": {"processPeakMb": 300.0}}}
        if op["op"] == "compare":
            face = {"dataUrl": "data:image/jpeg;base64,AA==", "detectionConfidence": 0.9, "faceWidthPx": 120,
                    "facesDetected": 1}
            return {"ok": True, "result": {"similarity": 0.6, "matchPercentage": 90.0, "verdict": "match",
                                           "matchThreshold": 0.4, "noMatchThreshold": 0.25, "face1": face,
                                           "face2": face, "warnings": [], "elapsedMs": 80,
                                           "memory": {"processPeakMb": 400.0}}}
        return {"ok": False, "error": "No face was found in the picture.", "kind": "input"}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeWorkers:
    worker = FakeWorkers()
    monkeypatch.setattr(workers, "call", worker)
    # Every engine counts as installed, with plenty of memory.
    monkeypatch.setattr(ocr_pipeline, "ocr_skip_reason", lambda engine: None)
    return worker


def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, argv: list[str], request: dict | None):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(request) if request is not None else ""))
    code = cli.main(argv)
    return code, json.loads(capsys.readouterr().out)


def test_ocr_runs_every_engine_in_one_worker_call_each(monkeypatch, capsys, fake):
    code, answer = run(monkeypatch, capsys, ["ocr", "--engines=mineru,paddleocr-vl"], {"front": card_b64()})

    assert code == 0
    assert [e["id"] for e in answer["engines"]] == ["mineru", "paddleocr-vl"]
    assert all(e["status"] == "done" for e in answer["engines"])
    mineru = answer["engines"][0]["result"]
    fields = {f["key"]: f["value"] for f in mineru["fields"]}
    assert fields["nameEn"] == "MD. SAMPLE PERSON"
    assert fields["nidNumber"] == "1990123456789"
    assert fields["dateOfBirth"] == "1990-03-05"
    # Model loading is reported apart from reading.
    assert mineru["loadMs"] == 3000
    assert mineru["ocrElapsedMs"] == 700
    assert "No face was found on the card. Use a sharp, well-lit image of the front side." in mineru["warnings"]
    assert answer["best"]["fields"]["nidNumber"]["engines"] == ["mineru", "paddleocr-vl"]
    assert answer["nidRead"]["status"] == "pass"

    folders = [folder for folder, _ in fake.requests]
    # Faces and quality once per request, then one process per engine.
    assert folders == [config.FACE_FOLDER, config.QUALITY_FOLDER, "ocr-mineru", "ocr-paddleocr-vl"]
    quality = fake.requests[1][1]
    assert [i["targetWidth"] for i in quality["images"]] == [1200]


def test_an_engine_that_fails_is_reported_and_the_rest_still_answer(monkeypatch, capsys):
    monkeypatch.setattr(workers, "call", FakeWorkers(ocr_fails=True))
    monkeypatch.setattr(ocr_pipeline, "ocr_skip_reason", lambda engine: None)
    code, answer = run(monkeypatch, capsys, ["ocr", "--engines=mineru"], {"front": card_b64()})

    assert code == 0
    assert answer["engines"][0]["status"] == "error"
    assert "out of memory" in answer["engines"][0]["message"]
    assert answer["nidRead"]["status"] != "pass"


def test_an_engine_this_computer_cannot_run_is_skipped(monkeypatch, capsys, fake):
    monkeypatch.setattr(ocr_pipeline, "ocr_skip_reason", lambda e: "needs 24 GB" if e.id == "chandra" else None)
    code, answer = run(monkeypatch, capsys, ["ocr", "--engines=chandra,mineru"], {"front": card_b64()})

    assert code == 0
    assert answer["engines"][0] == {"id": "chandra", "name": "Chandra OCR", "status": "skipped", "result": None,
                                    "message": "needs 24 GB"}
    assert answer["engines"][1]["status"] == "done"


def test_face_checks_run_in_one_worker_call(monkeypatch, capsys, fake):
    code, answer = run(
        monkeypatch, capsys,
        ["face", "--detectors=yunet", "--matchers=insightface", "--passive=minifasnet"],
        {"idImage": card_b64(), "selfie": card_b64(400, 400), "samePerson": True},
    )

    assert code == 0
    assert len(fake.requests) == 1
    ops = fake.requests[0][1]["ops"]
    assert [o["op"] for o in ops] == ["detect", "detect", "compare", "passive"]
    assert answer["detection"][0]["status"] == "done"
    assert answer["matching"][0]["result"]["idFace"]["faceWidthPx"] == 120
    # One library's failure is its own; the others keep their results.
    assert answer["passive"]["status"] == "error"
    assert answer["faceMatch"]["status"] == "pass"


@pytest.mark.parametrize(
    ("argv", "request_body", "message"),
    [
        (["ocr", "--engines=mineru"], {"front": "not base64!"}, "not valid base64"),
        (["ocr", "--engines=nope"], {"front": "AA=="}, "Unknown OCR engine 'nope'"),
        (["ocr", "--engines="], {"front": "AA=="}, "No OCR engine is selected"),
        (["ocr", "--engines=mineru"], {"front": base64.b64encode(b"text").decode()}, "not a supported image"),
        (["ocr", "--engines=mineru"], None, "Send the request as JSON"),
        (["face", "--detectors=insightface"], {"selfie": "AA=="}, "cannot do the detect task"),
        (["liveness", "--checkers=faceaisharp"], {"frames": ["AA=="], "steps": []}, "one step name for each frame"),
    ],
)
def test_bad_input_exits_with_code_2(monkeypatch, capsys, fake, argv, request_body, message):
    code, answer = run(monkeypatch, capsys, argv, request_body)
    assert code == 2
    assert message in answer["error"]


def test_health_reports_the_selected_models(monkeypatch, capsys, fake):
    monkeypatch.setattr("nidverify.health.ocr_skip_reason", lambda engine: None)
    code, answer = run(monkeypatch, capsys, ["health", "--engines=mineru", "--detectors=faceaisharp",
                                             "--matchers=", "--passive=", "--checkers=faceaisharp"], None)
    assert code == 0
    assert answer["selected"]["ocr"] == ["mineru"]
    assert answer["ocr"][0]["runnable"] is True
    assert [f["id"] for f in answer["face"]] == ["faceaisharp"]
    assert answer["ok"] is True


def test_tesseract_rows_become_lines_in_reading_order():
    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    rows = [
        "5\t1\t1\t1\t2\t1\t10\t60\t50\t20\t80\tSECOND",
        "5\t1\t1\t1\t1\t1\t10\t10\t40\t20\t90\tID",
        "5\t1\t1\t1\t1\t2\t60\t12\t80\t20\t70\tNO:",
        "5\t1\t1\t1\t1\t3\t150\t12\t80\t20\t-1\tskipped",
        "4\t1\t1\t1\t1\t0\t10\t10\t200\t20\t-1\t",
    ]
    lines = tesseract.parse_tsv("\n".join([header, *rows]))
    assert lines == [
        {"text": "ID NO:", "confidence": 80.0, "left": 10, "top": 10, "width": 130, "height": 22},
        {"text": "SECOND", "confidence": 80.0, "left": 10, "top": 60, "width": 50, "height": 20},
    ]


def test_tesseract_language_codes():
    assert tesseract.to_tesseract("bn,en") == "ben+eng"
    assert tesseract.to_api("ben") == "bn"
