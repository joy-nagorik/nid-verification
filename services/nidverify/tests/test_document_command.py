"""The document command end to end, with the engine workers replaced by fakes. All names and numbers are invented."""

from __future__ import annotations

import base64
import io
import json

import pytest
from PIL import Image

from nidverify import cli, config, document_pipeline, workers

PAGES = {
    0: ["National Board of Revenue", "Taxpayer's Identification Number (TIN) Certificate", "TIN : 123456789012"],
    1: ["1) Name : SAMPLE PERSON KHAN", "2) Father's Name : EXAMPLE FATHER KHAN", "Date : 12/01/2023"],
}


def page_b64(width: int = 1240, height: int = 1754) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (250, 250, 250)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


class FakeWorkers:
    """Answers like the image-quality and OCR workers: each page gets its own lines. Records every request."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, folder: str, request: dict, name: str, timeout: int | None = None, env=(), warm=None) -> dict:
        self.requests.append((folder, request))
        if folder == config.QUALITY_FOLDER:
            quality = {"width": 1240, "height": 1754, "sharpness": 300.0, "brightness": 230.0, "contrast": 40.0,
                       "issues": []}
            return {"results": [{"id": i["id"], "before": quality, "after": None, "scale": 1, "model": None,
                                 "reason": "Large enough.", "image": None, "elapsedMs": 5} for i in request["images"]]}

        def lines(item_id: str) -> list[dict]:
            page = int(item_id.split("-")[0].removeprefix("page"))
            return [{"text": t, "confidence": 88.0, "left": 100, "top": 100 + 60 * i, "width": 900, "height": 40}
                    for i, t in enumerate(PAGES[page])]

        return {
            "engine": {"name": name, "version": "1.0"},
            "loadMs": 2000,
            "results": [{"id": i["id"], "lines": lines(i["id"]), "elapsedMs": 400, "warnings": []}
                        for i in request["images"]],
            "memory": {"processPeakMb": 1500.0, "workersPeakMb": None, "gpuPeakMb": None},
        }


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeWorkers:
    worker = FakeWorkers()
    monkeypatch.setattr(workers, "call", worker)
    monkeypatch.setattr(document_pipeline, "ocr_skip_reason", lambda engine: None)
    return worker


def run(monkeypatch, capsys, argv: list[str], request: dict | None):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(request) if request is not None else ""))
    code = cli.main(argv)
    return code, json.loads(capsys.readouterr().out)


def test_document_reads_every_page_in_one_worker_call_per_engine(monkeypatch, capsys, fake):
    request = {"pages": [page_b64(), page_b64()], "nid": {"nameEn": "MD. SAMPLE PERSON KHAN"}}
    code, answer = run(monkeypatch, capsys, ["document", "--type=etin", "--engines=mineru,orus"], request)

    assert code == 0, answer
    assert answer["documentType"] == "etin"
    assert answer["title"] == "e-TIN certificate"
    assert [e["status"] for e in answer["engines"]] == ["done", "done"]
    result = answer["engines"][0]["result"]
    fields = {f["key"]: f["value"] for f in result["fields"]}
    # Fields from both pages.
    assert fields["tinNumber"] == "123456789012"
    assert fields["name"] == "SAMPLE PERSON KHAN"
    assert fields["issueDate"] == "2023-01-12"
    assert len(result["pages"]) == 2
    assert result["pages"][1]["rawText"].startswith("1) Name")
    assert result["loadMs"] == 2000
    assert result["ocrElapsedMs"] == 800

    chosen = {f["key"]: f for f in answer["fields"]}
    assert chosen["tinNumber"]["value"] == "123456789012"
    assert answer["best"]["fields"]["tinNumber"]["engines"] == ["mineru", "orus"]
    assert answer["documentRead"] == {"label": "e-TIN read", "status": "pass", "detail": "TIN 123456789012",
                                      "engine": None, "notes": None}
    assert answer["nameMatch"]["status"] == "pass"

    folders = [folder for folder, _ in fake.requests]
    assert folders == [config.QUALITY_FOLDER, "ocr-mineru", "ocr-orus"]
    assert [i["id"] for i in fake.requests[1][1]["images"]] == ["page0-0", "page1-0"]


def test_tesseract_reads_pages_with_its_full_page_passes_only():
    plans = document_pipeline.plans_of(config.OCR_ENGINES["tesseract"])
    assert [p.name for p in plans] == ["mixed", "english"]
    assert [p.name for p in document_pipeline.plans_of(config.OCR_ENGINES["paddleocr-vl"])] == ["card"]


def test_document_rejects_an_unknown_type_and_too_many_pages(monkeypatch, capsys, fake):
    code, answer = run(monkeypatch, capsys, ["document", "--type=passport", "--engines=orus"], {"pages": [page_b64()]})
    assert code == 2
    assert answer["error"] == "Unknown document type 'passport'. Use one of: etin, bank, income."

    code, answer = run(monkeypatch, capsys, ["document", "--type=bank", "--engines=orus"], {"pages": []})
    assert code == 2
    assert answer["error"] == "Send at least one page of the document."

    many = {"pages": [page_b64(20, 20)] * 11}
    code, answer = run(monkeypatch, capsys, ["document", "--type=bank", "--engines=orus"], many)
    assert code == 2
    assert "at most" in answer["error"]


def test_document_without_the_nid_leaves_the_name_check_pending(monkeypatch, capsys, fake):
    code, answer = run(monkeypatch, capsys, ["document", "--type=etin", "--engines=orus"], {"pages": [page_b64()]})
    assert code == 0
    assert answer["nameMatch"]["status"] == "pending"
