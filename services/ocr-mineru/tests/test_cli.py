import base64
import io
import json
import subprocess
import sys
from pathlib import Path

# First, so MinerU's environment is set before MinerU is imported.
from app import cli  # isort: skip

import pytest
from mineru.backend.analysis.pdf.text import content
from PIL import Image

from app import scores
from app.lines import TextLine, build_lines, confidence_in
from app.scores import OcrScore

SERVICE_DIR = Path(__file__).resolve().parent.parent


class FakeEngine:
    version = "test"
    model = "fake"
    runs_on = "cpu"

    def __init__(self, downloaded=True):
        self.calls = []
        self.is_downloaded = downloaded

    def downloaded(self):
        return self.is_downloaded

    def download(self):
        self.calls.append("download")
        self.is_downloaded = True

    def load(self):
        self.calls.append("load")

    def read(self, image):
        self.calls.append(f"read {image.width}")
        return [TextLine("SAMPLE", 97.5, 1, 2, 10, 5)]


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(cli, "get_engine", lambda: fake)
    return fake


def png(width=40, height=20) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def run_main(monkeypatch, capsys, request) -> tuple[int, dict]:
    text = request if isinstance(request, str) else json.dumps(request)
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    code = cli.main()
    out = capsys.readouterr().out
    assert out.count("\n") == 1, "stdout must hold exactly one JSON object"
    return code, json.loads(out)


def block(kind, content, box=(0.1, 0.2, 0.5, 0.4)):
    return {"type": kind, "bbox": list(box), "content": content}


def test_spans_of_a_text_block_are_joined_and_boxes_become_pixels():
    spans = [{"type": "text", "content": "ID "}, {"type": "equation_inline", "content": "123"}]

    assert build_lines([block("text", spans)], 1000, 500) == [TextLine("ID 123", None, 100, 100, 400, 100)]


def test_table_rows_become_lines():
    html = "<table><tr><td>Name:</td><td>SAMPLE</td></tr><tr><td>ID</td><td>123</td></tr></table>"
    table = block("table", [block("table_body", html)])

    assert [line.text for line in build_lines([table], 100, 100)] == ["Name: SAMPLE", "ID 123"]


def test_pictures_and_lone_formulas_are_skipped():
    picture = block("image", [block("image_body", "a seal")])
    formula = block("text", [{"type": "equation_inline", "content": "^{2}"}])

    assert build_lines([picture, formula], 100, 100) == []


def text_block(text, box=(0.1, 0.2, 0.5, 0.4)):
    return block("text", [{"type": "text", "content": text}], box)


def test_a_line_read_alike_by_ocr_gets_the_mean_score_of_its_pieces():
    pieces = [OcrScore(0.3, 0.25, 0.5, 0.35, 0.7, "9151657492"), OcrScore(0.1, 0.25, 0.25, 0.35, 0.9, "NID No.")]
    elsewhere = OcrScore(0.6, 0.6, 0.9, 0.9, 0.1, "NID No. 9151657492")

    lines = build_lines([text_block("NID No. 915-165-7492")], 1000, 500, [*pieces, elsewhere])

    assert lines[0].confidence == 80.0


def test_ocr_text_of_another_line_in_the_block_is_left_out():
    name = OcrScore(0.1, 0.2, 0.4, 0.25, 0.99, "Name")
    value = OcrScore(0.1, 0.3, 0.4, 0.35, 0.5, "MD.JOYNALABEDIN")

    assert confidence_in((0.1, 0.2, 0.5, 0.4), "Name", [name, value]) == 99.0


def test_a_small_ocr_slip_still_counts_as_the_same_text():
    read = OcrScore(0.1, 0.2, 0.5, 0.3, 0.98, "Government of/thę People's Republic of Bangladesh")

    assert confidence_in((0.1, 0.2, 0.5, 0.4), "Government of the People's Republic of Bangladesh", [read]) == 98.0


def test_a_line_the_ocr_read_differently_has_no_confidence():
    # The OCR model cannot read Bangla, so it reads something else where the language model reads a name.
    misread = OcrScore(0.1, 0.2, 0.5, 0.3, 0.63, ":四可同")

    assert build_lines([text_block("শিরিন আক্তার")], 100, 100, [misread])[0].confidence is None


def test_a_line_partly_read_by_ocr_has_no_confidence():
    english_only = OcrScore(0.3, 0.2, 0.5, 0.3, 0.97, "National ID Card")

    assert confidence_in((0.1, 0.2, 0.5, 0.4), "জাতীয় পরিচয়পত্র / National ID Card", [english_only]) is None


def test_a_line_with_no_ocr_text_in_its_block_has_no_confidence():
    assert build_lines([text_block("SAMPLE")], 100, 100, [OcrScore(0.6, 0.6, 0.9, 0.9, 0.5, "SAMPLE")])[0].confidence is None


def test_scores_are_collected_from_the_spans_minerU_builds():
    ocr_results = [{"bbox": [20, 10, 60, 30], "text": "SAMPLE", "score": 0.875}, {"bbox": [70, 10, 90, 30], "text": " "}]

    with scores.collect() as found:
        content._build_page_text_formula_spans([], ocr_results, (200.0, 100.0), 1.0)

    assert len(found) == 1
    assert found[0][:5] == pytest.approx((0.1, 0.1, 0.3, 0.3, 0.875))
    assert found[0].text == "SAMPLE"


def test_nothing_is_collected_outside_a_collection():
    content._build_page_text_formula_spans([], [{"bbox": [20, 10, 60, 30], "text": "A", "score": 1}], (200.0, 100.0), 1.0)

    with scores.collect() as found:
        pass

    assert found == []


def test_health_does_not_load_the_model(engine):
    body = cli.handle({"command": "health"})

    assert body == {
        "ok": True,
        "engine": {"name": "MinerU", "version": "test", "model": "fake", "languages": ["multilingual"], "device": "cpu"},
        "error": None,
    }
    assert engine.calls == []


def test_health_reports_missing_model_files(engine):
    engine.is_downloaded = False

    body = cli.handle({"command": "health"})

    assert body["ok"] is False
    assert "download" in body["error"]


def test_download_fetches_then_reports_health(engine):
    engine.is_downloaded = False

    body = cli.handle({"command": "download"})

    assert engine.calls == ["download"]
    assert body["ok"] is True


def test_ocr_loads_once_and_reads_every_image_in_order(engine):
    body = cli.handle(
        {
            "command": "ocr",
            "images": [
                {"id": "card", "data": png(40, 20), "languages": "bn,en", "task": None, "psm": None},
                {"id": "back", "data": png(60, 30), "languages": "en", "task": "ocr", "psm": 11},
            ],
        }
    )

    assert engine.calls == ["load", "read 40", "read 60"]
    assert body["engine"]["name"] == "MinerU"
    assert body["loadMs"] >= 0
    first, second = body["results"]
    assert first == {
        "id": "card",
        "width": 40,
        "height": 20,
        "lines": [{"text": "SAMPLE", "confidence": 97.5, "left": 1, "top": 2, "width": 10, "height": 5}],
        "elapsedMs": first["elapsedMs"],
        "warnings": [],
    }
    assert (second["id"], second["width"], second["height"]) == ("back", 60, 30)
    assert second["warnings"] == []
    assert body["memory"]["processPeakMb"] > 0
    assert set(body["memory"]) == {"processPeakMb", "workersPeakMb", "gpuPeakMb"}


def test_ocr_without_model_files_fails_without_loading(engine, monkeypatch, capsys):
    engine.is_downloaded = False

    code, body = run_main(monkeypatch, capsys, {"command": "ocr", "images": [{"id": "a", "data": png()}]})

    assert code == 1
    assert "download" in body["error"]
    assert engine.calls == []


def test_main_writes_one_json_object(engine, monkeypatch, capsys):
    code, body = run_main(monkeypatch, capsys, {"command": "ocr", "images": [{"id": "a", "data": png()}, {"id": "b", "data": png()}]})

    assert code == 0
    assert [result["id"] for result in body["results"]] == ["a", "b"]


def test_bad_input_exits_with_2_before_loading(engine, monkeypatch, capsys):
    bad = [
        {"command": "ocr", "images": [{"id": "a", "data": "not base64!"}]},
        {"command": "ocr", "images": [{"id": "a", "data": base64.b64encode(b"not an image").decode()}]},
        {"command": "ocr", "images": [{"id": "a", "data": ""}]},
        {"command": "ocr", "images": []},
        {"command": "unload"},
        {},
        "not json",
    ]
    for request in bad:
        code, body = run_main(monkeypatch, capsys, request)
        assert code == 2, request
        assert body["error"]
    assert engine.calls == []


def test_an_engine_failure_exits_with_1(engine, monkeypatch, capsys):
    def broken(image):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(engine, "read", broken)

    code, body = run_main(monkeypatch, capsys, {"command": "ocr", "images": [{"id": "a", "data": png()}]})

    assert (code, body) == (1, {"error": "out of memory"})


def test_unknown_command_runs_as_a_process_with_clean_stdout():
    done = subprocess.run(
        [sys.executable, "-m", "app.cli"],
        input=json.dumps({"command": "nope"}),
        capture_output=True,
        text=True,
        cwd=SERVICE_DIR,
        timeout=120,
    )

    assert done.returncode == 2, done.stderr
    assert json.loads(done.stdout) == {"error": "Unknown command 'nope'. Use health, download or ocr."}
