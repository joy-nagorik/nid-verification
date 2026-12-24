import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from app import cli
from app.engine import Reading
from app.lines import TextLine, Token, build_lines, html_to_lines

SERVICE_DIR = Path(__file__).resolve().parent.parent


class FakeEngine:
    version = "test"
    model = "fake"
    device = "cpu"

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
        return Reading([TextLine("SAMPLE", None, 1, 2, 10, 5)], truncated=image.width > 50)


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


def test_html_becomes_one_string_per_printed_line():
    html = "<p>Name<br/>SAMPLE\nPERSON</p><table><tr><td>ID</td><td>123</td></tr></table><img alt='a face'/>"

    assert html_to_lines(html) == ["Name", "SAMPLE PERSON", "ID 123"]


def test_blocks_give_boxes_and_pictures_are_skipped():
    raw = (
        '<div data-bbox="100 200 500 400" data-label="Text"><p>SAMPLE</p></div>'
        '<div data-bbox="0 0 90 90" data-label="Image"><img alt="a portrait"/>A person</div>'
    )

    assert build_lines(raw, Image.new("RGB", (2000, 1000)), []) == [TextLine("SAMPLE", None, 200, 200, 800, 200)]


def test_confidence_is_the_probability_of_the_tokens_that_wrote_the_line():
    pieces = [('<div data-bbox="0 0 500 500" data-label="Text"><p>', 0.1), ("SAM", 0.9), ("PLE", 0.7), ("</p></div>", 0.1)]
    raw = "".join(text for text, _ in pieces)

    lines = build_lines(raw, Image.new("RGB", (100, 100)), [Token(*piece) for piece in pieces])

    assert [(line.text, line.confidence) for line in lines] == [("SAMPLE", 80.0)]


def test_output_without_blocks_keeps_the_text():
    assert build_lines("SAMPLE", Image.new("RGB", (100, 100)), []) == [TextLine("SAMPLE", None)]


def test_health_does_not_load_the_model(engine):
    body = cli.handle({"command": "health"})

    assert body == {
        "ok": True,
        "engine": {"name": "Chandra OCR", "version": "test", "model": "fake", "languages": ["multilingual"], "device": "cpu"},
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
                {"id": "wide", "data": png(60, 30), "languages": "en", "task": "ocr", "psm": 11},
            ],
        }
    )

    assert engine.calls == ["load", "read 40", "read 60"]
    assert body["engine"]["name"] == "Chandra OCR"
    assert body["loadMs"] >= 0
    first, second = body["results"]
    assert first == {
        "id": "card",
        "width": 40,
        "height": 20,
        "lines": [{"text": "SAMPLE", "confidence": None, "left": 1, "top": 2, "width": 10, "height": 5}],
        "elapsedMs": first["elapsedMs"],
        "warnings": [],
    }
    assert (second["id"], second["width"], second["height"]) == ("wide", 60, 30)
    assert second["warnings"] == [cli.TRUNCATED]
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
