import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from app import cli
from app.engine import recognizer_model
from app.lines import Word, group_lines, merge, to_word

SERVICE_DIR = Path(__file__).resolve().parent.parent


class FakeEngine:
    version = "test"
    model = "fake"
    device = "cpu"

    def __init__(self, downloaded=True):
        self.calls = []
        self.is_downloaded = downloaded

    def missing(self, language_sets):
        self.calls.append(f"missing {language_sets}")
        return [] if self.is_downloaded else ["bengali.pth"]

    def download(self, language_sets):
        self.calls.append("download")
        self.is_downloaded = True

    def load(self, languages):
        self.calls.append(f"load {','.join(languages)}")

    def read(self, image, languages):
        self.calls.append(f"read {image.shape[1]} {','.join(languages)}")
        return [Word("SAMPLE", 90.0, 1, 2, 11, 7)]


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


def test_words_on_one_row_become_one_line():
    words = [
        Word("PERSON", 80, 130, 12, 230, 40),
        Word("SAMPLE", 90, 10, 10, 110, 40),
        Word("BELOW", 70, 10, 80, 100, 110),
        Word("FARAWAY", 60, 900, 10, 1000, 40),
    ]

    lines = [merge(line) for line in group_lines(words)]

    assert [line.text for line in lines] == ["SAMPLE PERSON", "FARAWAY", "BELOW"]
    assert lines[0].confidence == 85.0
    assert (lines[0].left, lines[0].top, lines[0].right, lines[0].bottom) == (10, 10, 230, 40)


def test_corner_points_and_confidence_are_converted():
    word = to_word([[-2, 5], [50, 4], [51, 20], [-1, 21]], " hi ", 0.5)

    assert word == Word("hi", 50.0, 0, 4, 51, 21)


def test_the_model_choice_follows_easyocr():
    assert recognizer_model(("bn", "en"))["filename"] == "bengali.pth"
    assert recognizer_model(("en",))["filename"] == "english_g2.pth"
    assert recognizer_model(("fr", "en"))["filename"] == "latin_g2.pth"


def test_health_does_not_load_the_model(engine):
    body = cli.handle({"command": "health"})

    assert body == {
        "ok": True,
        "engine": {"name": "EasyOCR", "version": "test", "model": "fake", "languages": ["bn", "en"], "device": "cpu"},
        "error": None,
    }
    assert engine.calls == ["missing [('bn', 'en'), ('bn',), ('en',)]"]


def test_health_reports_missing_model_files(engine):
    engine.is_downloaded = False

    body = cli.handle({"command": "health"})

    assert body["ok"] is False
    assert "download" in body["error"]
    assert "bengali.pth" in body["error"]


def test_download_fetches_then_reports_health(engine):
    engine.is_downloaded = False

    body = cli.handle({"command": "download"})

    assert "download" in engine.calls
    assert body["ok"] is True


def test_ocr_loads_once_and_reads_every_image_in_order(engine):
    body = cli.handle(
        {
            "command": "ocr",
            "images": [
                {"id": "card", "data": png(40, 20), "languages": "bn,en", "task": None, "psm": None},
                {"id": "spot", "data": png(60, 30), "languages": "en", "task": "spotting", "psm": 11},
            ],
        }
    )

    assert engine.calls == [
        "missing [('bn', 'en'), ('en',)]", "load bn,en", "load en", "read 40 bn,en", "read 60 en",
    ]
    assert body["engine"]["name"] == "EasyOCR"
    assert body["engine"]["languages"] == ["bn", "en"]
    assert body["loadMs"] >= 0
    first, second = body["results"]
    assert first == {
        "id": "card",
        "width": 40,
        "height": 20,
        "lines": [{"text": "SAMPLE", "confidence": 90.0, "left": 1, "top": 2, "width": 10, "height": 5}],
        "elapsedMs": first["elapsedMs"],
        "warnings": [],
    }
    assert (second["id"], second["width"], second["height"]) == ("spot", 60, 30)
    assert second["warnings"] == []
    assert body["memory"]["processPeakMb"] > 0
    assert set(body["memory"]) == {"processPeakMb", "workersPeakMb", "gpuPeakMb"}


def test_ocr_without_model_files_fails_without_loading(engine, monkeypatch, capsys):
    engine.is_downloaded = False

    code, body = run_main(monkeypatch, capsys, {"command": "ocr", "images": [{"id": "a", "data": png()}]})

    assert code == 1
    assert "download" in body["error"]
    assert not any(call.startswith("load") for call in engine.calls)


def test_main_writes_one_json_object(engine, monkeypatch, capsys):
    code, body = run_main(monkeypatch, capsys, {"command": "ocr", "images": [{"id": "a", "data": png()}, {"id": "b", "data": png()}]})

    assert code == 0
    assert [result["id"] for result in body["results"]] == ["a", "b"]


def test_bad_input_exits_with_2_before_loading(engine, monkeypatch, capsys):
    bad = [
        {"command": "ocr", "images": [{"id": "a", "data": "not base64!"}]},
        {"command": "ocr", "images": [{"id": "a", "data": base64.b64encode(b"not an image").decode()}]},
        {"command": "ocr", "images": [{"id": "a", "data": ""}]},
        {"command": "ocr", "images": [{"id": "a", "data": png(), "languages": "xx"}]},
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
    def broken(image, languages):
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
