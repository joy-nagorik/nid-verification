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
from app.lines import TextLine, reading_order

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
        return Reading([TextLine("SAMPLE", 90.0, 1, 2, 30, 10)])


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


def test_lines_come_in_rows_from_top_to_bottom_each_left_to_right():
    name_value = TextLine("নমুনা", 80.0, 300, 104, 200, 30)
    name_label = TextLine("নাম:", 90.0, 100, 100, 80, 30)
    date = TextLine("Date of Birth", 70.0, 100, 200, 300, 30)

    assert reading_order([date, name_value, name_label]) == [name_label, name_value, date]
    assert reading_order([]) == []


def test_health_does_not_load_the_model(engine):
    body = cli.handle({"command": "health"})

    assert body == {
        "ok": True,
        "engine": {"name": "OCRia-nano", "version": "test", "model": "fake", "languages": ["bn", "en"], "device": "cpu"},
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
                {"id": "spot", "data": png(60, 30), "languages": "en", "task": "spotting", "psm": 11},
            ],
        }
    )

    assert engine.calls == ["load", "read 40", "read 60"]
    assert body["engine"]["name"] == "OCRia-nano"
    assert body["loadMs"] >= 0
    first, second = body["results"]
    assert first == {
        "id": "card",
        "width": 40,
        "height": 20,
        "lines": [{"text": "SAMPLE", "confidence": 90.0, "left": 1, "top": 2, "width": 30, "height": 10}],
        "elapsedMs": first["elapsedMs"],
        "warnings": [],
    }
    assert (second["id"], second["width"], second["height"]) == ("spot", 60, 30)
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


def test_downloaded_needs_the_models_and_the_runtime(tmp_path, monkeypatch):
    from app.engine import MODEL_FILES, OcrEngine

    monkeypatch.setenv("LITEPARSE_MODEL_DIR", "")
    engine = OcrEngine(tmp_path)
    package = tmp_path / "ocria-nano"
    package.mkdir()
    for name in MODEL_FILES:
        (package / name).write_text("x")
    assert engine.downloaded() is False

    (package / "runtime").mkdir()
    (package / "runtime" / "libonnxruntime.so").write_text("x")
    assert engine.downloaded() is True
