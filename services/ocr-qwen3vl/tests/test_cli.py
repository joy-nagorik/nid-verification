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
from app.lines import TextLine, build_lines, line_confidences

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

    def read(self, image, task):
        self.calls.append(f"read {image.width} {task}")
        return Reading([TextLine("SAMPLE", 90.0)], truncated=task == "table")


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


def test_confidence_is_the_mean_token_probability_of_each_line():
    tokens = ["SAM", "PLE", "\n", "\n", "TWO", "\n"]
    probabilities = [0.9, 0.7, 0.1, 0.1, 0.5, 0.1]

    assert line_confidences(tokens, probabilities) == [80.0, 0.0, 50.0, 0.0]


def test_formatting_marks_are_removed_and_blank_lines_skipped():
    output = "## **SAMPLE**\n\n```markdown\n<tr><td>ID</td><td>123</td></tr>\n```"

    lines = build_lines(output, [80.0, 0.0, 10.0, 60.0, 10.0])

    assert lines == [TextLine("SAMPLE", 80.0), TextLine("ID 123", 60.0)]


def test_health_does_not_load_the_model(engine):
    body = cli.handle({"command": "health"})

    assert body == {
        "ok": True,
        "engine": {"name": "Qwen3-VL", "version": "test", "model": "fake", "languages": ["multilingual"], "device": "cpu"},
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
                {"id": "table", "data": png(60, 30), "languages": "en", "task": "table", "psm": 11},
            ],
        }
    )

    assert engine.calls == ["load", "read 40 ocr", "read 60 table"]
    assert body["engine"]["name"] == "Qwen3-VL"
    assert body["loadMs"] >= 0
    first, second = body["results"]
    assert first == {
        "id": "card",
        "width": 40,
        "height": 20,
        "lines": [{"text": "SAMPLE", "confidence": 90.0, "left": 0, "top": 0, "width": 0, "height": 0}],
        "elapsedMs": first["elapsedMs"],
        "warnings": [],
    }
    assert (second["id"], second["width"], second["height"]) == ("table", 60, 30)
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
        {"command": "ocr", "images": [{"id": "a", "data": png(), "task": "chart"}]},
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
    def broken(image, task):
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


@pytest.mark.parametrize(
    ("model", "revision"),
    [
        (None, "89644892e4d85e24eaac8bacfd4f463576704203"),
        ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    ],
)
def test_the_chosen_model_gets_its_pinned_revision(monkeypatch, model, revision):
    monkeypatch.setattr(cli, "_engine", None)
    monkeypatch.delenv("QWEN3VL_REVISION", raising=False)
    if model is None:
        monkeypatch.delenv("QWEN3VL_MODEL", raising=False)
    else:
        monkeypatch.setenv("QWEN3VL_MODEL", model)
    ocr = cli.get_engine()
    assert ocr.name == (model or cli.DEFAULT_MODEL).split("/")[-1]
    assert ocr.version == revision[:7]
    assert not ocr.loaded


def test_a_model_without_a_pin_needs_a_revision(monkeypatch):
    monkeypatch.setattr(cli, "_engine", None)
    monkeypatch.setenv("QWEN3VL_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
    monkeypatch.delenv("QWEN3VL_REVISION", raising=False)
    with pytest.raises(RuntimeError, match="No pinned revision"):
        cli.get_engine()
    monkeypatch.setenv("QWEN3VL_REVISION", "abcdef0123")
    assert cli.get_engine().version == "abcdef0"
