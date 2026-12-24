import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from app import cli
from app.engine import PROMPTS, SHORT_TASKS, OcrEngine, Reading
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

    def read_many(self, items, batch_size=4):
        self.calls.append(f"read {' '.join(f'{image.width} {task}' for image, task in items)} in batches of {batch_size}")
        return [Reading([TextLine("SAMPLE", 90.0)], truncated=task == "table", seconds=0.25) for _, task in items]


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

    assert engine.calls == ["load", "read 40 ocr 60 table in batches of 4"]
    assert body["engine"]["name"] == "Qwen3-VL"
    assert body["loadMs"] >= 0
    first, second = body["results"]
    assert first == {
        "id": "card",
        "width": 40,
        "height": 20,
        "lines": [{"text": "SAMPLE", "confidence": 90.0, "left": 0, "top": 0, "width": 0, "height": 0}],
        "elapsedMs": 250,
        "warnings": [],
    }
    assert (second["id"], second["width"], second["height"]) == ("table", 60, 30)
    assert second["warnings"] == [cli.TRUNCATED]
    assert body["memory"]["processPeakMb"] > 0
    assert set(body["memory"]) == {"processPeakMb", "workersPeakMb", "gpuPeakMb"}


def test_the_nid_tasks_ask_for_the_labels_the_nid_parser_reads():
    for label in ("নাম:", "Name:", "পিতা:", "মাতা:", "Date of Birth:", "ID NO:"):
        assert label in PROMPTS["nid-front"]
    assert "ঠিকানা:" in PROMPTS["nid-back"]
    assert set(SHORT_TASKS) == {"nid-front", "nid-back"}


def test_nid_images_are_generated_together_and_the_others_one_at_a_time(monkeypatch):
    ocr = OcrEngine("org/model", "rev", SERVICE_DIR / "models", "cpu", max_new_tokens=1024)
    batches = []

    def generate(images, tasks):
        batches.append(tasks)
        return [Reading([TextLine(f"{task} {image.width}", 90.0)], False, 1.0) for image, task in zip(images, tasks)]

    monkeypatch.setattr(ocr, "_load", lambda: None)
    monkeypatch.setattr(ocr, "_generate", generate)
    items = [
        (Image.new("RGB", (width, 10)), task)
        for width, task in [(1, "nid-front"), (2, "ocr"), (3, "nid-back"), (4, "nid-front"), (5, "table")]
    ]

    readings = ocr.read_many(items, batch_size=2)

    # The answers keep the order of the request, whatever was batched.
    assert [r.lines[0].text for r in readings] == ["nid-front 1", "ocr 2", "nid-back 3", "nid-front 4", "table 5"]
    assert batches == [["nid-front", "nid-back"], ["nid-front"], ["ocr"], ["table"]]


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
    def broken(items, batch_size):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(engine, "read_many", broken)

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


def test_serve_answers_requests_on_a_socket_and_exits_when_idle(engine, tmp_path):
    import os
    import socket
    import tempfile
    import threading

    path = os.path.join(tempfile.mkdtemp(dir="/tmp"), "w.sock")  # a socket path must stay under 104 bytes
    exit_codes = []
    server = threading.Thread(target=lambda: exit_codes.append(cli.serve(path, idle_seconds=1.0)))
    server.start()

    def ask(request: dict) -> dict:
        for _ in range(100):
            if os.path.exists(path):
                break
            threading.Event().wait(0.05)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(path)
            connection.sendall(json.dumps(request).encode())
            connection.shutdown(socket.SHUT_WR)
            data = b""
            while chunk := connection.recv(65536):
                data += chunk
        return json.loads(data)

    first = ask({"command": "ocr", "images": [{"id": "a", "data": png(), "task": "nid-front"}]})
    second = ask({"command": "ocr", "images": [{"id": "b", "data": png()}]})
    bad = ask({"command": "nope"})
    server.join(timeout=10)

    assert first["code"] == 0 and first["answer"]["results"][0]["id"] == "a"
    assert second["code"] == 0 and second["answer"]["results"][0]["id"] == "b"
    assert bad["code"] == 2
    # The model is loaded when the worker starts, before the first request (each request's load() then returns at once).
    assert engine.calls[0] == "load"
    assert exit_codes == [0]
    assert not os.path.exists(path)


class _Step:
    """One step of mlx-vlm's stream_generate: a token, its log-probabilities, and the text it completed (if any)."""

    def __init__(self, token, probability, text, finish_reason=None):
        import math

        self.token = token
        self.logprobs = {token: _Item(math.log(probability))}
        self.text = text
        self.finish_reason = finish_reason


class _Item:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


def test_the_mlx_engine_turns_tokens_into_lines_with_their_confidence(monkeypatch):
    import mlx_vlm
    import mlx_vlm.prompt_utils

    from app.engine_mlx import MlxOcrEngine

    seen = {}

    def stream_generate(model, processor, prompt, image, max_tokens, temperature, skip_special_tokens):
        seen.update(image=image[0].size, max_tokens=max_tokens, temperature=temperature)
        # "নাম" arrives after three tokens; the line ends with a newline token.
        yield from [
            _Step(1, 0.5, ""), _Step(2, 0.7, ""), _Step(3, 0.9, "নাম: রহিম"), _Step(4, 1.0, "\n"),
            _Step(5, 0.8, "ID NO: 123", finish_reason="stop"),
        ]

    monkeypatch.setattr(mlx_vlm, "stream_generate", stream_generate, raising=False)
    monkeypatch.setattr(mlx_vlm.prompt_utils, "apply_chat_template", lambda *a, **k: "prompt")
    engine = MlxOcrEngine("mlx-community/test", "0" * 40, Path("."), max_new_tokens=1024)
    engine._model, engine._processor = type("M", (), {"config": None})(), object()

    big = Image.new("RGB", (3000, 2000), "white")
    [reading] = engine.read_many([(big, "nid-front")])

    assert [line.text for line in reading.lines] == ["নাম: রহিম", "ID NO: 123"]
    assert [line.confidence for line in reading.lines] == [70.0, 80.0]  # the newline token counts for neither
    assert not reading.truncated
    assert seen["max_tokens"] == SHORT_TASKS["nid-front"] and seen["temperature"] == 0.0
    width, height = seen["image"]
    assert width * height <= 1600 * 32 * 32 and abs(width / height - 1.5) < 0.01  # made smaller, same shape


def test_an_mlx_community_model_gets_the_mlx_engine(monkeypatch):
    monkeypatch.setattr(cli, "_engine", None)
    monkeypatch.setenv("QWEN3VL_MODEL", "mlx-community/Qwen3-VL-4B-Instruct-8bit")
    engine = cli.get_engine()
    assert type(engine).__name__ == "MlxOcrEngine"
    assert engine.version == "0943db6"
    monkeypatch.setattr(cli, "_engine", None)
