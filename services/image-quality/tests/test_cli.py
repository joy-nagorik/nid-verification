import base64
import io
import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app import cli, model_files, quality

SERVICE_DIR = Path(__file__).resolve().parent.parent


def card(width: int, height: int) -> np.ndarray:
    """Black text-like strokes on a light card."""
    picture = np.full((height, width, 3), 225, np.uint8)
    for row in range(height // 10, height - 10, max(height // 8, 12)):
        cv2.putText(picture, "SAMPLE 1234", (width // 10, row), cv2.FONT_HERSHEY_SIMPLEX, width / 600, (20, 20, 20), 2)
    return picture


def b64(picture: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def run_main(monkeypatch, capsys, request) -> tuple[int, dict]:
    text = request if isinstance(request, str) else json.dumps(request)
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    code = cli.main()
    out = capsys.readouterr().out
    assert out.count("\n") == 1, "stdout must hold exactly one JSON object"
    return code, json.loads(out)


def test_plan_leaves_wide_pictures_alone():
    assert quality.plan(1200, 1000, 1600).scale == 1


def test_plan_picks_the_smallest_scale_that_reaches_the_target():
    assert quality.plan(800, 1000, 1600).scale == 2
    assert quality.plan(500, 1000, 1600).scale == 4
    assert quality.plan(320, 1000, 1600).scale == 4


def test_plan_says_when_even_the_largest_scale_is_not_enough():
    assert "Still small" in quality.plan(200, 1000, 1600).reason


def test_assess_flags_small_blurry_and_dark_pictures():
    sharp = quality.assess(card(1200, 760), 1000)
    assert sharp.issues == []

    blurry = cv2.GaussianBlur(card(1200, 760), (0, 0), 6)
    assert any("blurry" in issue for issue in quality.assess(blurry, 1000).issues)

    dark = (card(1200, 760) * 0.15).astype(np.uint8)
    assert any("dark" in issue for issue in quality.assess(dark, 1000).issues)

    assert any("px wide" in issue for issue in quality.assess(card(600, 380), 1000).issues)


def test_health_lists_the_upscalers():
    body = cli.handle({"command": "health"})

    assert body["ok"] is True
    assert body["engine"]["models"] == ["edsr", "fsrcnn", "lanczos"]
    assert set(body["engine"]) == {"name", "version", "models"}


def test_download_fetches_every_model_file_then_reports_health(monkeypatch, tmp_path):
    fetched = []
    monkeypatch.setattr(model_files, "fetch", lambda model: fetched.append(model.name) or tmp_path / model.name)

    body = cli.handle({"command": "download"})

    assert sorted(fetched) == sorted(model.name for model in model_files.MODELS.values())
    assert body == cli.handle({"command": "health"})


def test_enhance_enlarges_a_small_picture_and_leaves_a_large_one():
    body = cli.handle(
        {
            "command": "enhance",
            "images": [
                {"id": "small", "data": b64(card(500, 316)), "model": "lanczos", "targetWidth": 1600},
                {"id": "large", "data": b64(card(1200, 760)), "model": "lanczos", "targetWidth": 1600},
            ],
        }
    )

    small, large = body["results"]
    assert small["id"] == "small"
    assert small["scale"] == 4
    assert small["after"]["width"] == 2000
    assert small["model"] == "lanczos"
    assert small["image"].startswith("data:image/png;base64,")
    assert small["elapsedMs"] >= 0
    assert set(small["before"]) == {"width", "height", "sharpness", "brightness", "contrast", "issues"}
    assert large["id"] == "large"
    assert (large["scale"], large["image"], large["after"], large["model"]) == (1, None, None, None)


def test_target_width_sets_the_scale():
    body = cli.handle(
        {"command": "enhance", "images": [{"id": "a", "data": b64(card(500, 316)), "model": "lanczos", "targetWidth": 1000}]}
    )

    assert body["results"][0]["scale"] == 2


def test_a_repeated_picture_keeps_its_own_id():
    picture = b64(card(400, 250))
    body = cli.handle(
        {
            "command": "enhance",
            "images": [{"id": "one", "data": picture, "model": "lanczos"}, {"id": "two", "data": picture, "model": "lanczos"}],
        }
    )

    assert [result["id"] for result in body["results"]] == ["one", "two"]


def test_main_writes_one_json_object(monkeypatch, capsys):
    code, body = run_main(monkeypatch, capsys, {"command": "health"})

    assert code == 0
    assert body["ok"] is True


def test_bad_input_exits_with_2(monkeypatch, capsys):
    picture = b64(card(500, 316))
    bad = [
        {"command": "enhance", "images": [{"id": "a", "data": "not base64!"}]},
        {"command": "enhance", "images": [{"id": "a", "data": base64.b64encode(b"not an image").decode()}]},
        {"command": "enhance", "images": [{"id": "a", "data": picture, "model": "x"}]},
        {"command": "enhance", "images": [{"id": "a", "data": picture, "targetWidth": 99999}]},
        {"command": "enhance", "images": []},
        {"command": "resize"},
        {},
        "not json",
    ]
    for request in bad:
        code, body = run_main(monkeypatch, capsys, request)
        assert code == 2, request
        assert body["error"]


def test_a_failure_exits_with_1(monkeypatch, capsys):
    def broken(*args):
        raise RuntimeError("the model file is damaged")

    monkeypatch.setattr(cli.upscaler, "enlarge", broken)
    monkeypatch.setattr(cli, "_cache", OrderedDict())

    code, body = run_main(
        monkeypatch, capsys, {"command": "enhance", "images": [{"id": "a", "data": b64(card(500, 316)), "model": "lanczos"}]}
    )

    assert code == 1
    assert body == {"error": "the model file is damaged"}


def test_runs_as_a_process_and_keeps_stdout_clean():
    done = subprocess.run(
        [sys.executable, "-m", "app.cli"],
        input=json.dumps({"command": "health"}),
        capture_output=True,
        text=True,
        cwd=SERVICE_DIR,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["ok"] is True
