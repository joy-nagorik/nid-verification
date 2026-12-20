import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import cli
from app.active import BLINK, STRAIGHT, TURN_LEFT, TURN_RIGHT, Signals, judge_step, yaw_degrees
from app.images import Analysis, Face
from app.passive import crop_box

SERVICE_DIR = Path(__file__).resolve().parent.parent


class FakeEngine:
    match_threshold = 0.40
    no_match_threshold = 0.25
    judge = staticmethod(judge_step)

    def __init__(self, faces=(), upright_only_when_portrait=False):
        self.faces = list(faces)
        self.upright_only_when_portrait = upright_only_when_portrait
        self.loads = 0

    def load(self):
        self.loads += 1

    def detect(self, picture):
        if self.upright_only_when_portrait:
            height, width = picture.shape[:2]
            # Eyes above the mouth only when the picture stands upright.
            points = ((20, 20), (60, 20), (40, 40), (25, 60), (55, 60))
            sideways = ((20, 20), (20, 60), (40, 40), (60, 25), (60, 55))
            return [Face(10, 10, 100, 100, 0.9 if height > width else 0.6, points if height > width else sideways)]
        return self.faces

    def analyze(self, picture):
        if not self.faces:
            return None
        return Analysis(picture, self.faces[0], np.array([1.0, 0.0]), len(self.faces))

    def real_probability(self, picture, face):
        return 0.91234, True

    def read(self, picture):
        # A brightness code stands in for what the frame shows.
        code = round(picture.mean() / 10) * 10
        yaw = {10: 0.0, 20: 0.0, 30: 30.0, 40: -30.0, 50: 0.0}[code]
        return Signals(1, yaw, 0.9 if code == 20 else 0.05)


FACE = Face(10, 10, 100, 100, 0.9, ((20, 20), (60, 20), (40, 40), (25, 60), (55, 60)))


def engines(**overrides):
    fakes = {
        "faceaisharp": FakeEngine([FACE]),
        "mediapipe": FakeEngine(),
        "yunet": FakeEngine([FACE]),
        "insightface": FakeEngine([FACE]),
        "minifasnet": FakeEngine(),
        "face-landmarker": FakeEngine(),
    }
    fakes.update(overrides)
    return cli.Engines(create=lambda spec: fakes[spec.id])


def png(width=400, height=300, gray=255) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (gray, gray, gray)).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def run(*ops, available=None):
    return cli.handle({"command": "run", "ops": list(ops)}, available or engines())["results"]


def test_detect_returns_boxes_in_picture_coordinates():
    (result,) = run({"op": "detect", "engine": "yunet", "image": png()})

    body = result["result"]
    assert result["ok"] is True
    assert (body["width"], body["height"], body["rotation"]) == (400, 300, 0)
    assert body["faces"][0]["box"] == {"left": 10, "top": 10, "width": 100, "height": 100}
    assert body["faces"][0]["landmarks"][0] == {"x": 20, "y": 20}
    assert body["memory"]["processPeakMb"] > 0


def test_detect_reports_full_size_coordinates_for_large_pictures():
    (result,) = run({"op": "detect", "engine": "yunet", "image": png(6000, 1000)})

    body = result["result"]
    assert (body["width"], body["height"]) == (6000, 1000)
    # Found at (10, 10) in the 3000 px working copy.
    assert body["faces"][0]["box"] == {"left": 20, "top": 20, "width": 200, "height": 200}


def test_auto_rotate_turns_the_picture_until_the_face_is_upright():
    available = engines(faceaisharp=FakeEngine(upright_only_when_portrait=True))

    (result,) = run({"op": "detect", "engine": "faceaisharp", "image": png(400, 300), "autoRotate": True}, available=available)

    body = result["result"]
    assert body["rotation"] == 90
    assert (body["width"], body["height"]) == (300, 400)
    assert body["faces"][0]["confidence"] == 0.9


def test_auto_rotate_works_for_the_other_detectors_too():
    available = engines(yunet=FakeEngine(upright_only_when_portrait=True))

    (result,) = run({"op": "detect", "engine": "yunet", "image": png(400, 300), "autoRotate": True}, available=available)

    assert result["result"]["rotation"] == 90


def test_detect_falls_back_to_a_padded_picture_for_close_ups():
    class CloseUp(FakeEngine):
        def close_up(self, picture):
            return FACE

    (result,) = run({"op": "detect", "engine": "faceaisharp", "image": png()}, available=engines(faceaisharp=CloseUp()))

    assert len(result["result"]["faces"]) == 1


def test_engine_must_exist_and_offer_the_task():
    for engine in ("nothing", "minifasnet", None):
        (result,) = run({"op": "detect", "engine": engine, "image": png()})
        assert result == {
            "ok": False,
            "error": "Unknown engine. Use one of: faceaisharp, mediapipe, yunet.",
            "kind": "input",
        }


def test_engine_that_failed_to_load_is_reported_once_and_not_retried():
    broken = FakeEngine()

    def fail():
        broken.loads += 1
        raise RuntimeError("no model")

    broken.load = fail
    results = run(
        {"op": "detect", "engine": "mediapipe", "image": png()},
        {"op": "detect", "engine": "mediapipe", "image": png()},
        {"op": "detect", "engine": "yunet", "image": png()},
        available=engines(mediapipe=broken),
    )

    assert [r["ok"] for r in results] == [False, False, True]
    assert results[0]["kind"] == "engine"
    assert "MediaPipe could not be loaded: no model" in results[1]["error"]
    assert broken.loads == 1


def test_each_engine_loads_once_and_only_when_used():
    fakes = {"yunet": FakeEngine([FACE]), "faceaisharp": FakeEngine([FACE])}
    available = cli.Engines(create=lambda spec: fakes[spec.id])

    response = cli.handle(
        {"command": "run", "ops": [{"op": "detect", "engine": "yunet", "image": png()}] * 3}, available
    )

    assert fakes["yunet"].loads == 1
    assert fakes["faceaisharp"].loads == 0
    assert set(response["loadMs"]) == {"yunet"}


def test_compare_and_missing_face():
    (body,) = run({"op": "compare", "engine": "insightface", "image1": png(), "image2": png()})
    result = body["result"]
    assert (result["similarity"], result["verdict"], result["matchPercentage"]) == (1.0, "match", 100.0)
    assert (result["matchThreshold"], result["noMatchThreshold"]) == (0.40, 0.25)
    assert result["face1"]["dataUrl"].startswith("data:image/jpeg;base64,")

    (missing,) = run(
        {"op": "compare", "engine": "insightface", "image1": png(), "image2": png(), "name2": "selfie"},
        available=engines(insightface=FakeEngine()),
    )
    assert missing == {
        "ok": False,
        "error": "No face was found in the first image. Use a sharp, well-lit, front-facing picture.",
        "kind": "input",
    }


def test_compare_uses_the_engine_thresholds_and_warns_about_small_faces():
    small = Face(10, 10, 60.5, 60, 0.8, FACE.landmarks)
    engine = FakeEngine([small, FACE])
    engine.match_threshold, engine.no_match_threshold = 0.42, 0.28

    (body,) = run(
        {"op": "compare", "engine": "faceaisharp", "image1": png(), "image2": png(), "name1": "NID image"},
        available=engines(faceaisharp=engine),
    )

    result = body["result"]
    assert (result["matchThreshold"], result["noMatchThreshold"]) == (0.42, 0.28)
    assert result["warnings"][:2] == [
        "2 faces are in the NID image; the largest one was compared.",
        "The face in the NID image is only 61 px wide; the score may be unreliable.",
    ]


def test_ops_run_in_order_and_a_failure_does_not_stop_the_others():
    results = run(
        {"op": "detect", "engine": "yunet", "image": "not base64!"},
        {"op": "teleport"},
        "not an object",
        {"op": "passive", "engine": "minifasnet", "image": png()},
    )

    assert [r["ok"] for r in results] == [False, False, False, True]
    assert results[0] == {"ok": False, "error": "The image is not valid base64.", "kind": "input"}
    assert results[1]["error"] == "Unknown op. Use one of: detect, compare, passive, active."


def test_passive_liveness():
    (body,) = run({"op": "passive", "engine": "minifasnet", "image": png()})

    result = body["result"]
    assert result["live"] is True
    assert result["realProbability"] == 0.9123
    assert result["face"]["dataUrl"].startswith("data:image/jpeg;base64,")


def test_passive_needs_a_face():
    (body,) = run({"op": "passive", "image": png()}, available=engines(yunet=FakeEngine()))

    assert body == {"ok": False, "error": "No face was found in the picture.", "kind": "input"}


def test_crop_is_centred_and_stays_inside_the_picture():
    assert crop_box(1000, 1000, Face(450, 450, 100, 100, 1), 2.0) == (400, 400, 600, 600)
    assert crop_box(1000, 1000, Face(0, 0, 100, 100, 1), 2.0) == (0, 0, 200, 200)
    # Too large for the picture: the scale shrinks instead.
    left, top, right, bottom = crop_box(300, 200, Face(100, 50, 100, 100, 1), 4.0)
    assert (top, bottom) == (0, 199)
    assert 0 <= left < right <= 299


def frames(*values):
    return [Signals(1, yaw, blink) for yaw, blink in values]


def test_blink_needs_open_closed_open():
    open_eyes, closed = (0, 0.1), (0, 0.8)
    assert judge_step(BLINK, frames(open_eyes, open_eyes, closed, open_eyes, open_eyes)).passed
    assert not judge_step(BLINK, frames(open_eyes, open_eyes, open_eyes, closed, closed)).passed
    assert not judge_step(BLINK, frames(closed, closed, open_eyes, open_eyes, open_eyes)).passed


def test_turns_have_a_direction():
    left = frames((0, 0), (10, 0), (25, 0), (28, 0), (5, 0))
    assert judge_step(TURN_LEFT, left).passed
    assert not judge_step(TURN_RIGHT, left).passed
    assert judge_step(TURN_LEFT, left).best_frame == 3


def test_face_must_stay_visible_and_alone():
    straight = frames((0, 0), (1, 0), (2, 0), (0, 0), (0, 0))
    assert judge_step(STRAIGHT, straight).passed
    assert not judge_step(STRAIGHT, straight[:3] + [Signals(0), Signals(0)]).passed
    assert not judge_step(STRAIGHT, straight[:3] + [Signals(2), Signals(2)]).passed
    assert not judge_step(STRAIGHT, straight[:4]).passed
    assert judge_step(STRAIGHT, [Signals(0)] * 5).best_frame is None


def test_yaw_sign():
    angle = np.radians(25)
    matrix = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    assert round(yaw_degrees(matrix)) == 25


def active(steps, grays, engine="face-landmarker"):
    (result,) = run({"op": "active", "engine": engine, "frames": [png(64, 48, g) for g in grays], "steps": steps})
    return result


def test_active_liveness_judges_each_step_in_order():
    steps = [STRAIGHT] * 5 + [TURN_RIGHT] * 5 + [BLINK] * 5 + [TURN_LEFT] * 5
    grays = [10] * 5 + [40] * 5 + [10, 10, 20, 10, 10] + [30] * 5

    body = active(steps, grays)["result"]

    assert body["passed"] is True
    assert [s["id"] for s in body["steps"]] == [STRAIGHT, TURN_RIGHT, BLINK, TURN_LEFT]
    assert body["steps"][0]["dataUrl"].startswith("data:image/jpeg;base64,")


def test_active_liveness_fails_a_still_picture():
    steps = [step for step in (STRAIGHT, BLINK, TURN_LEFT, TURN_RIGHT) for _ in range(5)]

    body = active(steps, [10] * 20)["result"]

    assert body["passed"] is False
    assert [s["passed"] for s in body["steps"]] == [True, False, False, False]


def test_active_liveness_needs_every_step_and_a_label_per_frame():
    missing = active([STRAIGHT] * 5, [10] * 5)
    assert missing["kind"] == "input"
    assert missing["error"] == "Send frames for each of these steps: straight, blink, turn_left, turn_right."
    assert active([STRAIGHT], [10] * 2)["error"] == "Send one step name for each frame."
    assert active([STRAIGHT] * 201, [10] * 201)["error"] == "Send at most 200 frames."


def test_rejects_bad_images():
    for data, message in (
        (base64.b64encode(b"not an image").decode(), "image: The file is not a supported image."),
        ("", 'Send the image as base64 in "image".'),
    ):
        (result,) = run({"op": "detect", "engine": "yunet", "image": data})
        assert result == {"ok": False, "error": message, "kind": "input"}


def test_rejects_pictures_over_the_megapixel_limit(monkeypatch):
    monkeypatch.setattr(cli, "MAX_PIXELS", 100_000)

    (result,) = run({"op": "detect", "engine": "yunet", "image": png(400, 300)})

    assert result["error"] == "image: The image exceeds 0 megapixels."


@pytest.mark.parametrize(
    "request_body",
    [[], {"command": "fly"}, {"command": "run"}, {"command": "run", "ops": []}, {"command": "run", "ops": {}}],
)
def test_malformed_requests_are_refused(request_body):
    with pytest.raises(cli.RequestError):
        cli.handle(request_body, engines())


def test_health_reports_each_engine_without_loading_it():
    fakes = {}
    response = cli.handle({"command": "health"}, cli.Engines(create=lambda spec: fakes[spec.id]))

    assert [e["id"] for e in response["engines"]] == [
        "faceaisharp", "mediapipe", "yunet", "insightface", "minifasnet", "face-landmarker",
    ]
    faceaisharp = response["engines"][0]
    assert faceaisharp["capabilities"] == ["detect", "match", "active"]
    assert faceaisharp["runtime"].startswith("ONNX Runtime ")
    assert set(faceaisharp) == {"id", "name", "capabilities", "version", "model", "runtime", "available", "error"}


def test_health_explains_missing_model_files(monkeypatch, tmp_path):
    from app import model_files

    monkeypatch.setattr(model_files, "MODEL_DIR", tmp_path)

    response = cli.handle({"command": "health"})

    assert response["ok"] is False
    assert response["engines"][0]["error"] == (
        "Model files are missing: scrfd_2.5g_kps.onnx, arcfaceresnet100-11-int8.onnx, open_closed_eye.onnx. "
        "Run the download command."
    )


def worker(stdin: str, code: str | None = None):
    command = [sys.executable, "-m", "app.cli"] if code is None else [sys.executable, "-c", code]
    return subprocess.run(command, input=stdin, capture_output=True, text=True, cwd=SERVICE_DIR, timeout=120)


def test_health_command_is_fast_and_imports_no_engine_library():
    code = (
        "import sys, app.cli as c; c.handle({'command': 'health'}); "
        "print([m for m in ('mediapipe', 'torch', 'insightface', 'onnxruntime') if m in sys.modules])"
    )
    done = worker("", code)
    assert done.stdout.strip() == "[]", done.stderr


def test_exit_codes_and_only_json_on_stdout():
    ok = worker('{"command": "health"}')
    assert ok.returncode == 0
    assert "engines" in json.loads(ok.stdout)

    for body in ("not json", '{"command": "fly"}'):
        bad = worker(body)
        assert bad.returncode == 2
        assert set(json.loads(bad.stdout)) == {"error"}

    # Anything printed while working goes to stderr, even from C code writing to file descriptor 1.
    noisy = worker(
        "",
        "import os, sys, app.cli as c\n"
        "def handle(request):\n"
        "    print('python noise'); os.write(1, b'c noise\\n'); return {'answer': 1}\n"
        "c.handle = handle\n"
        "c.json.loads = lambda raw: {}\n"
        "sys.exit(c.main())",
    )
    assert noisy.returncode == 0
    assert noisy.stdout == '{"answer": 1}\n'
    assert "python noise" in noisy.stderr and "c noise" in noisy.stderr


def test_unexpected_failure_exits_with_1():
    done = worker(
        "",
        "import sys, app.cli as c\n"
        "c.handle = lambda request: 1 / 0\n"
        "sys.exit(c.main())",
    )
    assert done.returncode == 1
    assert json.loads(done.stdout) == {"error": "Unexpected error: division by zero"}
