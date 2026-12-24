import os
import sys

from nidverify import config, workers


def test_an_engine_worker_gets_its_own_environment(tmp_path, monkeypatch):
    """qwen3-vl and qwen3-vl-4b share a worker folder; only QWEN3VL_MODEL tells the worker which model to run."""
    folder = tmp_path / "ocr-fake"
    (folder / "app").mkdir(parents=True)
    (folder / "app" / "__init__.py").write_text("")
    (folder / "app" / "cli.py").write_text(
        "import json, os\nprint(json.dumps({'model': os.environ.get('QWEN3VL_MODEL')}))\n"
    )
    (folder / ".venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, folder / ".venv" / "bin" / "python")
    monkeypatch.setattr(config, "ENGINES_DIR", tmp_path)
    monkeypatch.setattr(workers, "ENGINES_DIR", tmp_path)
    monkeypatch.setenv("QWEN3VL_MODEL", "from-the-api-environment")

    engine = config.OCR_ENGINES["qwen3-vl-4b"]
    answer = workers.call("ocr-fake", {"command": "health"}, engine.name, env=engine.worker_env)
    assert answer == {"model": "Qwen/Qwen3-VL-4B-Instruct"}
    assert workers.call("ocr-fake", {"command": "health"}, "plain") == {"model": "from-the-api-environment"}


def test_engines_sharing_a_worker_folder_run_different_models():
    by_folder: dict[str, list[config.OcrEngine]] = {}
    for engine in config.OCR_ENGINES.values():
        if engine.folder is not None:
            by_folder.setdefault(engine.folder, []).append(engine)
    for engines in by_folder.values():
        if len(engines) > 1:
            assert len({e.worker_env for e in engines}) == len(engines)
            assert all(e.worker_env for e in engines)


# A worker that answers with its process id and its model, one-off or kept warm (--serve), like the real ones.
FAKE_WORKER = """
import json, os, socket, sys
def answer(request):
    return {"pid": os.getpid(), "model": os.environ.get("QWEN3VL_MODEL"), "command": request.get("command")}
if "--serve" in sys.argv:
    path = sys.argv[sys.argv.index("--serve") + 1]
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(8)
    listener.settimeout(float(sys.argv[sys.argv.index("--idle") + 1]))
    while True:
        try:
            connection, _ = listener.accept()
        except TimeoutError:
            os.unlink(path)
            sys.exit(0)
        with connection:
            data = b""
            while chunk := connection.recv(65536):
                data += chunk
            request = json.loads(data)
            if request.get("break"):
                continue
            connection.sendall(json.dumps({"code": 0, "answer": answer(request)}).encode())
else:
    print(json.dumps(answer(json.loads(sys.stdin.read()))))
"""


def fake_worker(tmp_path, monkeypatch):
    import tempfile
    from pathlib import Path

    folder = tmp_path / "ocr-fake"
    (folder / "app").mkdir(parents=True)
    (folder / "app" / "__init__.py").write_text("")
    (folder / "app" / "cli.py").write_text(FAKE_WORKER)
    (folder / ".venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, folder / ".venv" / "bin" / "python")
    monkeypatch.setattr(config, "ENGINES_DIR", tmp_path)
    monkeypatch.setattr(workers, "ENGINES_DIR", tmp_path)
    monkeypatch.setattr(workers, "WARM", True)
    monkeypatch.setattr(workers, "IDLE_SECONDS", 20.0)
    # A short, private folder of its own: the socket path must stay under 104 bytes.
    place = Path(tempfile.mkdtemp(dir="/tmp")) / f"nidverify-warm-{os.getuid()}"
    place.mkdir(mode=0o700)
    monkeypatch.setattr(workers, "_warm_dir", lambda: place)
    return place


def stop_all(place):
    import shutil
    import signal

    for pid_file in place.glob("*.pid"):
        try:
            os.kill(int(pid_file.read_text()), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    shutil.rmtree(place.parent, ignore_errors=True)


def test_a_warm_worker_answers_every_request_from_one_process(tmp_path, monkeypatch):
    place = fake_worker(tmp_path, monkeypatch)
    try:
        first = workers.call("ocr-fake", {"command": "ocr"}, "Fake", warm="QWEN3VL_")
        second = workers.call("ocr-fake", {"command": "ocr"}, "Fake", warm="QWEN3VL_")

        assert first["pid"] == second["pid"]
        assert first["pid"] != os.getpid()
        # Health checks and engines without the setting still get a one-off worker.
        assert workers.call("ocr-fake", {"command": "health"}, "Fake", warm="QWEN3VL_")["pid"] != first["pid"]
        assert workers.call("ocr-fake", {"command": "ocr"}, "Fake")["pid"] != first["pid"]
    finally:
        stop_all(place)


def test_other_settings_replace_the_warm_worker(tmp_path, monkeypatch):
    import time

    place = fake_worker(tmp_path, monkeypatch)
    try:
        small = workers.call("ocr-fake", {"command": "ocr"}, "Fake", env=(("QWEN3VL_MODEL", "2B"),), warm="QWEN3VL_")
        large = workers.call("ocr-fake", {"command": "ocr"}, "Fake", env=(("QWEN3VL_MODEL", "4B"),), warm="QWEN3VL_")

        assert (small["model"], large["model"]) == ("2B", "4B")
        assert small["pid"] != large["pid"]
        for _ in range(50):  # the old worker was told to stop: only one model is held at a time
            # It is this test's child, so once stopped it stays a zombie until reaped here.
            if os.waitpid(small["pid"], os.WNOHANG)[0] == small["pid"]:
                break
            time.sleep(0.1)
        else:
            raise AssertionError("the 2B worker is still running")
    finally:
        stop_all(place)


def test_a_warm_worker_that_breaks_falls_back_to_a_one_off_worker(tmp_path, monkeypatch):
    place = fake_worker(tmp_path, monkeypatch)
    try:
        warm = workers.call("ocr-fake", {"command": "ocr"}, "Fake", warm="QWEN3VL_")
        answer = workers.call("ocr-fake", {"command": "ocr", "break": True}, "Fake", warm="QWEN3VL_")

        assert answer["pid"] != warm["pid"]
        assert answer["command"] == "ocr"
    finally:
        stop_all(place)


def test_warm_workers_can_be_turned_off(tmp_path, monkeypatch):
    place = fake_worker(tmp_path, monkeypatch)
    monkeypatch.setattr(workers, "WARM", False)

    try:
        first = workers.call("ocr-fake", {"command": "ocr"}, "Fake", warm="QWEN3VL_")
        second = workers.call("ocr-fake", {"command": "ocr"}, "Fake", warm="QWEN3VL_")

        assert first["pid"] != second["pid"]
        assert not list(place.glob("*.pid"))
    finally:
        stop_all(place)


def test_the_qwen_engines_are_kept_warm():
    assert config.OCR_ENGINES["qwen3-vl-4b"].warm == "QWEN3VL_"
    assert config.OCR_ENGINES["qwen3-vl"].warm == "QWEN3VL_"


def test_the_mlx_engine_is_skipped_off_apple_silicon(monkeypatch):
    import platform

    engine = config.OCR_ENGINES["qwen3-vl-4b-mlx"]
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert config.ocr_skip_reason(engine) == "Qwen3-VL-4B MLX runs only on an Apple Silicon Mac (MLX)."
    assert engine.warm == "QWEN3VL_"
