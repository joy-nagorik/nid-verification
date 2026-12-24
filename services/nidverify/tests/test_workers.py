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
