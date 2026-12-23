# Engines and the NID package

Nothing here listens on a port. The NID API runs the package `nidverify` as a command for each request, and
`nidverify` starts each engine as a short-lived worker process in that engine's own environment. The engines'
dependencies conflict (different torch and transformers versions), so each folder is its own uv project with its own
`.venv`. Design: [docs/superpowers/specs/2026-12-20-python-cli-design.md](../docs/superpowers/specs/2026-12-20-python-cli-design.md).

| Folder | What it does | Stack |
| --- | --- | --- |
| [nidverify](nidverify) | The package the API runs: model selection, face location, image quality, OCR, field parsing, best results, verification | Python, numpy, Pillow |
| [ocr-tesseract](ocr-tesseract/README.md) | Language data for Tesseract, which `nidverify` runs itself | Tesseract 5 |
| [ocr-jonaki](ocr-jonaki/README.md) | OCR worker, line detector and Bangla line recognizer (the default) | PaddleOCR |
| [ocr-orus](ocr-orus/README.md) | OCR worker, line detector and Bangla and English line recognizer (the default) | ONNX Runtime |
| [ocr-easyocr](ocr-easyocr/README.md) | OCR worker | EasyOCR |
| [ocr-paddleocr-vl](ocr-paddleocr-vl/README.md) | OCR worker, vision-language model | transformers |
| [ocr-glm](ocr-glm/README.md) | OCR worker, vision-language model | transformers |
| [ocr-qwen3vl](ocr-qwen3vl/README.md) | OCR worker, vision-language model (Qwen3-VL-2B) | transformers |
| [ocr-mineru](ocr-mineru/README.md) | OCR worker, document parser | MinerU |
| [ocr-chandra](ocr-chandra/README.md) | OCR worker, vision-language model | chandra-ocr |
| [face-engines](face-engines/README.md) | Face detection, comparison and liveness worker | FaceAiSharp's ONNX models, MediaPipe, YuNet, InsightFace, MiniFASNet |
| [image-quality](image-quality/README.md) | Image quality check and upscaling worker | OpenCV dnn_superres |

## The package

```bash
cd services/nidverify
uv sync
.venv/bin/python -m nidverify ocr --engines tesseract,mineru --front card.jpg --back back.jpg
.venv/bin/python -m nidverify face --detectors faceaisharp,yunet --matchers insightface --passive minifasnet \
    --id-image card.jpg --selfie me.jpg
.venv/bin/python -m nidverify health --engines tesseract,mineru --detectors faceaisharp
echo '{"frames": [...], "steps": [...]}' | .venv/bin/python -m nidverify liveness --checkers faceaisharp
```

Without file options, `ocr` and `face` read a JSON request on stdin (images in base64): `{"front", "back",
"expected"}` and `{"idImage", "selfie", "samePerson"}`. The answer is one JSON object on stdout; logs go to stderr.
Exit code 2 means bad input, 1 a failure; both answer `{"error": "..."}`.

| Module | Step |
| --- | --- |
| `config.py` | Model selection: the engine catalog, the passes each engine reads, and whether this computer can run it |
| `workers.py` | Starts an engine worker and exchanges JSON with it |
| `inputs.py` | Decodes and checks images |
| `ocr_pipeline.py` | The OCR command: faces, sides, quality, each engine, best results |
| `imaging.py`, `portrait.py`, `card_splitter.py` | Image preparation, photo and signature, both sides in one image |
| `nid_parser.py` | NID fields and the back's address |
| `best_picker.py`, `verification.py` | Best reading per field, chosen values, ranks and verification checks |
| `face_checks.py` | The face and liveness commands |
| `tesseract.py` | Tesseract, through the `tesseract` command |
| `health.py` | The health command |

Settings (environment variables, also passed on from the API's `.env`): `NIDVERIFY_ENGINES_DIR` (default: this
folder), `NIDVERIFY_WORKER_TIMEOUT` (900 s), `NIDVERIFY_MACHINE_MEMORY_GB`, `NIDVERIFY_LOG_LEVEL`,
`NIDVERIFY_MAX_FILE_MB` (15), `NIDVERIFY_MAX_MEGAPIXELS` (50), `TESSERACT_PATH`, `TESSERACT_TESSDATA_DIR`.

## Which engines are installed

`services/.env` (copied from [.env.example](.env.example)) lists the OCR engines that `scripts/dev.sh`,
`scripts/install-local.sh` and `scripts/install-vps.sh` install, with `OCR_ENGINES=jonaki,orus`. They always
install `nidverify`, `face-engines` and `image-quality`. The scripts read it through `scripts/lib/engines.sh`.
The package itself does not read this file: at run time the API's `.env` chooses the models.

## Workers

Each worker runs as `.venv/bin/python -m app.cli` from its folder, reads one JSON request on stdin and writes one
JSON object on stdout. Every worker answers `{"command": "health"}` without loading a model, and
`{"command": "download"}` fetches its model files. See each folder's README for its other commands.

A worker loads its model, does the whole request (every pass, both sides) and exits, which frees the memory. Large
models therefore load on every request; the answers report `loadMs` apart from reading time.

Images stay in memory and in pipes between these processes; nothing writes them to disk.
