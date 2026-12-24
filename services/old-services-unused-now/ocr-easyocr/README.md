# EasyOCR worker

Send an image, get text lines with positions and confidence, using
[EasyOCR](https://github.com/JaidedAI/EasyOCR), as a command-line worker. Same request and answer shape
as the other OCR workers.

## Requirements

- [uv](https://docs.astral.sh/uv/) (it installs the right Python if needed)
- About 3–4 GB of free memory for English + Bangla on large images

## Run

It is a command-line worker, not a server: it reads one JSON request on stdin, writes one JSON object on
stdout and exits. Logs go to stderr. The NID orchestrator (`services/nidverify`) starts it once per request,
so the models are loaded once per request and their memory is freed when the process exits.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches the models into models/
echo '{"command":"health"}' | .venv/bin/python -m app.cli
```

Tests: `uv run pytest` (they use a fake engine).

## Requests

Keys are camelCase. Images are base64 (any format Pillow reads: JPEG, PNG, WebP, BMP, TIFF), without a
`data:` prefix.

### `health`

Reports whether the model files for the configured languages are on disk (the detector, and the
recognizer for all languages together and for each alone); it loads nothing.

```json
{"command": "health"}
→ {"ok": true, "engine": {"name": "EasyOCR", "version": "1.7.2", "model": "...", "languages": ["bn", "en"], "device": "cpu"}, "error": null}
```

`ok` is false, with an `error` naming the missing files, when they are not downloaded.

### `download`

`{"command": "download"}` fetches the missing model files (needs internet access), then answers as `health`.

### `ocr`

```json
{"command": "ocr", "images": [{"id": "card", "data": "<base64>", "languages": "bn,en", "task": null, "psm": null}]}
→ {"engine": {...}, "loadMs": 1234,
   "results": [{"id": "card", "width": 1200, "height": 760,
                "lines": [{"text": "...", "confidence": 91.5, "left": 10, "top": 12, "width": 300, "height": 30}],
                "elapsedMs": 900, "warnings": []}],
   "memory": {"processPeakMb": 3100.5, "workersPeakMb": null, "gpuPeakMb": null}}
```

`languages` is a subset of the configured languages, e.g. `bn,en` (the default, also when null) or `en`.
One reader per language set is loaded before any image is read (`loadMs`), then every image is read in
order (`elapsedMs` each). `task` and `psm` are accepted and ignored. EasyOCR's word boxes are merged into
lines; `confidence` is 0–100. `memory` is the peak for the whole run. It fails (exit 1) without loading
anything if a needed model file is missing.

### Errors and exit codes

`0` success. `2` bad input (bad JSON, unknown command, bad base64, not an image, over 15 MB or 50
megapixels, unsupported language), with `{"error": "..."}` on stdout; images are checked before the
models are loaded. `1` any other failure, also with `{"error": "..."}`.

## Settings (environment variables)

| Variable | Default |
| --- | --- |
| `EASYOCR_LANGUAGES` | `bn,en` (the languages the worker offers) |
| `EASYOCR_GPU` | `false` |
| `EASYOCR_MODEL_DIR` | `models/` in this folder |
| `MAX_UPLOAD_MB` / `MAX_MEGAPIXELS` | `15` / `50` |

On Linux, PyPI's PyTorch includes GPU libraries and is much larger; use the CPU wheel index if you do
not need them.
