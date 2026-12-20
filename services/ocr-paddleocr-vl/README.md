# PaddleOCR-VL worker

Send an image, get its text, using the
[PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) vision-language model through
Hugging Face `transformers`, as a command-line worker. Same request and answer shape as the other OCR
workers. Runs locally.

## Requirements

- [uv](https://docs.astral.sh/uv/) (it installs the right Python if needed)
- Runs on the CPU by default (about 20 to 40 s a card on a 10-core CPU). A GPU is only used if you set
  `PADDLEOCR_VL_DEVICE`; the NID app skips the engine then, as it runs every model on the CPU
- About 2 GB of disk for the model and about 5 GB of free memory on a CPU (float32)

## Run

It is a command-line worker, not a server: it reads one JSON request on stdin, writes one JSON object on
stdout and exits. Logs go to stderr. The NID orchestrator (`services/nidverify`) starts it once per request,
so the model is loaded once per request and its memory is freed when the process exits.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches the model into models/ (about 2 GB)
echo '{"command":"health"}' | .venv/bin/python -m app.cli
```

After the download no internet is needed. Tests: `uv run pytest` (they use a fake engine).

Tested on a CPU and on an Apple GPU. The NVIDIA path is untested.

## Requests

Keys are camelCase. Images are base64 (any format Pillow reads: JPEG, PNG, WebP, BMP, TIFF), without a
`data:` prefix.

### `health`

Reports whether the model files are on disk; it does not load the model, so it takes a second or two.

```json
{"command": "health"}
→ {"ok": true, "engine": {"name": "PaddleOCR-VL", "version": "1.6", "model": "...", "languages": ["multilingual"], "device": "cpu"}, "error": null}
```

`ok` is false, with an `error`, when the model is not downloaded.

### `download`

`{"command": "download"}` fetches any missing model files, then answers as `health`.

### `ocr`

```json
{"command": "ocr", "images": [{"id": "card", "data": "<base64>", "languages": "bn,en", "task": "ocr", "psm": null}]}
→ {"engine": {...}, "loadMs": 1234,
   "results": [{"id": "card", "width": 1200, "height": 760,
                "lines": [{"text": "...", "confidence": 97.1, "left": 0, "top": 0, "width": 0, "height": 0}],
                "elapsedMs": 30000, "warnings": []}],
   "memory": {"processPeakMb": 5100.5, "workersPeakMb": null, "gpuPeakMb": null}}
```

The model is loaded once (`loadMs`), then every image is read in order (`elapsedMs` each). `task` is `ocr`
(default, also when null): text only, or `spotting`: text with positions, much slower. `languages` and
`psm` are accepted and ignored. A warning is added when the output was cut off at the token limit.
`memory` is the peak for the whole run. It fails (exit 1) without loading anything if the model is not
downloaded.

### Errors and exit codes

`0` success. `2` bad input (bad JSON, unknown command, bad base64, not an image, over 15 MB or 50
megapixels, unknown task), with `{"error": "..."}` on stdout; images are checked before the model is
loaded. `1` any other failure, also with `{"error": "..."}`.

## Things to know

- **No positions for `ocr`:** `left`, `top`, `width` and `height` are all 0.
- **Confidence** is the mean probability of the model's tokens on that line, from 0 to 100. It is not a
  measure of correctness: a generative model can write fluent text that is not in the image.
- **Languages** are detected by the model; there is no language option.
- **Orientation:** rotate sideways images first. In testing a rotated card was read with mixed scripts.
- The model card describes the `transformers` route as supporting element-level recognition and
  spotting; PaddleOCR's own pipeline is the route for whole-page layout parsing.
- **It can silently skip text.** On whole ID cards at some sizes it returned the header and footer but
  none of the fields; cropping to the text block fixed it. Crop to the region you care about, and do not
  assume that a missing line is absent from the image.
- In testing, `spotting` missed lines that `ocr` read on some images.

## Settings (environment variables)

| Variable | Default |
| --- | --- |
| `PADDLEOCR_VL_DEVICE` | `cpu` (or `auto`: `cuda`, else `mps`, else `cpu`) |
| `PADDLEOCR_VL_MODEL` / `PADDLEOCR_VL_REVISION` | `PaddlePaddle/PaddleOCR-VL-1.6`, pinned commit |
| `PADDLEOCR_VL_MODEL_DIR` | `models/` in this folder |
| `PADDLEOCR_VL_MAX_TOKENS` | `1024` |
| `MAX_UPLOAD_MB` / `MAX_MEGAPIXELS` | `15` / `50` |

The model is Apache 2.0 licensed. Its custom code files are downloaded but never executed
(`trust_remote_code=False`).
