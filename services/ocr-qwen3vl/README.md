# Qwen3-VL worker

Reads the text of an image with the [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
vision-language model through Hugging Face `transformers`, locally on the CPU. Same request and answer shape as the
other OCR workers. The model is Apache-2.0 licensed and needs no account.

## Run

It is a command-line worker, not a server: it reads one JSON request on stdin, writes one JSON object on
stdout and exits. Logs go to stderr. The NID orchestrator (`services/nidverify`) starts it once per request,
so the model is loaded once per request and its memory is freed when the process exits.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches the model into models/ (about 4.3 GB)
echo '{"command":"health"}' | .venv/bin/python -m app.cli
```

After the download no internet is needed. Tests: `uv run pytest` (they use a fake engine).

It runs in bfloat16 by default, which needs about 4.5 GB of memory for the weights; float32 needs about 9 GB.

## Requests

Keys are camelCase. Images are base64 (any format Pillow reads), without a `data:` prefix.

| Command | Request | Answer |
| --- | --- | --- |
| `health` | `{"command": "health"}` | `{"ok", "engine": {"name", "version", "model", "languages", "device"}, "error"}` |
| `download` | `{"command": "download"}` | as `health`, after fetching any missing model files |
| `ocr` | `{"command": "ocr", "images": [{"id", "data", "languages", "task", "psm"}]}` | see below |

`health` only checks that the model files are on disk; it never loads the model. `ok` is false, with an
`error`, when they are missing.

```json
{"command": "ocr", "images": [{"id": "card", "data": "<base64>", "languages": "bn,en", "task": "ocr", "psm": null}]}
→ {"engine": {...}, "loadMs": 1234,
   "results": [{"id": "card", "width": 1200, "height": 760,
                "lines": [{"text": "...", "confidence": 97.1, "left": 0, "top": 0, "width": 0, "height": 0}],
                "elapsedMs": 900, "warnings": []}],
   "memory": {"processPeakMb": 3100.5, "workersPeakMb": null, "gpuPeakMb": null}}
```

The model is loaded once (`loadMs`), then every image is read in order (`elapsedMs` each). `memory` is the
peak for the whole run. `task` is `ocr` (default, also when null), `table` or `formula`; each is a plain
instruction to the model (`PROMPTS` in `app/engine.py`). `languages` and `psm` are accepted and ignored; the model
reads the script by itself. There are no positions (all 0), and `confidence` is the mean token probability of the
line. A warning is added when the output was cut off at the token limit. It fails (exit 1) without loading
anything if the model is not downloaded.

Like the other vision-language models, it can write plausible text that is not on the image.

Exit codes: `0` success; `2` bad input (bad JSON, unknown command, bad base64, not an image, over 15 MB or
50 megapixels, unknown task), with `{"error": "..."}` on stdout, checked before the model is loaded; `1` any other
failure, also with `{"error": "..."}`.

## Settings (environment variables)

| Variable | Default |
| --- | --- |
| `QWEN3VL_DEVICE` | `cpu` (or `auto`: `cuda`, else `mps`, else `cpu`) |
| `QWEN3VL_DTYPE` | `bfloat16` (or `float32`, `float16`) |
| `QWEN3VL_MODEL` / `QWEN3VL_REVISION` | `Qwen/Qwen3-VL-2B-Instruct`, pinned commit |
| `QWEN3VL_MODEL_DIR` | `models/` in this folder |
| `QWEN3VL_MAX_TOKENS` | `1024` |
| `MAX_UPLOAD_MB` / `MAX_MEGAPIXELS` | `15` / `50` |
