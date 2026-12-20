# Chandra OCR worker

Reads the text of an image with the [Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2)
vision-language model: through the chandra library on the CPU (`hf`, default), or through MLX on an Apple
GPU (`mlx`, an 8-bit conversion). Same request and answer shape as the other OCR workers. It needs a lot of
memory: the `hf` model is about 10 GB on disk.

## Run

It is a command-line worker, not a server: it reads one JSON request on stdin, writes one JSON object on
stdout and exits. Logs go to stderr. The NID orchestrator (`services/nidverify`) starts it once per request,
so the model is loaded once per request and its memory is freed when the process exits.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches the model into models/ (the `hf` or `mlx` model, whichever `CHANDRA_BACKEND` selects)
echo '{"command":"health"}' | .venv/bin/python -m app.cli
```

After the download no internet is needed. Tests: `uv run pytest` (they use a fake engine).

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
{"command": "ocr", "images": [{"id": "card", "data": "<base64>", "languages": "bn,en", "task": null, "psm": null}]}
→ {"engine": {...}, "loadMs": 1234,
   "results": [{"id": "card", "width": 1200, "height": 760,
                "lines": [{"text": "...", "confidence": null, "left": 0, "top": 0, "width": 0, "height": 0}],
                "elapsedMs": 900, "warnings": []}],
   "memory": {"processPeakMb": 3100.5, "workersPeakMb": null, "gpuPeakMb": null}}
```

The model is loaded once (`loadMs`), then every image is read in order (`elapsedMs` each). `memory` is the
peak for the whole run. `languages`, `task` and `psm` are accepted and ignored. Lines carry the box of their layout block.
`confidence` is the mean token probability with `mlx`, and null with `hf` (the library does not report
it). A warning is added when the output was cut off at the token limit. It fails (exit 1) without loading anything if the model is not downloaded.

Exit codes: `0` success; `2` bad input (bad JSON, unknown command, bad base64, not an image, over 15 MB or
50 megapixels BADnull), with `{"error": "..."}` on stdout, checked before the model is loaded; `1` any other
failure, also with `{"error": "..."}`.

## Settings (environment variables)

| Variable | Default |
| --- | --- |
| `CHANDRA_BACKEND` | `hf` (`auto` = `hf`, or `mlx`) |
| `CHANDRA_MODEL` / `CHANDRA_REVISION` | per backend, pinned commit |
| `CHANDRA_MODEL_DIR` | `models/` in this folder |
| `CHANDRA_MAX_TOKENS` | `2048` |
| `MAX_UPLOAD_MB` / `MAX_MEGAPIXELS` | `15` / `50` |
