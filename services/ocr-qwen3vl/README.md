# Qwen3-VL worker

Reads the text of an image with the [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
or [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) vision-language model through Hugging
Face `transformers`, locally on the CPU. Same request and answer shape as the other OCR workers. Both models are
Apache-2.0 licensed and need no account.

One worker serves two engines of the NID orchestrator: `qwen3-vl` runs 2B and `qwen3-vl-4b` runs 4B. The
orchestrator chooses by setting `QWEN3VL_MODEL` for the worker; without it the worker runs 2B.

## Run

It is a command-line worker: it reads one JSON request on stdin, writes one JSON object on stdout and exits.
Logs go to stderr.

It can also be kept warm: `.venv/bin/python -m app.cli --serve SOCKET [--idle SECONDS]` loads the model once and
answers requests on a Unix socket (only this user can open it). Each connection sends one request, closes its writing
side and gets back `{"code": exit code, "answer": answer}`. It exits after `--idle` seconds (default 600) without a
request, which frees the model's memory. The NID orchestrator (`services/nidverify`, `workers.py`) starts it on the
first OCR request and reuses it, so later requests do not wait about 8 s for the model to load. It keeps one warm
worker per folder, started again when the model, a `QWEN3VL_` setting or this worker's code changes. Set
`NIDVERIFY_WARM_WORKERS=0` for one process per request, and `NIDVERIFY_WARM_IDLE_MINUTES` (default 10) for the idle
time.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches 2B into models/ (about 4.3 GB)
echo '{"command":"download"}' | QWEN3VL_MODEL=Qwen/Qwen3-VL-4B-Instruct .venv/bin/python -m app.cli   # 4B (8.9 GB)
echo '{"command":"health"}' | .venv/bin/python -m app.cli
```

After the download no internet is needed. Tests: `uv run pytest` (they use a fake engine).

It runs in bfloat16 by default. The weights need about 4.5 GB of memory for 2B and 9 GB for 4B; float32 doubles that.

On an Apple Silicon Mac the 4B model can also run on MLX from 8-bit weights (`app/engine_mlx.py`, with `mlx-vlm`):
about 5 GB, and faster. It is chosen by the model name: `QWEN3VL_MODEL=mlx-community/Qwen3-VL-4B-Instruct-8bit`
(5.1 GB to download, pinned like the others). The orchestrator offers it as the engine `qwen3-vl-4b-mlx`. `mlx-vlm` is
installed only on Apple Silicon; elsewhere that engine is skipped. Its images are read one at a time, as mlx-vlm
batches only images of the same size.

```bash
echo '{"command":"download"}' | QWEN3VL_MODEL=mlx-community/Qwen3-VL-4B-Instruct-8bit .venv/bin/python -m app.cli
```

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

The model is loaded once (`loadMs`), then every image is read (`elapsedMs` each); the answers are in the order
of the request. `memory` is the peak for the whole run. `task` is `ocr` (default, also when null), `table`,
`formula`, `nid-front` or `nid-back`; each is a plain instruction to the model (`PROMPTS` in `app/engine.py`).

The two NID tasks ask only for the fields of a Bangladesh national ID card, as `Label: value` lines with the
card's own labels (`নাম:`, `Name:`, `পিতা:`, `মাতা:`, `Date of Birth:`, `ID NO:`; `ঠিকানা:` for the back), which
is what the NID parser reads. That is about 110 tokens instead of the 500 of a whole card, and writing tokens is
where the time goes (about 87 ms each for the 4B model on an Apple M4). Their answers are limited to 256 tokens,
and their images are generated together, up to `QWEN3VL_BATCH` (default 4) at a time: a step costs about the same
for several rows as for one, so a batch takes as long as its longest answer. An image of a batch reports an equal
share of the batch's time as its `elapsedMs`. A picture larger than about 1600 × 1024 px is made smaller for these
tasks. `languages` and `psm` are accepted and ignored; the model
reads the script by itself. There are no positions (all 0), and `confidence` is the mean token probability of the
line. A warning is added when the output was cut off at the token limit. It fails (exit 1) without loading
anything if the model is not downloaded.

Like the other vision-language models, it can write plausible text that is not on the image.

As for the other engines, the NID orchestrator enlarges a card narrower than 1000 px with `IMAGE_UPSCALER` (fsrcnn by
default) before this worker reads it at 1200 px wide. Measured with FSRCNN on six small cards, the 4B model read 5
fields wrong on one card instead of 3 without it; set `IMAGE_UPSCALER=lanczos` (plain resizing) or `off` to
compare. For the 4B
model the orchestrator also sends the column of fields beside the portrait, cut from the card at its full size and
enlarged (the `fields` variant): the letters are larger there, and on 19 test cards that view had 42 of 50 Bangla
names right against 35 for the whole card.

Exit codes: `0` success; `2` bad input (bad JSON, unknown command, bad base64, not an image, over 15 MB or
50 megapixels, unknown task), with `{"error": "..."}` on stdout, checked before the model is loaded; `1` any other
failure, also with `{"error": "..."}`.

## Settings (environment variables)

| Variable | Default |
| --- | --- |
| `QWEN3VL_DEVICE` | `cpu` (or `auto`: `cuda`, else `mps`, else `cpu`) |
| `QWEN3VL_DTYPE` | `bfloat16` (or `float32`, `float16`) |
| `QWEN3VL_MODEL` | `Qwen/Qwen3-VL-2B-Instruct` (or `Qwen/Qwen3-VL-4B-Instruct`, or `mlx-community/Qwen3-VL-4B-Instruct-8bit` for MLX) |
| `QWEN3VL_REVISION` | the pinned commit of the chosen model (`REVISIONS` in `app/cli.py`); needed for any other model |
| `QWEN3VL_MODEL_DIR` | `models/` in this folder |
| `QWEN3VL_MAX_TOKENS` | `1024` |
| `QWEN3VL_BATCH` | `4`: the images of the NID tasks generated together; `1` reads them one at a time |
| `MAX_UPLOAD_MB` / `MAX_MEGAPIXELS` | `15` / `50` |
