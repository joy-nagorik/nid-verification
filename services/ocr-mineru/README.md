# MinerU OCR worker

Reads the text of an image with the [MinerU](https://github.com/opendatalab/MinerU) document parser, locally
and on the CPU only by default. The `standard` tier reads with MinerU2.5 (a 1.2B language model that reads
Bangla) and scores a line only where MinerU's OCR model read the same text; `basic` uses the OCR model alone,
which cannot read Bangla. Same request and answer shape as the other OCR workers.

## Run

It is a command-line worker, not a server: it reads one JSON request on stdin, writes one JSON object on
stdout and exits. Logs go to stderr. The NID orchestrator (`services/nidverify`) starts it once per request,
so the model is loaded once per request and its memory is freed when the process exits.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches the model into models/ (about 2.8 GB for `standard`)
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
peak for the whole run. `languages`, `task` and `psm` are accepted and ignored. Loading includes reading a small warm-up
page, since MinerU creates its models when first used. Lines carry the box of their layout block.
`confidence` is null where the OCR model read something else (as with Bangla), unless `MINERU_LM_WEIGHTS` is set. It fails (exit 1) without loading anything if the model is not downloaded.

Exit codes: `0` success; `2` bad input (bad JSON, unknown command, bad base64, not an image, over 15 MB or
50 megapixels BADnull), with `{"error": "..."}` on stdout, checked before the model is loaded; `1` any other
failure, also with `{"error": "..."}`.

## Settings (environment variables)

| Variable | Default |
| --- | --- |
| `MINERU_TIER` | `standard` (`basic`, `standard` or `advanced`) |
| `MINERU_DEVICE` | `cpu` (or `auto`: lets MinerU use a GPU) |
| `MINERU_LM_WEIGHTS` | unset. A folder with the language model's original weights ([opendatalab/MinerU2.5-Pro-2605-1.2B](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B), 2.3 GB; `download` fetches them). Set, the model runs through transformers instead of llama.cpp and every line it reads, Bangla included, is scored by the mean probability of its tokens, as in the Qwen3-VL worker. On an Apple GPU: about 3.5 GB and 3 s a card |
| `MINERU_MODEL_BASE_DIR` | `models/` in this folder |
| `MINERU_HOME` / `MINERU_MODEL_SOURCE` | `models/home` / `huggingface` |
| `MAX_UPLOAD_MB` / `MAX_MEGAPIXELS` | `15` / `50` |
