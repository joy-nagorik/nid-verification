# Jonaki 3 OCR worker

Reads the text of an image on the CPU with two small PaddleOCR models: the
[PP-OCRv6 medium line detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det) finds the text lines, and
[Jonaki 3](https://huggingface.co/islamsidratul/jonaki-bangla-ocr-v3), a Bangla text-line recognizer (3.1M parameters,
12 MB) that also reads Latin letters and digits, reads them. Same request and answer shape as the other OCR workers.

It needs about 1.6 GB of memory while reading (measured on a 768 × 1024 card), so it suits a small server.

## Before you install: access and licence

- **Gated model.** Jonaki 3 is gated on Hugging Face: log in, ask for access on
  [its page](https://huggingface.co/islamsidratul/jonaki-bangla-ocr-v3), and wait for the author to approve it. The
  `download` command then needs a token of that account: `hf auth login` once, or `HF_TOKEN=hf_...` in the
  environment (`sudo HF_TOKEN=hf_... bash scripts/install-vps.sh` on a server). Reading never needs the token.
- **Licence.** The Jonaki 3 weights are CC BY-NC 4.0: non-commercial use with attribution; commercial use needs a
  licence from the author (see the model page). The detector is Apache 2.0.
- **What it was trained on.** Printed Bangla books; English-only lines were not evaluated by its author, and it
  does not read handwriting. Test it on your own cards.

## Run

It is a command-line worker, not a server: one JSON request on stdin, one JSON object on stdout, logs on stderr.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches both models into models/ (about 30 MB)
echo '{"command":"health"}' | .venv/bin/python -m app.cli
```

After the download no internet is needed. Tests: `uv run pytest` (they use a fake engine).

PaddlePaddle has no Linux arm64 build on PyPI, so `pyproject.toml` takes it from PaddlePaddle's own index on Linux
(3.4.0) and from PyPI on macOS (3.3.1). `scripts/install-vps.sh` installs it from that index.

## Requests

| Command | Request | Answer |
| --- | --- | --- |
| `health` | `{"command": "health"}` | `{"ok", "engine": {"name", "version", "model", "languages", "device"}, "error"}` |
| `download` | `{"command": "download"}` | as `health`, after fetching any missing model files |
| `ocr` | `{"command": "ocr", "images": [{"id", "data", ...}]}` | `{"engine", "loadMs", "results": [{"id", "width", "height", "lines", "elapsedMs", "warnings"}], "memory"}` |

Each line has `text`, `confidence` (0 to 100, the recognizer's score) and its box in pixels (`left`, `top`, `width`,
`height`). Lines come in rows from top to bottom, each left to right. `languages`, `task` and `psm` are accepted and
ignored. The honorific ﷺ, which Jonaki 3 can print by mistake, is removed.

Exit codes: `0` success; `2` bad input, checked before the models are loaded; `1` any other failure (also when the
models are not downloaded). Both failures answer `{"error": "..."}`.

## Settings (environment variables)

| Variable | Default |
| --- | --- |
| `JONAKI_MODEL` / `JONAKI_REVISION` | `islamsidratul/jonaki-bangla-ocr-v3` / a pinned commit |
| `JONAKI_DETECTOR` / `JONAKI_DETECTOR_REVISION` | `PaddlePaddle/PP-OCRv6_medium_det` / a pinned commit |
| `JONAKI_MODEL_DIR` | `models/` in this folder |
| `JONAKI_DETECTOR_SIDE` | `1280`: the longest side, in pixels, the detector reads at |
| `JONAKI_MKLDNN` | `false`: oneDNN (x86 only); the model card says the detector fails with it under PaddlePaddle 3.3 |
| `MAX_UPLOAD_MB` / `MAX_MEGAPIXELS` | `15` / `50` |
