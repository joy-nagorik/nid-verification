# Orus OCR worker

Reads the text of an image on the CPU with [Orus-OCR 0.1](https://huggingface.co/mhabrar/Orus-OCR-V0): Indra OCR's
line detector finds the text lines, and one small recognizer (1.06M parameters, ONNX Runtime) reads Bangla, English and
mixed lines. Same request and answer shape as the other OCR workers.

It needs about 420 MB of memory while reading and reads a card in about 0.1 s (measured on a 768 × 1024 card).

## Before you install

- **Version.** The newer Orus-OCR 1.0 is not used: its weights on Hugging Face are not public. Orus-OCR 0.1 is.
- **Code from the model repository.** Orus is not a pip package: its Hugging Face repository holds the code
  (`orus/*.py`) next to the weights. `download` fetches both at a pinned commit, and the worker imports that code.
- **Licence.** MIT limited to non-commercial use, for the code and the weights. The detector comes from Indra OCR, under
  a modified OpenRAIL-M licence. See the model page.
- **Where it is weak**, per its author: digits and punctuation, similar letters (ব/র, ল/ন), receipts and dot-matrix
  print. It was built for handwriting first. Test it on your own cards.

## Run

It is a command-line worker, not a server: one JSON request on stdin, one JSON object on stdout, logs on stderr.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches the code and models into models/ (about 8 MB)
echo '{"command":"health"}' | .venv/bin/python -m app.cli
```

After the download no internet is needed. Tests: `uv run pytest` (they use a fake engine). PyTorch is installed only
because Orus's character table sits in a module that imports it; the models run in ONNX Runtime.

## Requests

| Command | Request | Answer |
| --- | --- | --- |
| `health` | `{"command": "health"}` | `{"ok", "engine": {"name", "version", "model", "languages", "device"}, "error"}` |
| `download` | `{"command": "download"}` | as `health`, after fetching any missing files |
| `ocr` | `{"command": "ocr", "images": [{"id", "data", ...}]}` | `{"engine", "loadMs", "results": [{"id", "width", "height", "lines", "elapsedMs", "warnings"}], "memory"}` |

Each line has `text`, `confidence` (0 to 100: the mean probability of its characters; Orus drops lines under 35) and
its box in pixels. Lines come in rows from top to bottom, each left to right. Orus straightens a tilted page before
reading, so boxes on a tilted card are slightly off. `languages`, `task` and `psm` are accepted and ignored.

Exit codes: `0` success; `2` bad input, checked before the models are loaded; `1` any other failure (also when the
models are not downloaded). Both failures answer `{"error": "..."}`.

## Settings (environment variables)

| Variable | Default |
| --- | --- |
| `ORUS_MODEL` / `ORUS_REVISION` | `mhabrar/Orus-OCR-V0` / a pinned commit |
| `ORUS_MODEL_DIR` | `models/` in this folder |
| `ORUS_THREADS` | `4` |
| `MAX_UPLOAD_MB` / `MAX_MEGAPIXELS` | `15` / `50` |
