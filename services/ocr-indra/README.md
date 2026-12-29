# Indra OCR worker

Reads the text of a card with [Indra OCR](https://github.com/datalab-to/indra) 1.3.1: its line detector, then a
recognizer for Latin lines or the "world" recognizer for Bangla ones. ONNX Runtime on the CPU, no PyTorch. The math
models are not downloaded.

```bash
uv sync
echo '{"command": "download"}' | .venv/bin/python -m app.cli   # the models, into models/
echo '{"command": "health"}' | .venv/bin/python -m app.cli
uv run pytest
```

The `ocr` command and its answer are the same as the other workers'.

| Variable | Meaning |
| --- | --- |
| `INDRA_MODEL_DIR` | Where the models are kept (default `models/`) |
| `INDRA_THREADS` | CPU threads (default 4) |

**Licences.** The code is Apache 2.0. The model weights are under a modified OpenRAIL-M licence: free for research,
personal use and small companies, with limits; read `MODEL_LICENSE` in the project before any other use.
