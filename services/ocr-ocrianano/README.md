# OCRia-nano worker (engine `ocrianano1`)

Reads the text of a card with [OCRia-nano](https://huggingface.co/llamaindex/OCRia-nano) through
[LiteParse](https://github.com/run-llama/liteparse): a line detector, then a small recognizer for each script (Bangla
is read by the "world" one). ONNX Runtime on the CPU, no PyTorch.

LiteParse 2.26.0 installs model version **1.5.2**, the current one of the OCRia-nano-1 family.

```bash
uv sync
echo '{"command": "download"}' | .venv/bin/python -m app.cli   # about 100 MB, into models/
echo '{"command": "health"}' | .venv/bin/python -m app.cli
uv run pytest
```

The `ocr` command and its answer are the same as the other workers'.

The card is handed to LiteParse as a one-page PDF built in memory: given a picture file or its bytes, LiteParse
stages it in a temporary file.

| Variable | Meaning |
| --- | --- |
| `OCRIANANO_MODEL_DIR` | Where the models are kept (default `models/`) |

**Licences.** LiteParse is Apache 2.0. The models are under the OCRia-nano Model License (based on OpenRAIL-M): free
for research, and for personal and commercial use by organisations under US$2M annual revenue and funding. A
commercial licence is needed above that, and for a parsing or OCR product that competes with LlamaParse.
