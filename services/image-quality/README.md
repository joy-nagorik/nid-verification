# Image quality service

Checks whether a picture is good enough for OCR and, if it is too narrow, enlarges it with a
super-resolution model. Runs fully locally on the CPU, as a command-line worker. The NID orchestrator
runs it on each side of the card just before OCR.

| Upscaler | Model | Speed on a CPU (small card) |
| --- | --- | --- |
| `fsrcnn` (default) | FSRCNN ×2/×3/×4 through OpenCV `dnn_superres` | about 0.1 s |
| `edsr` | EDSR ×2/×3/×4 through OpenCV `dnn_superres` | 10 to 20 s |
| `lanczos` | Lanczos resampling with mild sharpening, no model | a few ms |

EDSR is used only for pictures under 1 megapixel; larger ones fall back to FSRCNN.

## Requirements

[uv](https://docs.astral.sh/uv/) and Python 3.10 to 3.12. OpenCV is pinned below 5: OpenCV 5 cannot
load the TensorFlow `.pb` models.

## Run

It is a command-line worker, not a server: it reads one JSON request on stdin, writes one JSON object on
stdout and exits. Logs go to stderr. The NID orchestrator (`services/nidverify`) starts it once per request.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # once: fetches the upscaling models
echo '{"command":"health"}' | .venv/bin/python -m app.cli
```

Each model is downloaded into `models/` by `download`, or else the first time it is used (EDSR about 38 MB per scale, FSRCNN
about 40 KB), from pinned commits of
[Saafke/EDSR_Tensorflow](https://github.com/Saafke/EDSR_Tensorflow) and
[Saafke/FSRCNN_Tensorflow](https://github.com/Saafke/FSRCNN_Tensorflow), and checked against a known hash.
Tests: `uv run pytest`.

## Requests

Keys are camelCase. Images are base64 PNG or JPEG (any format Pillow reads), without a `data:` prefix.

### `health`

```json
{"command": "health"}
→ {"ok": true, "engine": {"name": "OpenCV dnn_superres", "version": "4.14.0.94", "models": ["edsr", "fsrcnn", "lanczos"]}}
```

### `download`

`{"command": "download"}` fetches every upscaling model file that is missing (about 115 MB in all), checks
each against its known hash, then answers as `health`. Without it, each file is fetched the first time it
is used.

### `enhance`

```json
{"command": "enhance", "images": [{"id": "front-1200", "data": "<base64>", "model": "fsrcnn", "targetWidth": 1200}]}
→ {"results": [{"id": "front-1200", "before": {...}, "after": {...}, "scale": 3, "model": "fsrcnn",
                "reason": "...", "image": "data:image/png;base64,...", "elapsedMs": 160,
                "memory": {"processPeakMb": 496.0, "workersPeakMb": null}}]}
```

Per image: `model` (`fsrcnn` default, `edsr` or `lanczos`), `targetWidth` (default 1600) and `minWidth`
(default 1000), both 100 to 4000. A picture narrower than `minWidth` is enlarged by the smallest whole
scale, 2 to 4, that reaches `targetWidth`. `before` and `after` are the picture's quality: `width`,
`height`, `sharpness` (variance of the Laplacian at 1000 px wide; under 60 is blurry), `brightness` and
`contrast` (mean and standard deviation of the grey levels), and `issues[]`, sentences to show the user.
`after`, `model` and `image` (the enlarged picture as a PNG data URL) are null when the picture was left
as it is. The same picture sent twice in one request is enlarged once.

Images over 15 MB or 50 megapixels are refused; larger sides are shrunk to 4000 px first.

### Errors and exit codes

`0` success. `2` bad input (bad JSON, unknown command, bad base64, not an image, unknown model, width out
of range), with `{"error": "..."}` on stdout. `1` any other failure, also with `{"error": "..."}`.

## How much it helps

On one card shrunk to 400 px wide, Tesseract read 4 of 6 fields exactly as it was, 6 with Lanczos,
5 with FSRCNN and 4 with EDSR. PaddleOCR-VL read all 6 with any of them. At 600 px all engines read
all 6 either way. Measure on your own images before relying on it.
