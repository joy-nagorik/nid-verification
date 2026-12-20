# Python by command, ASP.NET with API routes only

Date: 2026-12-20. Status: being implemented.

## Goal

- `backend/NidVerify.Api` keeps **only API routes**. It reads which models to use from its `.env`, runs one
  Python command per request with the request's data, and returns the command's JSON.
- No Python (or .NET) engine listens on a port. Every engine runs as a short-lived process started by a command.
- The Python side is a package, `nidverify`, in `services/nidverify`. It does the work in modules: model
  selection, image preparation, face location, OCR, field parsing, best-result picking, verification checks.
- The frontend only sends images and answers; it does not choose models.

## Layout

```text
services/
  nidverify/            orchestrator package (uv project, light deps: numpy, pillow)
    nidverify/
      __main__.py       python -m nidverify <command>
      cli.py            argparse: ocr | face | liveness | health
      config.py         engine catalog, model selection, CPU/memory gate
      workers.py        runs an engine worker: <engine>/.venv python -m app.cli, JSON on stdin/stdout
      inputs.py         decode and validate images
      models.py         response records (camelCase JSON, same shapes as the old .NET API)
      imaging.py        resize, variants (colour, enhanced, binary, beside-photo), JPEG data URLs, clamp
      portrait.py       photo and signature boxes (port of PortraitLocator.cs)
      card_splitter.py  both sides in one image (port of CardSplitter.cs)
      nid_parser.py     NID fields and back address (port of NidParser*.cs)
      best_picker.py    best reading per field (port of BestPicker.cs)
      verification.py   ranks and checks (port of VerificationRules.cs)
      tesseract.py      Tesseract engine, in process, via the tesseract binary
      ocr_pipeline.py   OCR command (port of OcrRunService + NidExtractionService)
      face_checks.py    face and liveness commands (port of FaceCheckService)
      health.py         health command
    tests/
  ocr-easyocr/ ocr-paddleocr-vl/ ocr-glm/ ocr-mineru/ ocr-chandra/   engine workers: app/cli.py
  image-quality/        worker: app/cli.py
  face-engines/         worker: app/cli.py; now also runs FaceAiSharp's ONNX models
  ocr-tesseract/        only tessdata/ and its fetch script remain (the .NET service is removed)
  face-recognition/     removed (FaceAiSharp moved into face-engines)
```

## Command line of the package

Run in `services/nidverify` (`PYTHON_PACKAGE_DIR`):

```bash
.venv/bin/python -m nidverify ocr      --engines tesseract,mineru [--upscaler fsrcnn]   < request.json
.venv/bin/python -m nidverify face     --detectors faceaisharp,yunet --matchers faceaisharp,insightface --passive minifasnet < request.json
.venv/bin/python -m nidverify liveness --checkers faceaisharp < request.json
.venv/bin/python -m nidverify health   --engines ... --detectors ... --matchers ... --passive ... --checkers ...
```

For people, `ocr` and `face` also take file paths instead of stdin: `--front card.jpg --back back.jpg`,
`--id-image card.jpg --selfie me.jpg`.

Request on stdin (images base64, no data-URL prefix):

| Command | Request |
| --- | --- |
| ocr | `{"front": b64, "back": b64 or null, "expected": {key: value} or null}` |
| face | `{"idImage": b64 or null, "selfie": b64 or null, "samePerson": bool or null}` |
| liveness | `{"frames": [b64, ...], "steps": ["straight", ...], "cameraLive": bool or null}` |

Answer on stdout: one JSON object, the same shape (camelCase) as the old `/api/ocr`, `/api/face`,
`/api/liveness` and `/api/health` responses. Logs go to stderr.

Exit codes: `0` success; `2` bad input (stdout `{"error": "..."}`, the API answers 400); `1` failure
(stdout `{"error": "..."}` when possible, the API answers 502).

## Engine worker protocol

Each engine folder is its own uv project with its own `.venv` (their dependencies conflict). `workers.py` runs
`<folder>/.venv/bin/python -m app.cli` (Windows: `.venv\Scripts\python.exe`) with the folder as working directory,
writes one JSON request to stdin and reads one JSON object from stdout. Logs go to stderr. One process per engine
per request: the model loads once, serves every pass, and its memory is freed when the process exits. The
orchestrator runs engines one after another, so only one model is in memory at a time.

All keys are camelCase. Images are base64 PNG/JPEG without a data-URL prefix.

Errors: exit code `2` with `{"error": msg}` for bad input, `1` with `{"error": msg}` for anything else.

### OCR engines (easyocr, paddleocr-vl, glm-ocr, mineru, chandra)

```json
{"command": "health"}
→ {"ok": true, "engine": {"name", "version", "model", "languages": [], "device": "cpu"}, "error": null}
```
Health must not load the model: it reports whether the model files are downloaded.

```json
{"command": "download"}  → same as health, after downloading the model files
{"command": "ocr", "images": [{"id": "card", "data": b64, "languages": "bn,en", "task": "ocr" | null, "psm": null}]}
→ {"engine": {...}, "loadMs": 1234,
   "results": [{"id": "card", "width": 1200, "height": 760,
                "lines": [{"text", "confidence": 0..100 | null, "left", "top", "width", "height"}],
                "elapsedMs": 900, "warnings": []}],
   "memory": {"processPeakMb": 3100.5, "workersPeakMb": null, "gpuPeakMb": null}}
```

### image-quality

```json
{"command": "health"} → {"ok", "engine": {"name", "version", "models": ["fsrcnn", "edsr", "lanczos"]}}
{"command": "enhance", "images": [{"id": "front-1200", "data": b64, "model": "fsrcnn", "targetWidth": 1200}]}
→ {"results": [{"id", "before": ImageQuality, "after": ImageQuality | null, "scale", "model", "reason",
                "image": "data:image/png;base64,..." | null, "elapsedMs"}]}
```
`ImageQuality` = `{"width", "height", "sharpness", "brightness", "contrast", "issues": []}`.

### face-engines

```json
{"command": "health"}
→ {"ok", "engines": [{"id", "name", "capabilities": [], "version", "model", "runtime", "available", "error"}]}
```
Health reports model files present, without loading the models.

```json
{"command": "run", "ops": [
  {"op": "detect",  "engine": "faceaisharp", "image": b64, "autoRotate": true},
  {"op": "compare", "engine": "insightface", "image1": b64, "image2": b64, "name1": "NID image", "name2": "selfie"},
  {"op": "passive", "engine": "minifasnet", "image": b64},
  {"op": "active",  "engine": "faceaisharp", "frames": [b64, ...], "steps": ["straight", ...]}]}
→ {"results": [{"ok": true, "result": {...}} | {"ok": false, "error": "...", "kind": "input" | "engine"}]}
```
Results in the order of `ops`; one failing op does not stop the others. Only engines that ops use are loaded.

| op | result |
| --- | --- |
| detect | `{"width", "height", "rotation": 0/90/180/270, "faces": [{"box": {"left","top","width","height"}, "confidence", "landmarks": [{"x","y"}]}], "elapsedMs", "memory"}` (largest face first; with `autoRotate` the image is turned so the main face is upright, and boxes are in the turned image) |
| compare | `{"similarity", "matchPercentage", "verdict", "matchThreshold", "noMatchThreshold", "face1": FaceInfo, "face2": FaceInfo, "warnings", "elapsedMs", "memory"}` |
| passive | `{"live", "realProbability", "face": FaceInfo, "warnings", "elapsedMs", "memory"}` |
| active | `{"passed", "steps": [{"id", "passed", "detail", "frames", "framesWithFace", "dataUrl"}], "elapsedMs", "memory"}` |

`FaceInfo` = `{"dataUrl", "detectionConfidence", "faceWidthPx", "facesDetected"}`.
Engines: faceaisharp (detect, match, active), mediapipe (detect), yunet (detect), insightface (match),
minifasnet (passive), face-landmarker (active).

## ASP.NET API

- Reads `backend/NidVerify.Api/.env` at start (a small loader, values become configuration).
- Routes: `GET /api/health`, `POST /api/ocr` (image, back?, expected?), `POST /api/face` (idImage?, selfie?,
  samePerson?), `POST /api/liveness` (frames, steps, cameraLive?). No model ids from the client.
- Each route: validate upload size, base64 the files into the request JSON, run
  `PYTHON_EXECUTABLE -m nidverify <command> <model args from .env>` in `PYTHON_PACKAGE_DIR`, pipe the JSON,
  return stdout as `application/json`. One Python command at a time for ocr/face/liveness (memory); health is
  not queued.

`.env`:

```dotenv
PYTHON_PACKAGE_DIR=../../services/nidverify
PYTHON_EXECUTABLE=.venv/bin/python
PYTHON_TIMEOUT_SECONDS=900
OCR_ENGINES=paddleocr-vl,mineru
IMAGE_UPSCALER=fsrcnn
FACE_DETECTORS=faceaisharp,mediapipe,yunet
FACE_MATCHERS=faceaisharp,insightface
FACE_PASSIVE_LIVENESS=minifasnet
FACE_LIVENESS_CHECKERS=faceaisharp
```

`services/.env` (install time, read only by the scripts through `scripts/lib/engines.sh`):

```dotenv
OCR_ENGINES=paddleocr-vl,mineru
```

The scripts set up and download the models of these OCR engines, plus nidverify, face-engines and image-quality
(always). When they create the API's `.env`, they copy this list into its `OCR_ENGINES`. Later they leave it alone,
unless `OCR_ENGINES` is given on the command line, and warn if it names an engine that is not installed.

## Trade-off accepted

A model is loaded on every request, because no process stays running. Large models add their load time
(seconds to a minute on a CPU) to each request. The responses report it separately from reading time.
