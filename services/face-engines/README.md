# Face engines worker

Face detection, comparison and liveness with several libraries side by side, run as a **command-line worker**:
one JSON request on stdin, one JSON object on stdout, logs on stderr. Nothing listens on a port. Runs fully
locally on the CPU.

| Engine id | Library and model | Tasks |
| --- | --- | --- |
| `faceaisharp` | FaceAiSharp's models in Python: SCRFD 2.5G, ArcFace ResNet100 (int8), OpenVINO open-closed-eye-0001 | detect, match, active |
| `mediapipe` | MediaPipe Face Detector, BlazeFace short range | detect |
| `yunet` | YuNet 2023mar through OpenCV | detect |
| `insightface` | InsightFace `buffalo_l`: SCRFD 10G detector, ArcFace ResNet50 | match |
| `minifasnet` | Silent-Face MiniFASNetV2 + V1SE (PyTorch), faces found by YuNet | passive |
| `face-landmarker` | MediaPipe Face Landmarker | active |

## Install

[uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
uv sync
echo '{"command":"download"}' | .venv/bin/python -m app.cli   # fetches the model files (about 300 MB), checks hashes
echo '{"command":"health"}'   | .venv/bin/python -m app.cli
```

Models go to `models/` (git-ignored; `FACE_MODEL_DIR` moves it). A model that is missing is also downloaded
the first time an op needs it. FaceAiSharp's three ONNX files come from their NuGet packages on nuget.org
(`models/faceaisharp/`).

Tests: `uv run pytest -q`.

## Protocol

Run `.venv/bin/python -m app.cli` with this folder as the working directory. Keys are camelCase; images are
base64 PNG or JPEG without a `data:` prefix.

Exit code `0` when the request itself was valid (even if some ops failed), `2` with `{"error": "..."}` for a
malformed request (not JSON, unknown command, `ops` missing or empty), `1` with `{"error": "..."}` for anything
else. Libraries' own prints are sent to stderr, so stdout carries only the answer.

### `health`

```json
{"command": "health"}
→ {"ok": true, "engines": [{"id", "name", "capabilities": [], "version", "model", "runtime", "available", "error"}]}
```

Loads no model and imports no engine library, so it is fast. `available` means the engine's library is
installed and its model files are present; otherwise `error` says what is missing.

### `download`

`{"command": "download"}` fetches the missing model files of every engine, then answers as `health` (a
failed download shows in that engine's `error`).

### `run`

```json
{"command": "run", "ops": [
  {"op": "detect",  "engine": "faceaisharp", "image": "<b64>", "autoRotate": true},
  {"op": "compare", "engine": "insightface", "image1": "<b64>", "image2": "<b64>", "name1": "NID image", "name2": "selfie"},
  {"op": "passive", "engine": "minifasnet", "image": "<b64>"},
  {"op": "active",  "engine": "faceaisharp", "frames": ["<b64>", "..."], "steps": ["straight", "..."]}]}
→ {"results": [{"ok": true, "result": {...}} | {"ok": false, "error": "...", "kind": "input" | "engine"}],
   "loadMs": {"faceaisharp": 24}}
```

Ops run in order; one that fails does not stop the others. `kind` is `input` for a problem with the op
(unknown engine, bad or too large image, no face found, wrong steps) and `engine` when an engine could not
load or failed. Only the engines that the ops use are loaded, each once per process; `loadMs` gives their
load times, which `elapsedMs` of each op does not include.

| op | result |
| --- | --- |
| `detect` | `{"width", "height", "rotation", "faces": [{"box": {"left", "top", "width", "height"}, "confidence", "landmarks": [{"x", "y"}]}], "elapsedMs", "memory"}` |
| `compare` | `{"similarity", "matchPercentage", "verdict", "matchThreshold", "noMatchThreshold", "face1": FaceInfo, "face2": FaceInfo, "warnings", "elapsedMs", "memory"}` |
| `passive` | `{"live", "realProbability", "face": FaceInfo, "warnings", "elapsedMs", "memory"}` |
| `active` | `{"passed", "steps": [{"id", "passed", "detail", "frames", "framesWithFace", "dataUrl"}], "elapsedMs", "memory"}` |

`FaceInfo` is `{"dataUrl", "detectionConfidence", "faceWidthPx", "facesDetected"}`; `memory` is
`{"processPeakMb", "workersPeakMb": null}`.

**detect.** Faces largest first. Landmarks: FaceAiSharp and YuNet give five (eyes, nose, mouth corners),
MediaPipe six. Pictures larger than 3000 px are analysed at that size, but boxes are reported for the full
picture. With `autoRotate` (any detector) the picture is turned by a quarter turn until the main face is
upright: kept as it is when the largest face is upright with confidence 0.7 or more, otherwise 90°, 270° and
180° (clockwise) are tried and one wins when its best upright face is more than 0.05 more confident.
`rotation` is the clockwise turn applied, and `width`, `height` and the boxes refer to the turned picture.
FaceAiSharp also looks again with a grey border around the picture when it finds no face, for faces that
fill the frame.

**compare.** The largest face of each picture, each picture first turned upright. `engine` defaults to
`insightface`; `name1` and `name2` (default "first image", "second image", at most 40 characters) appear in
warnings and errors, for example `No face was found in the selfie. Use a sharp, well-lit, front-facing
picture.` The verdict is `match` at or above `matchThreshold`, `no_match` at or below `noMatchThreshold`,
`uncertain` between. The percentage is a display scale anchored to the thresholds (0 → 0 %, no-match → 40 %,
match → 75 %, match + 40 % of the rest → 95 %, 1 → 100 %), **not a probability**.

| Engine | Match | No match | Settings |
| --- | --- | --- | --- |
| `faceaisharp` | 0.42 | 0.28 | `FACEAISHARP_MATCH_THRESHOLD`, `FACEAISHARP_NO_MATCH_THRESHOLD` |
| `insightface` | 0.40 | 0.25 | `INSIGHTFACE_MATCH_THRESHOLD`, `INSIGHTFACE_NO_MATCH_THRESHOLD` |

**passive.** `engine` defaults to `minifasnet`; the face is found by YuNet. `realProbability` is 0 to 1.

**active.** `engine` defaults to `face-landmarker`. One step name per frame, in capture order; all four
steps are required; at most 200 frames of 1 MB each. Steps are judged in the order they were performed, and
each gets a thumbnail of the frame that shows it best.

| Step | Passes when |
| --- | --- |
| `straight` | The head is within 12° of straight in at least 3 frames |
| `blink` | Both eyes are seen open, then closed, then open |
| `turn_left`, `turn_right` | The head turns at least 20° to the person's own side in at least 2 frames |

Every step also needs at least 5 frames, a face in at least 80 % of them, and a second face in at most 20 %.
Face Landmarker reads the head pose from its face mesh and blinks from its blendshapes; FaceAiSharp
estimates the turn from where the nose sits between the eyes and reads each eye with the eye-state model
(eyes smaller than 16 px are skipped). Send the camera picture as it is, **not mirrored**, or left and right
swap.

## FaceAiSharp in Python

`app/faceaisharp.py` reproduces [FaceAiSharp](https://github.com/georg-jung/FaceAiSharp) 0.6.38 and the .NET
service that used it (`FaceService`, `FaceDetectionService`, `FaceMatchService`, `MatchScore`,
`ActiveLiveness`) on the same ONNX files: SCRFD input (size rounded up to a multiple of 32, at most 640 × 640,
RGB / 255 − 0.5), anchor decoding, confidence 0.5 and NMS 0.4; ArcFace alignment by a least-squares affine
transform onto the 112 × 112 template, with ImageSharp's bicubic resize and transform reproduced; the eye
model's 32 × 32 BGR input. On the sample cards, boxes are within 0.1 px and confidences within 0.005 of the
.NET service. Similarities typically differ by under 0.01 and at most 0.03: the int8 ArcFace model reacts to
single-level pixel differences (the .NET service itself moves as much between a JPEG and a PNG of the same
picture).

## Settings (environment variables)

`FACE_MODEL_DIR`, `MAX_UPLOAD_MB` (15), `MAX_MEGAPIXELS` (50) and the thresholds above.

## Limits

- **Thresholds are not calibrated** on your data.
- MiniFASNet is sensitive to framing, camera and lighting. A small face on an ID card, a screenshot or a
  re-compressed picture can easily be judged a spoof.
- Active liveness is not tamper-proof. The caller chooses the order of the steps and sends the frames, so
  recorded or generated video could pass. It also does not prove that the person at the camera is the one
  in another uploaded picture.
- The BlazeFace short-range model is made for selfies and often misses small faces, such as on a card.
- Each request is a new process, so the models load every time (see `loadMs`).

## Licences to check before non-research use

- **FaceAiSharp** (code ported in `app/faceaisharp.py`) is MIT.
- Its model files: **SCRFD 2.5G KPS** comes from InsightFace, whose pretrained models are **for
  non-commercial research only** (the packaging by FaceAiSharp is MIT). **ArcFace ResNet100 int8** is from the
  ONNX Model Zoo, Apache 2.0 (check the terms of its training data too). **open-closed-eye-0001** is Intel's
  OpenVINO Open Model Zoo model, Apache 2.0.
- **InsightFace's pretrained models (`buffalo_l`) are for non-commercial research only.**
- Silent-Face-Anti-Spoofing (code and weights) is Apache 2.0; `app/minifasnet.py` is adapted from it.
- MediaPipe is Apache 2.0 and YuNet is MIT. Check the terms of their model files and training data too.
