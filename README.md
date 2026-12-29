# NID Verify (R&D prototype)

Upload or photograph the front of a Bangladesh National ID card, and optionally its back, read the text
with several OCR engines side by side (Jonaki 3, Orus OCR, Indra OCR, OCRia-nano, Tesseract, EasyOCR, PaddleOCR-VL, GLM-OCR, Qwen3-VL 2B and 4B, MinerU, Chandra),
cut out its photo
and signature, and compare the photo with a selfie. Face detection, matching and liveness run with several libraries,
with their results side by side. Which models run is set in the API's `.env`, not in the web app.

**For research only.** It has no authentication, and its liveness checks are not proof against attacks. Do not use it to make real
identity decisions.

## Architecture

```text
frontend (React + Vite, :5180)            sends images and answers, shows the results
   └─ backend/NidVerify.Api (ASP.NET Core, :5198)   API routes only; models chosen in its .env
        └─ runs:  python -m nidverify <ocr|face|liveness|health>   in services/nidverify (PYTHON_PACKAGE_DIR)
             model selection, face location, image quality, OCR, field parsing, best results, verification
             └─ starts, one process per engine per request, each in its own environment:
                  services/ocr-jonaki, ocr-orus, ocr-indra, ocr-ocrianano, ocr-easyocr, ocr-paddleocr-vl, ocr-glm, ocr-qwen3vl, ocr-mineru, ocr-chandra
                                            (OCR workers)
                  services/face-engines     (FaceAiSharp's ONNX models, MediaPipe, YuNet, InsightFace, MiniFASNet)
                  services/image-quality    (quality check and upscaling before OCR)
                  tesseract                 (the command, run by nidverify itself)
```

Only the web app and the API listen on ports. Every engine runs as a command: JSON in on stdin, JSON out on stdout.
See [services/README.md](services/README.md) and the
[design](docs/superpowers/specs/2026-12-20-python-cli-design.md).

### The .env files

| File | Read by | Decides |
| --- | --- | --- |
| `services/.env` | `scripts/dev.sh`, `scripts/install-local.sh`, `scripts/install-vps.sh` | Which OCR engines get an environment and their models downloaded |
| `backend/NidVerify.Api/.env` | The API, at start | Which installed models each request runs, and where the Python package is |
| `frontend/.env` | The web app's dev server (`scripts/dev.sh`, `npm run dev`) | `VITE_API_BASE_URL`: where it forwards `/api` (default `http://localhost:5198`) |

Each is made from its `.env.example` on the first run of any of those scripts. The first time, the API's
`OCR_ENGINES` is set to the engines in `services/.env`, so the API runs what was installed.

#### services/.env

```dotenv
OCR_ENGINES=jonaki,orus
```

OCR engines to install: `tesseract`, `jonaki`, `orus`, `indra`, `ocrianano1`, `easyocr`, `paddleocr-vl`, `glm-ocr`, `qwen3-vl` (2B), `qwen3-vl-4b`, `mineru`, `chandra`.
The default, `jonaki,orus`, needs about 2 GB of memory per engine, so it runs on a small server. The package, the face
models and the image-quality models are always installed. After adding an engine, run the install script again, then
add it to the API's `.env` too. An install script run as `OCR_ENGINES=tesseract,mineru scripts/install-local.sh`
writes the list into both files. When the API's `.env` names an engine that is not installed, the scripts warn, and
the API reports that engine as not installed and skips it.

#### backend/NidVerify.Api/.env

| Key | Meaning |
| --- | --- |
| `PYTHON_PACKAGE_DIR` | The folder of the Python package; the command runs there. Relative to `backend/NidVerify.Api`. |
| `PYTHON_EXECUTABLE` | The Python to run: relative to the package folder (`.venv/bin/python`), a full path, or a command |
| `PYTHON_TIMEOUT_SECONDS` | A command that takes longer is stopped (default 3600) |
| `NIDVERIFY_WORKER_TIMEOUT` | One OCR engine's reading that takes longer is stopped and reported (default 3300) |
| `PYTHON_MAX_CONCURRENT` | Model commands that may run at once (default 1); the others wait |
| `OCR_ENGINES` | OCR engines ticked at first on the page, and run when a request names none: `tesseract`, `jonaki`, `orus`, `indra`, `ocrianano1`, `easyocr`, `paddleocr-vl`, `glm-ocr`, `qwen3-vl` (2B), `qwen3-vl-4b`, `mineru`, `chandra` (default `tesseract,orus`) |
| `OCR_ENGINES_OFFERED` | The OCR engines the page may choose from, or `all` (default); the API refuses a request for any other |
| `IMAGE_UPSCALER` | `fsrcnn`, `edsr`, `lanczos` or `off`: how cards under 1000 px wide are enlarged before OCR. `qwen3-vl` and `qwen3-vl-4b` always get the card without enlarging |
| `FACE_DETECTORS` | `faceaisharp`, `mediapipe`, `yunet` (empty for none) |
| `FACE_MATCHERS` | `faceaisharp`, `insightface` (empty for none) |
| `FACE_PASSIVE_LIVENESS` | `minifasnet`, or empty for none |
| `FACE_LIVENESS_CHECKERS` | `faceaisharp`, `face-landmarker` |

Real environment variables override the file. Other variables in it (for example `MINERU_TIER`,
`NIDVERIFY_MACHINE_MEMORY_GB`) reach the Python package and its engines. Restart the API after a change.

## Requirements

- .NET 10 SDK (`scripts/install-local.sh` and `scripts/dev.sh` install it into `.tools/dotnet` if missing)
- Node.js 22.12 or newer
- Tesseract 5 (`brew install tesseract`), only when `services/.env` selects the `tesseract` engine; the install scripts then install it
- [uv](https://docs.astral.sh/uv/) for the Python package and the engines' environments (installed into `.tools/uv` if missing)
- For all engines at once, 16 GB of memory is tight: EasyOCR alone used up to about 7 GB in testing

## Run

```bash
scripts/dev.sh
```

The script installs missing packages, builds, and starts the API and the web app. Open <https://localhost:5180> (self-signed certificate: accept the browser warning).
Download the models first with `scripts/install-local.sh`, which installs the engines in `services/.env` (several GB). Because no engine stays running, each
request starts the engines it needs and loads their models: large models add their load time (seconds to a minute on
a CPU) to every request. The results show it as "load" apart from the reading time.

On Windows, run `uv sync` in `services/nidverify` and in each engine folder, set
`PYTHON_EXECUTABLE=.venv\Scripts\python.exe` in the `.env`, then `dotnet run --launch-profile http` in
`backend/NidVerify.Api` and `npm run dev` in `frontend`.

The camera works on `localhost`. To open the app from a phone, you need to serve it over HTTPS.

To start again from a fresh clone, `scripts/clean.sh` removes everything Git ignores (environments, models,
`node_modules`, build output, `.env` files). It lists what it would remove and asks first; `-n` only lists, and
`--keep-models` / `--keep-env` keep the downloads or your settings. It never removes `samples/` unless given `--samples`.

### CPU only

Every model runs on the CPU, also on a computer with a GPU, so that it behaves as a server without one. Each OCR
worker reports in its health answer where its model runs. The package skips an engine it cannot run on this CPU and
says why: it is not installed, it was set to use a GPU, or the computer has less memory than the engine needs
(`min_memory_gb` in `services/nidverify/nidverify/config.py`, from measured peaks: Chandra needs 24 GB, so it is
skipped on a 16 GB computer). The page marks such an engine "skipped" and shows the reason.

MinerU runs its `standard` tier (`MINERU_TIER`), which reads with its 1.2B language model and so reads Bangla.
That model gives no confidence, so MinerU's OCR model (no language model) reads the card as well, taking about
a second. A line gets the mean score the OCR model gave it only where both read the same text (at least 90% of
letters and digits agree). Bangla lines therefore have no confidence: the OCR model cannot read Bangla. The `basic`
tier uses the OCR model alone: every line is scored, but Bangla is lost.

### Through ngrok

To reach the app from another network, start `scripts/dev.sh`, then in a second terminal:

```bash
scripts/ngrok.sh                          # random address
scripts/ngrok.sh my-name.ngrok-free.app   # or your reserved domain
```

Open the `https://….ngrok-free.app` address that ngrok prints. Only the web app is exposed; it
forwards `/api` to the backend on this computer. Anyone with the address can upload ID cards and
faces, so stop the tunnel with Ctrl+C when you are done.

## How extraction works

1. FaceAiSharp (in the face-engines worker) turns the card upright and locates the face, once per request. The NID API then finds the signature
   by its pen strokes below the face (the darkest strokes locate it and paler ones on the same line complete it) and ends the photo
   above it, so the two crops do not overlap. If it finds no strokes, it reports no signature. This is
   image processing, not a trained signature detector (`PortraitLocator.cs`).
2. The chosen OCR engine reads the card. Tesseract runs four passes (enhanced and binarised images,
   Bangla+English and English only); EasyOCR runs two (Bangla+English and English); PaddleOCR-VL runs two
   (its `ocr` task on the whole card and on the region beside the photo, because it can silently skip that
   column on a whole card). It gives no text positions.
3. The API parses labelled fields (inline `Label: value` and label-above-value layouts), with pattern
   fallbacks. Values that are valid and agreed on by several passes win.

4. If the back was uploaded, the engine reads it after the front, using its passes that include Bangla. The
   API takes only the address from it: the lines after `ঠিকানা`, joined, up to the blood group, place of
   birth, issue date or machine-readable lines. Nothing is cut from the back and it is not rotated, so upload
   it upright. If it cannot be read, the front results are still returned, with a warning.
5. With more than one engine selected, the package runs them one after another and picks the best reading of each
   field: the one most engines agree on, then a valid one, then the most confident; with correct values sent,
   the closest one. The best engine overall holds the most best readings (accuracy first, then speed). The face
   libraries are ranked and the verification checks made in the package too (`best_picker.py`,
   `verification.py`); the page only shows them.

Fields: Bangla name, English name, father, mother, husband/wife, date of birth, NID number
(10, 13 or 17 digits) from the front, and the address from the back (one Bangla line, not split into
village, district and so on). If the face-engines worker fails, text is still read but nothing is cut out.

## Other documents

The **Other documents** page (`/documents`, linked at the top) reads three KYC documents besides the NID, each on its
own, with the same OCR engines: the **e-TIN certificate**, a **bank cheque or statement**, and a **source of fund or
income document** (salary certificate, pay slip, tax return acknowledgement, trade licence, and so on). Upload images,
a PDF (its pages become images in the browser) or camera photos: up to 5 pages each.

| Document | Fields |
| --- | --- |
| e-TIN certificate | TIN (12 digits), name, father's / husband's name, mother's name, current and permanent address, taxes circle and zone, status, issue date |
| Bank cheque or statement | Kind (cheque or statement), bank, branch, account name and number, routing number, cheque number (also from the cheque's MICR line), statement period, opening and closing balance, currency |
| Source of fund / income | Kind of document, name, employer / organisation, designation, TIN, monthly and annual income, period or assessment year, issue date |

Fields are read from labels (`Account No: ...`, on the same line or the next) with pattern fallbacks (the TIN's 12
digits, amounts, dates, the MICR digits); Markdown and HTML tables from the vision-language models are flattened
first. Two checks come back: whether the document was read (its key value, and phrases showing it is that kind of
document) and whether its name matches the NID's, once the NID page has read the NID (from 90% alike it matches,
under 70% it fails). For research only: nothing here proves a document is genuine. Tested on invented, typed pages
only so far, not on real scans.

## Face libraries

The libraries are set in the API's `.env`; click **Run face checks**. The live check has its own button, because it
needs the camera.

| Step | Libraries | Runs on |
| --- | --- | --- |
| Detection | FaceAiSharp (SCRFD), MediaPipe, YuNet | NID image and your picture, as uploaded |
| Matching | ArcFace (FaceAiSharp), InsightFace | NID photo against your picture |
| Passive liveness | MiniFASNet | Your picture only; a card photo is a print by nature |
| Active liveness | MediaPipe Face Landmarker | Live camera: look straight, then blink and turn left and right in random order |

Each library has a column in the summary and its own tab. To measure accuracy, say whether the two
pictures really show the same person and whether a live person was there. Thresholds are not calibrated
on your data, and one comparison says little about a library: try many pictures.

The live check does not show that the person at the camera is the one in the uploaded picture, and the
browser sends the frames, so it can be fooled. See the
[face engines service](services/face-engines/README.md) for pass rules, limits and licences
(**InsightFace's pretrained models are for non-commercial research only**).

## Metrics in the summary

| Metric | Meaning |
| --- | --- |
| Confidence | OCR: average engine confidence of the fields read. The engines score differently, so do not compare them directly. Face: detector confidence. |
| Processing time | OCR: time spent in the OCR calls, plus the whole extraction. Face: service time. Engines run one after another, in the order of their tabs. |
| Processed at | When the browser received that result. |
| Total processing time | Sum of each engine's extraction time and the face match time, without upload time. |
| Memory usage | Peak sampled in the engine's own service, loaded models included. For Tesseract, the parallel processes are added. |
| Accuracy | Against correct values that you confirm or type. Character accuracy is `1 - edit distance / correct length`. |

## API of the NID app

The web app makes four calls, one per button. The OCR engines are ticked on the page (both pages share the choice,
which the browser remembers; at first `OCR_ENGINES`) and go with the OCR and document calls; the face libraries are
the ones the `.env` selects. Each call runs its models on the CPU, one after another, as one `python -m nidverify` command, and answers once they are all done: each model's result (or why it was skipped or failed), the best of them and
its part of the verification summary. The page only shows the answers; it puts the four checks together for the
headline.

| Method and path | Form fields | Returns |
| --- | --- | --- |
| `GET /api/health` | – | The selected models (`selected`, with the default OCR engines), whether each is installed and ready, every OCR engine offered and whether it can run on this CPU |
| `POST /api/ocr` | `image`, `back` (optional), `expected` (optional JSON of correct field values), `engines` (optional OCR engine ids, comma-separated; default `OCR_ENGINES`) | `engines` (each done, skipped or error, with its fields, raw text, boxes, card image, photo, signature, metrics), `best` readings, chosen `fields`, the `nidRead` check |
| `POST /api/document` | `type` (`etin`, `bank` or `income`), `pages` (repeated, 1 to `Upload:MaxPages`, default 5), `nid` (optional JSON of the NID's `nameEn`, `nameBn`), `engines` (as above) | `engines` (each with its fields, pages, raw text, boxes, metrics), `best` readings, chosen `fields`, the `documentRead` and `nameMatch` checks |
| `POST /api/face` | `idImage`, `selfie` (either or both), `samePerson` (optional) | `detection`, `matching`, `passive` results, `bestDetector`, `bestMatcher`, the `faceMatch` and `realPicture` checks |
| `POST /api/liveness` | `frames` (repeated), `steps`, `cameraLive` (optional) | each library's steps, `best`, the `livePerson` check |

Correct values and the answers to "Same person?" and "Live person?" go with the request and decide the best
picks. Entered after a run, they change only the accuracy shown until you run again.

Errors: 400 for bad input, 502 when the Python command fails, 503 when it cannot start (check `PYTHON_PACKAGE_DIR`
and `PYTHON_EXECUTABLE`), 504 when it runs past `PYTHON_TIMEOUT_SECONDS`.

## Tests

```bash
dotnet test backend/NidVerify.slnx                  # the API: .env, the Python command
cd services/nidverify && uv run pytest              # parsing, crops, best results, the commands
for d in ocr-jonaki ocr-orus ocr-indra ocr-ocrianano ocr-easyocr ocr-paddleocr-vl ocr-glm ocr-qwen3vl ocr-mineru ocr-chandra face-engines image-quality; do
  (cd services/$d && uv run pytest -q)
done
cd frontend && npm run build && npm run lint
```

## Privacy

Images are processed in memory and sent only between these local processes, through pipes; nothing saves them
or sends them to an outside service. Do not commit real ID cards or face photos.

## Known limits

- Accuracy has been checked mainly on clean, computer-rendered test cards.
- No card edge detection or perspective correction: crop close to the card and avoid glare.
- From the back, only the address is read. It must be uploaded upright, and the address is returned as one
  Bangla line, not split into village, district and so on. The machine-readable lines are not used.
- Photo and signature crops are found with rules, not a trained model. They can fail on dark or busy
  backgrounds, a signature that touches dark clothing, or layouts without the signature under the photo.
- Face matching alone accepts a printed photo of a person. The liveness checks are separate, are not
  combined into one decision, and can be fooled.
- HEIC files are not supported.

## Licences to check before any non-research use

- The face models come from third-party research projects whose terms may restrict commercial use.
- FaceAiSharp is MIT; see the [face engines worker](services/face-engines/README.md) for its models' licences.
- EasyOCR is Apache 2.0; check the terms of its downloaded models.
- PaddleOCR-VL is Apache 2.0.
- **Jonaki 3** (the default OCR engine) is CC BY-NC 4.0: non-commercial use with attribution; commercial use needs a
  licence from its author. Its line detector, PP-OCRv6, is Apache 2.0.
- **Orus OCR** (the other default) is under an MIT licence limited to non-commercial use, for its code and weights; its
  line detector comes from Indra OCR, under a modified OpenRAIL-M licence.
- **Indra OCR:** code Apache 2.0; its models are under a modified OpenRAIL-M licence, with limits on commercial use.
- **OCRia-nano** (`ocrianano1`): LiteParse is Apache 2.0; its models are free for research and for organisations under
  US$2M annual revenue and funding, and need a commercial licence otherwise.
- InsightFace's pretrained models are for non-commercial research only; see the
  [face engines service](services/face-engines/README.md) for the other face libraries.
