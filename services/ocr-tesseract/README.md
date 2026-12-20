# Tesseract language data

Tesseract runs inside the NID package (`services/nidverify/nidverify/tesseract.py`), through the `tesseract`
command; images are piped through stdin. This folder holds only its language models and the script that fetches them.

## Requirements

Tesseract 5 (`brew install tesseract`, `sudo apt install tesseract-ocr`, or the UB Mannheim build on Windows).

## Language models

```bash
scripts/fetch-tessdata.sh          # English, Bangla and osd into tessdata/; add "fast" for smaller, faster models
```

`tesseract.py` uses `tessdata/` when it holds models, otherwise Tesseract's own. Settings: `TESSERACT_PATH` (the
command, default: found on the PATH) and `TESSERACT_TESSDATA_DIR`. The OCR engine id is `tesseract`; it reads four
passes (enhanced and binarised images, Bangla+English and English only) in parallel, one process each.
