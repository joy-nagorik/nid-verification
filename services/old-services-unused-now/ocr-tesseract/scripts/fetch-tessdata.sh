#!/usr/bin/env bash
# Downloads Tesseract language models into services/ocr-tesseract/tessdata
# so the NID package can read English and Bangla text with Tesseract.
#
# Usage: scripts/fetch-tessdata.sh [best|fast]   (default: best)
#   best = higher accuracy, slower  (tesseract-ocr/tessdata_best)
#   fast = lower accuracy, faster   (tesseract-ocr/tessdata_fast)
set -euo pipefail

VARIANT="${1:-best}"
case "$VARIANT" in
  best|fast) ;;
  *) echo "variant must be 'best' or 'fast'" >&2; exit 1 ;;
esac

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/tessdata"
mkdir -p "$DEST"

for lang in eng ben osd; do
  # osd only exists in the main tessdata repo
  if [[ "$lang" == "osd" ]]; then
    url="https://github.com/tesseract-ocr/tessdata/raw/main/osd.traineddata"
  else
    url="https://github.com/tesseract-ocr/tessdata_${VARIANT}/raw/main/${lang}.traineddata"
  fi
  echo "→ $lang  ($url)"
  curl -fL --retry 3 -o "$DEST/${lang}.traineddata.part" "$url"
  mv "$DEST/${lang}.traineddata.part" "$DEST/${lang}.traineddata"
done

echo
echo "Installed into $DEST:"
ls -lh "$DEST"
