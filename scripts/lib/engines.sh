# shellcheck shell=bash
# Which engines to install, from services/.env. Sourced by scripts/dev.sh, install-local.sh and install-vps.sh,
# after they set ROOT.
#
#   select_engines        sets SELECTED (space-separated OCR engine ids) and FOLDERS (services/ folders to install,
#                         each once: qwen3-vl and qwen3-vl-4b share one).
#   engine_env <id>       environment variables for the engine's worker (which model a shared worker runs).
#                         OCR_ENGINES in the environment overrides services/.env; save_engines writes it there.
#   save_engines          creates services/.env from services/.env.example if needed, and stores an override.
#   sync_api_env <file>   creates the API's .env from its example, running the installed engines.
#   frontend_env          creates frontend/.env (the API's base URL for the dev server) from its example.

ALL_OCR_ENGINES="tesseract jonaki orus indra ocrianano1 easyocr paddleocr-vl glm-ocr qwen3-vl qwen3-vl-4b qwen3-vl-4b-mlx mineru chandra"
SERVICES_ENV="$ROOT/services/.env"
OCR_ENGINES_GIVEN="${OCR_ENGINES:-}"

# The value of a key in an env file, without quotes, spaces or a trailing comment.
env_value() {
  local file="$1" key="$2"
  [[ -f $file ]] || return 0
  grep -E "^[[:space:]]*(export[[:space:]]+)?$key=" "$file" | tail -n 1 | cut -d= -f2- |
    sed 's/[[:space:]]#.*//' | tr -d " \"'" || true
}

# Sets KEY=value in an env file, replacing its line or adding one. Keeps the file's owner and mode.
set_env_value() {
  local file="$1" key="$2" value="$3" tmp
  tmp="$(mktemp)"
  if grep -qE "^[[:space:]]*$key=" "$file"; then
    awk -v key="$key" -v value="$value" '
      $0 ~ "^[[:space:]]*" key "=" { print key "=" value; next } { print }' "$file" >"$tmp"
  else
    cat "$file" >"$tmp"
    echo "$key=$value" >>"$tmp"
  fi
  cat "$tmp" >"$file"
  rm -f "$tmp"
}

# The folder under services/ of an OCR engine; empty for tesseract, which runs inside the package.
engine_folder() {
  case "$1" in
    tesseract) echo "" ;;
    jonaki) echo ocr-jonaki ;;
    orus) echo ocr-orus ;;
    indra) echo ocr-indra ;;
    ocrianano1) echo ocr-ocrianano ;;
    easyocr) echo ocr-easyocr ;;
    paddleocr-vl) echo ocr-paddleocr-vl ;;
    glm-ocr) echo ocr-glm ;;
    qwen3-vl | qwen3-vl-4b | qwen3-vl-4b-mlx) echo ocr-qwen3vl ;;
    mineru) echo ocr-mineru ;;
    chandra) echo ocr-chandra ;;
    *) return 1 ;;
  esac
}

# Environment variables for an OCR engine's worker, as NAME=value words, when engines share a folder. The same
# values as worker_env in services/nidverify/nidverify/config.py.
engine_env() {
  case "$1" in
    qwen3-vl) echo QWEN3VL_MODEL=Qwen/Qwen3-VL-2B-Instruct ;;
    qwen3-vl-4b) echo QWEN3VL_MODEL=Qwen/Qwen3-VL-4B-Instruct ;;
    qwen3-vl-4b-mlx) echo QWEN3VL_MODEL=mlx-community/Qwen3-VL-4B-Instruct-8bit ;;
  esac
}

select_engines() {
  local list="$OCR_ENGINES_GIVEN" id folder
  [[ -n $list ]] || list="$(env_value "$SERVICES_ENV" OCR_ENGINES)"
  [[ -n $list || -f $SERVICES_ENV ]] || list="$(env_value "$ROOT/services/.env.example" OCR_ENGINES)"
  SELECTED="$(echo ${list//,/ })"
  if [[ -z $SELECTED ]]; then
    echo "No OCR engine is selected. Set OCR_ENGINES in services/.env." >&2
    return 1
  fi
  FOLDERS="nidverify face-engines image-quality"
  for id in $SELECTED; do
    if ! folder="$(engine_folder "$id")"; then
      echo "Unknown OCR engine '$id' in OCR_ENGINES. Use: $ALL_OCR_ENGINES." >&2
      return 1
    fi
    [[ -z $folder || " $FOLDERS " == *" $folder "* ]] || FOLDERS="$FOLDERS $folder"
  done
}

# Whether an OCR engine id is selected.
selected() { [[ " $SELECTED " == *" $1 "* ]]; }

save_engines() {
  [[ -f $SERVICES_ENV ]] || cp "$ROOT/services/.env.example" "$SERVICES_ENV"
  [[ -z $OCR_ENGINES_GIVEN ]] || set_env_value "$SERVICES_ENV" OCR_ENGINES "${SELECTED// /,}"
}

# The API's .env, made on the first run so that it runs the installed engines. An existing file is kept, except
# that an OCR_ENGINES override also goes into it.
sync_api_env() {
  local env="$1"
  if [[ ! -f $env ]]; then
    cp "$(dirname "$env")/.env.example" "$env"
    set_env_value "$env" OCR_ENGINES "${SELECTED// /,}"
  elif [[ -n $OCR_ENGINES_GIVEN ]]; then
    set_env_value "$env" OCR_ENGINES "${SELECTED// /,}"
  fi
  local id missing=""
  for id in $(env_value "$env" OCR_ENGINES | tr ',' ' '); do
    selected "$id" || missing="$missing $id"
  done
  [[ -z $missing ]] ||
    echo "Warning: the API's .env runs OCR engines that services/.env does not install:$missing. The API skips them." >&2
}

# The web app's .env: VITE_API_BASE_URL, where the dev server forwards /api. An existing file is kept.
frontend_env() {
  [[ -f $ROOT/frontend/.env ]] || cp "$ROOT/frontend/.env.example" "$ROOT/frontend/.env"
}
