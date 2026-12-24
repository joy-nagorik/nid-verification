#!/usr/bin/env bash
# Prepares this computer for development: tools, the Python package, the environments and models of the engines in
# services/.env, both .env files, the .NET build, the web app packages and its certificate. Afterwards run
# scripts/dev.sh.
#
# Made for macOS. A missing .NET 10 SDK or uv is installed into .tools/ in the project (no Homebrew or sudo needed).
# Node.js (and Tesseract, when OCR_ENGINES has tesseract) are installed with Homebrew when missing; without Homebrew,
# install those first.
#
# Usage, from the project folder, as your normal user (not with sudo):
#   scripts/install-local.sh
#   OCR_ENGINES=tesseract,mineru scripts/install-local.sh    (also writes the list into both .env files)
#
# It is safe to run again, for example after "git pull". Stop scripts/dev.sh first.
# A first install of every engine needs about 25 GB of disk, mostly models, and can take a long time.
# Started as "sh script.sh": run again with bash, which the rest of the script needs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -Eeuo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Which engines to install: OCR_ENGINES in services/.env (made from .env.example), or given as OCR_ENGINES=... here.
source "$ROOT/scripts/lib/engines.sh"
# The .NET 10 SDK: the one on the PATH, or one this script installs into .tools/dotnet.
source "$ROOT/scripts/lib/dotnet.sh"
# uv: the one on the PATH, or one this script installs into .tools/uv.
source "$ROOT/scripts/lib/uv.sh"
export HF_HUB_DISABLE_TELEMETRY=1 UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33mWarning:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }
trap 'die "line $LINENO failed: $BASH_COMMAND
Fix the cause and run the script again; finished downloads are kept."' ERR

retry() {
  local attempt
  for attempt in 1 2 3; do
    if "$@"; then return 0; fi
    [[ $attempt == 3 ]] && return 1
    warn "Attempt $attempt failed; trying again in 10 seconds."
    sleep 10
  done
}

has_node() {
  command -v npm >/dev/null && command -v node >/dev/null &&
    node -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||(a===22&&b>=12)?0:1)'
}
has_tesseract() {
  local version
  version="$(tesseract --version 2>&1)" && [[ "$version" == "tesseract 5"* ]]
}

preflight() {
  step "Checking this computer"
  [[ $EUID != 0 ]] || die "Run this script as your normal user, not with sudo."
  [[ -f "$ROOT/backend/NidVerify.slnx" && -d "$ROOT/services" && -d "$ROOT/frontend" ]] ||
    die "$ROOT does not look like the project folder."
  command -v curl >/dev/null || die "curl is needed."
  command -v openssl >/dev/null || die "openssl is needed."

  local disk_gb ram_bytes ram_gb
  disk_gb=$(($(df -Pk "$ROOT" | awk 'NR==2 {print $4}') / 1024 / 1024))
  ((disk_gb >= 25)) ||
    warn "$disk_gb GB of disk is free; a first install needs about 25 GB. Reruns need much less."
  ram_bytes="$(sysctl -n hw.memsize 2>/dev/null || awk '/^MemTotal/ {print $2 * 1024}' /proc/meminfo)"
  ram_gb="$(awk -v bytes="$ram_bytes" 'BEGIN {printf "%.0f", bytes / 1073741824}')"
  ((ram_gb >= 16)) || warn "This computer has $ram_gb GB of memory. 16 GB or more is recommended."
}

# require <name> <check function> <brew install arguments...>
require() {
  local name="$1" check="$2"
  shift 2
  if "$check"; then
    echo "  ok       $name"
    return 0
  fi
  command -v brew >/dev/null ||
    die "$name is missing. Install it, or install Homebrew (https://brew.sh), then run this again."
  echo "  install  $name"
  retry brew install "$@"
  hash -r
  "$check" ||
    die "$name was installed, but the one found on your PATH is missing or too old. Fix PATH and run again."
}

install_tools() {
  step "Checking the required tools"
  if has_dotnet; then
    echo "  ok       .NET 10 SDK"
  else
    echo "  install  .NET 10 SDK, into .tools/dotnet in the project"
    retry install_dotnet
    has_dotnet || die ".NET 10 was installed in .tools/dotnet, but it does not run."
  fi
  require "Node.js 22.12 or newer" has_node node
  # Only the tesseract OCR engine uses it.
  if selected tesseract; then
    require "Tesseract 5" has_tesseract tesseract
  fi
  if has_uv; then
    echo "  ok       uv"
  else
    echo "  install  uv, into .tools/uv in the project"
    retry install_uv
    has_uv || die "uv was installed in .tools/uv, but it does not run."
  fi
}

install_python() {
  local folder
  for folder in $FOLDERS; do
    step "Installing Python packages: $folder"
    cd "$ROOT/services/$folder"
    # Start afresh if the environment is broken, for example after the project folder was moved.
    if [[ -d .venv ]] && ! .venv/bin/python -c 'import sys' >/dev/null 2>&1; then
      warn "The existing environment does not work; creating it again."
      rm -rf .venv
    fi
    retry uv sync --frozen
  done
  cd "$ROOT"
}

# Asks an engine worker to download its model files: one JSON request on stdin, the answer on stdout. Any further
# arguments are NAME=value settings for the worker (engine_env).
download() {
  local folder="$1" answer
  answer="$(cd "$ROOT/services/$folder" && echo '{"command": "download"}' | env "${@:2}" .venv/bin/python -m app.cli)" || {
    echo "$answer" >&2
    return 1
  }
  echo "$answer" | cut -c1-300
}

download_models() {
  if selected tesseract; then
    step "Downloading Tesseract language models"
    local tessdata="$ROOT/services/ocr-tesseract/tessdata"
    if [[ -s $tessdata/eng.traineddata && -s $tessdata/ben.traineddata && -s $tessdata/osd.traineddata ]]; then
      echo "Already downloaded."
    else
      retry bash "$ROOT/services/ocr-tesseract/scripts/fetch-tessdata.sh"
    fi
  fi

  local folder id
  for folder in $FOLDERS; do
    [[ $folder == nidverify ]] && continue
    step "Downloading the $folder models (several GB on the first run for the large models)"
    # Jonaki 3 is gated on Hugging Face: without access, the rest of the install goes on.
    if [[ $folder == ocr-jonaki ]]; then
      retry download "$folder" || warn "Jonaki 3 was not downloaded. It is gated: ask for access at https://huggingface.co/islamsidratul/jonaki-bangla-ocr-v3, then log in with 'hf auth login' (or set HF_TOKEN) and run this again. Until then the app reports Jonaki as not downloaded."
      continue
    fi
    # A folder shared by several engines (Qwen3-VL 2B and 4B) downloads the model of each selected one.
    if [[ $folder == ocr-qwen3vl ]]; then
      for id in $SELECTED; do
        [[ $(engine_folder "$id") == "$folder" ]] || continue
        echo "$id"
        # shellcheck disable=SC2046 # engine_env gives NAME=value words
        retry download "$folder" $(engine_env "$id")
      done
      continue
    fi
    retry download "$folder"
  done
}

# services/.env says which engines are installed; the API's .env which models each request runs.
configure_api() {
  step "Settings: services/.env, the API's .env and frontend/.env"
  local env="$ROOT/backend/NidVerify.Api/.env"
  save_engines
  sync_api_env "$env"
  frontend_env
  echo "OCR engines to install: $(env_value "$SERVICES_ENV" OCR_ENGINES)   (services/.env)"
  echo "Run by each request:   $(env_value "$env" OCR_ENGINES)   (backend/NidVerify.Api/.env)"
}

build_dotnet() {
  step "Building the NID API"
  retry dotnet build "$ROOT/backend/NidVerify.slnx" --nologo -v quiet
}

install_frontend() {
  step "Installing the web app packages"
  cd "$ROOT/frontend"
  retry npm ci --no-audit --no-fund

  # The dev server uses HTTPS, which the camera needs on other devices. An existing certificate is kept.
  if [[ -f .cert/key.pem && -f .cert/cert.pem ]]; then
    echo "Keeping the certificate in frontend/.cert."
  else
    local ip san="DNS:localhost,IP:127.0.0.1"
    # The address on the local network, so a phone can open the app too.
    ip="$(ipconfig getifaddr en0 2>/dev/null || true)"
    [[ -z "$ip" ]] || san="$san,IP:$ip"
    mkdir -p .cert
    openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=localhost \
      -addext "subjectAltName=$san" -keyout .cert/key.pem -out .cert/cert.pem 2>/dev/null
    chmod 600 .cert/key.pem
    echo "Created a self-signed certificate for $san."
  fi
  cd "$ROOT"
}

summary() {
  step "Done"
  cat <<EOF
Start:     scripts/dev.sh          (Ctrl+C stops everything)
Open:      https://localhost:5180
           The certificate is self-signed, so the browser shows a warning.

This is a research prototype: do not use it for real identity decisions.
EOF
}

main() {
  preflight
  select_engines || die "Fix OCR_ENGINES in services/.env and run again."
  echo "OCR engines to install: $SELECTED"
  cd "$ROOT"
  # First, so both .env files exist even if a later step fails.
  configure_api
  install_tools
  install_python
  download_models
  build_dotnet
  install_frontend
  summary
}

main
