#!/usr/bin/env bash
# Installs NID Verify on a Linux server that already runs other services: the Python package and the engines and
# models chosen in services/.env, the API and the web app, and one systemd service that keeps the API running on
# 127.0.0.1. Only the API runs as a service; it runs the engines as commands per request.
#
# It installs no system packages (apt) and no Node.js: it only checks for the system packages the engines need and
# prints the apt command for any that are missing, and it builds the web app with the Node.js already on the server
# (if there is none, it skips the web app). It does not configure nginx or any other web server, and it does not open
# ports; at the end it prints an example nginx site for you to add to your own setup.
#
# Where things go (standard Linux places):
#   services/<engine>/.venv, models   each engine's Python packages and models, next to its code
#   backend/.../bin/Release, frontend/dist   the built API and web app (nginx serves frontend/dist)
#   /var/lib/nidverify                the service account's home: Python 3.12 (installed by uv) and download caches
#   /usr/local/bin/uv                 uv, which creates the Python environments
#   /usr/local/share/dotnet           .NET 10, only when the server has no .NET 10 SDK (command: /usr/local/bin/dotnet)
#   /etc/systemd/system/nidverify-api.service, nidverify.target   the service
# The service has memory and CPU limits, so it cannot starve the other services.
#
# Supported: Ubuntu 24.04 or newer, Debian 12 or newer, on x86_64 or arm64, with systemd.
#
# Usage, from the project folder, wherever you cloned it (the service account must be able to enter it: under /root
# it fails; under /home/<you>, run "sudo chmod o+x /home/<you>" first):
#   sudo bash scripts/install-vps.sh
#   sudo HF_TOKEN=hf_... OCR_ENGINES=jonaki,orus bash scripts/install-vps.sh
#
# It is safe to run again, for example after "git pull". Pass the same settings each time.
#
# It asks before every action that changes something: Enter or y does it, n skips it, q stops the script. Checks
# that only look are not asked about.
#
# Settings (environment variables, put after sudo):
#   OCR_ENGINES        OCR engines to install, comma-separated, from: tesseract jonaki orus indra ocrianano1
#                      easyocr paddleocr-vl
#                      glm-ocr qwen3-vl qwen3-vl-4b mineru chandra. Default: OCR_ENGINES in services/.env (made from services/.env.example on the first
#                      run). Given here, it is written into services/.env and the API's .env. Only these engines are
#                      installed, so after adding one to services/.env, run this script again. The face and
#                      image-quality models are always installed. The API's .env chooses what each request runs.
#   NODE               path of the node program to build the web app with. By default the script finds the server's
#                      Node.js itself: on root's PATH, in /usr/local/bin or /usr/bin, or the one of the user who ran
#                      sudo (nvm, fnm, volta, n). It never installs Node.js.
#   API_PORT           port of the API on 127.0.0.1 (default: 5198)
#   MEMORY_MAX         memory limit of the API and its engines, as systemd takes it: 10G, 75% or infinity. Default:
#                      75%, raised to what the largest selected engine needs if the server has 1 GB more than that
#                      (PaddleOCR-VL on an 8 GB server: 7G). Engines that need more are skipped; a request that goes
#                      over is stopped, not other services.
#   APP_USER           account that runs the API (default: nidverify, created if missing)
#   ENGINE_TIMEOUT     seconds the API waits for one Python command (default: 3600)
#   START_TIMEOUT      seconds to wait for the API and its engines to report ready (default: 900)
#   HF_TOKEN           a Hugging Face token, for models that are gated: Jonaki 3 (jonaki) is. Ask for access on the
#                      model's page (huggingface.co/islamsidratul/jonaki-bangla-ocr-v3) with that account first. Only
#                      the download uses it; it is not stored.
#   ASSUME_YES         1: ask nothing, answer yes to every question (for running without a terminal)
# Started as "sh script.sh": run again with bash, which the rest of the script needs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -Eeuo pipefail
umask 022

# Every model runs on the CPU, so PyTorch is always the CPU build, even on a server with a GPU.
TORCH=cpu
NODE="${NODE:-}"
API_PORT="${API_PORT:-5198}"
MEMORY_MAX_GIVEN="${MEMORY_MAX:+1}"
MEMORY_MAX="${MEMORY_MAX:-75%}"
APP_USER="${APP_USER:-nidverify}"
ENGINE_TIMEOUT="${ENGINE_TIMEOUT:-3600}"
START_TIMEOUT="${START_TIMEOUT:-900}"
ASSUME_YES="${ASSUME_YES:-0}"
# Set when the service is started at the end, so the health check knows whether to wait for it.
STARTED=0

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# .NET: the server's own when it has the 10 SDK (set by find_dotnet), else installed here.
DOTNET_DIR=/usr/local/share/dotnet
# The folder of the server's node and npm (set by find_node); empty when there is none, and the web app is skipped.
NODE_BIN_DIR=""
# 1 when the service account cannot run that Node.js (it is in a private home folder): the web app is then built
# as root, which can, and its files are given back to the service account.
NODE_AS_ROOT=0
UV_BIN=/usr/local/bin/uv
# The service account's home: Python (installed by uv) and the uv, npm and NuGet caches. Models are not here:
# each engine keeps them in services/<engine>/models.
APP_HOME="/var/lib/$APP_USER"
# The built web app, served by nginx from where it is built.
WEB_DIR="$ROOT/frontend/dist"
UNIT_DIR=/etc/systemd/system
# Left by earlier versions of this script (in the project's .vps folder, or in /opt, and an nginx site). They are
# not removed automatically; the summary lists what is still there.
OLD_PLACES="$ROOT/.vps /opt/dotnet /opt/node /opt/uv /var/www/nidverify /etc/nidverify
/etc/nginx/nidverify.htpasswd /etc/nginx/sites-enabled/nidverify /etc/nginx/sites-available/nidverify"
PYTHON_VERSION=3.12

ENV_FILE="$ROOT/backend/NidVerify.Api/.env"
# Which engines to install: OCR_ENGINES in services/.env, or given on the command line.
source "$ROOT/scripts/lib/engines.sh"
select_engines || exit 1
# name:folder under services/. Each has its own environment; nidverify is the package the API runs.
PYTHON_FOLDERS=(
  nidverify:nidverify
  jonaki:ocr-jonaki
  orus:ocr-orus
  indra:ocr-indra
  ocrianano1:ocr-ocrianano
  easyocr:ocr-easyocr
  paddleocr-vl:ocr-paddleocr-vl
  glm-ocr:ocr-glm
  qwen3-vl:ocr-qwen3vl
  qwen3-vl-4b:ocr-qwen3vl
  mineru:ocr-mineru
  chandra:ocr-chandra
  face-engines:face-engines
  image-quality:image-quality
)
# Services of earlier versions, which ran each engine on its own port. They are removed.
OLD_SERVICES="easyocr paddleocr-vl glm mineru chandra face-engines image-quality tesseract face"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33mWarning:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }

# ask <question>: asks before an action. Enter or y: do it (true); n: skip it (false); q: stop the script.
ask() {
  local answer
  if [[ $ASSUME_YES == 1 ]]; then return 0; fi
  while true; do
    printf '\033[1;36m?\033[0m %s [Y/n/q] ' "$*" >/dev/tty
    read -r answer </dev/tty || die "No answer (end of input). Run it in a terminal, or with ASSUME_YES=1."
    case "$answer" in
      "" | [Yy] | [Yy][Ee][Ss]) return 0 ;;
      [Nn] | [Nn][Oo])
        echo "  Skipped."
        return 1
        ;;
      [Qq] | [Qq][Uu][Ii][Tt])
        echo "Stopped by you. Steps already done are kept; run the script again to continue."
        exit 0
        ;;
      *) echo "  Answer y (yes), n (no, skip this) or q (quit)." >/dev/tty ;;
    esac
  done
}
trap 'die "line $LINENO failed: $BASH_COMMAND
Fix the cause and run the script again; finished downloads are kept."' ERR

TMP="$(mktemp -d)"
chmod 755 "$TMP"
trap 'rm -rf "$TMP"' EXIT

# An OCR engine that services/.env does not select. The package and the face and quality workers are always used.
skipped() {
  case "$1" in
    nidverify | face-engines | image-quality) return 1 ;;
    *) ! selected "$1" ;;
  esac
}

retry() {
  local attempt
  for attempt in 1 2 3; do
    if "$@"; then return 0; fi
    [[ $attempt == 3 ]] && return 1
    warn "Attempt $attempt failed; trying again in 10 seconds."
    sleep 10
  done
}

# Runs a command as the service account, so everything it creates belongs to that account.
run_as() {
  runuser -u "$APP_USER" -- env -u XDG_CACHE_HOME -u XDG_CONFIG_HOME -u XDG_DATA_HOME \
    HOME="$APP_HOME" USER="$APP_USER" \
    PATH="$DOTNET_DIR:${NODE_BIN_DIR:+$NODE_BIN_DIR:}/usr/local/bin:/usr/bin:/bin" \
    DOTNET_ROOT="$DOTNET_DIR" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 \
    UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300 HF_HUB_DISABLE_TELEMETRY=1 \
    ${HF_TOKEN:+HF_TOKEN="$HF_TOKEN"} "$@"
}

preflight() {
  step "Checking this server"
  if [[ $ASSUME_YES != 1 ]] && ! { : </dev/tty; } 2>/dev/null; then
    die "This script asks before every action, but there is no terminal to ask on. Run it in a terminal, or with ASSUME_YES=1 to answer yes to everything."
  fi
  [[ $EUID == 0 ]] || die "Run it as root: sudo bash scripts/install-vps.sh (put settings after sudo, for example
  sudo OCR_ENGINES=jonaki,orus bash scripts/install-vps.sh)."
  [[ -r /etc/os-release ]] || die "This script needs Ubuntu or Debian."
  # shellcheck disable=SC1091
  . /etc/os-release
  local major="${VERSION_ID:-0}"
  major="${major%%.*}"
  case "${ID:-}" in
    ubuntu) ((major >= 24)) || die "Ubuntu 24.04 or newer is needed (this is ${VERSION_ID:-unknown})." ;;
    debian) ((major >= 12)) || die "Debian 12 or newer is needed (this is ${VERSION_ID:-unknown})." ;;
    *) die "Only Ubuntu and Debian are supported (this is ${ID:-unknown})." ;;
  esac
  case "$(uname -m)" in
    x86_64 | aarch64) ;;
    *) die "Unsupported processor: $(uname -m)." ;;
  esac
  [[ -d /run/systemd/system ]] || die "systemd is not running. Use a normal server, not a plain container."

  [[ -f "$ROOT/backend/NidVerify.slnx" && -d "$ROOT/services" && -d "$ROOT/frontend" ]] ||
    die "$ROOT does not look like the project folder."
  [[ "$ROOT" =~ ^[A-Za-z0-9/._-]+$ ]] || die "The project path may not contain spaces or special characters: $ROOT"

  echo "OCR engines to install: $SELECTED"
  [[ "$ENGINE_TIMEOUT" =~ ^[0-9]+$ && "$START_TIMEOUT" =~ ^[0-9]+$ ]] || die "Timeouts must be whole seconds."
  [[ "$API_PORT" =~ ^[0-9]+$ ]] && ((API_PORT > 0 && API_PORT < 65536)) || die "API_PORT must be a port number."
  [[ "$MEMORY_MAX" =~ ^([0-9]+[KMGT]?|[0-9]{1,2}%|100%|infinity)$ ]] ||
    die "MEMORY_MAX must be like 10G, 75% or infinity (this is $MEMORY_MAX)."

  # The API's port must be free, unless this app already listens on it.
  if [[ -n "$(ss -H -ltn "sport = :$API_PORT" 2>/dev/null)" ]] &&
    ! systemctl is-active --quiet nidverify-api.service 2>/dev/null; then
    die "Port $API_PORT is already used by another program (see: sudo ss -ltnp 'sport = :$API_PORT').
  Choose another one, for example: sudo API_PORT=5298 bash scripts/install-vps.sh"
  fi

  # Rough sizes in GB: packages plus models.
  local disk=12 disk_gb
  skipped jonaki || disk=$((disk + 2))
  skipped orus || disk=$((disk + 2))
  skipped indra || disk=$((disk + 1))
  skipped ocrianano1 || disk=$((disk + 1))
  skipped easyocr || disk=$((disk + 3))
  skipped paddleocr-vl || disk=$((disk + 4))
  skipped glm-ocr || disk=$((disk + 5))
  skipped qwen3-vl || disk=$((disk + 6))
  skipped qwen3-vl-4b || disk=$((disk + 10))
  skipped mineru || disk=$((disk + 5))
  skipped chandra || disk=$((disk + 13))
  disk_gb=$(($(df -Pk "$ROOT" | awk 'NR==2 {print $4}') / 1024 / 1024))
  ((disk_gb >= disk)) ||
    warn "$disk_gb GB of disk is free; a first install needs about $disk GB. Reruns need much less."

  RAM_GB=$((($(awk '/^MemTotal/ {print $2}' /proc/meminfo) + 524288) / 1024 / 1024))
  LIMIT_GB="$(memory_limit_gb)"
  local need=0 name
  for name in $SELECTED; do
    case "$name" in
      jonaki | orus | indra | ocrianano1) ((need < 2)) && need=2 ;;
      easyocr) ((need < 14)) && need=14 ;;
      paddleocr-vl) ((need < 7)) && need=7 ;;
      glm-ocr) ((need < 8)) && need=8 ;;
      qwen3-vl) ((need < 6)) && need=6 ;;
      qwen3-vl-4b) ((need < 11)) && need=11 ;;
      mineru) ((need < 5)) && need=5 ;;
      chandra) ((need < 24)) && need=24 ;;
    esac
  done
  # The default limit is too small for the largest engine, but the server has room: give it what it needs.
  if [[ -z $MEMORY_MAX_GIVEN && -n $LIMIT_GB ]] && ((LIMIT_GB < need && need + 1 <= RAM_GB)); then
    MEMORY_MAX="${need}G"
    LIMIT_GB=$need
    warn "MEMORY_MAX raised from 75% to $MEMORY_MAX: the largest selected engine needs about $need GB. Other services keep $((RAM_GB - need)) GB; if memory runs out, this app is stopped first. To keep 75%, run with MEMORY_MAX=75% (the engine is then skipped)."
  fi
  echo "Memory: $RAM_GB GB in this server; the app may use ${LIMIT_GB:-all of it}${LIMIT_GB:+ GB} (MEMORY_MAX=$MEMORY_MAX)."
  ((${LIMIT_GB:-$RAM_GB} >= need)) ||
    warn "The largest selected engine needs about $need GB; with ${LIMIT_GB:-$RAM_GB} GB the app will skip it. Raise MEMORY_MAX or remove it from OCR_ENGINES."
}

# MEMORY_MAX in whole GB, empty for no limit. The app skips engines that need more (NIDVERIFY_MACHINE_MEMORY_GB).
memory_limit_gb() {
  local value="$MEMORY_MAX"
  case "$value" in
    infinity) echo "" ;;
    *%) echo $((RAM_GB * ${value%\%} / 100)) ;;
    *T) echo $((${value%T} * 1024)) ;;
    *G) echo "${value%G}" ;;
    *M) echo $((${value%M} / 1024)) ;;
    *K) echo $((${value%K} / 1024 / 1024)) ;;
    *) echo $((value / 1024 / 1024 / 1024)) ;;
  esac
}

# Whether a package (or its t64 successor, as on Ubuntu 24.04) is installed.
installed() {
  local name status
  for name in "$1" "${1}t64"; do
    status="$(dpkg-query -W -f='${db:Status-Abbrev}' "$name" 2>/dev/null || true)"
    [[ $status == ii* ]] && return 0
  done
  return 1
}

# Checks for the system packages the app needs; installs nothing. Missing ones are listed with the apt command.
check_packages() {
  step "Checking system packages (nothing is installed)"
  # The libgl, libegl and libgles libraries are loaded by OpenCV and MediaPipe; libicu by .NET; openssl makes the
  # certificate the web app's build reads; build-essential compiles Python packages that have no ready build.
  local wanted=(
    ca-certificates curl git unzip build-essential libicu-dev openssl
    libgl1 libegl1 libgles2 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 libfontconfig1
  )
  # Only the tesseract OCR engine uses it.
  if selected tesseract; then wanted+=(tesseract-ocr); fi

  local missing=() package
  for package in "${wanted[@]}"; do installed "$package" || missing+=("$package"); done
  if ((${#missing[@]} == 0)); then
    echo "All present."
  else
    warn "Missing system packages: ${missing[*]}
  This script does not install them. Without them some engines fail to start. To install them:
    sudo apt-get install --no-install-recommends --no-upgrade ${missing[*]}"
  fi
  command -v curl >/dev/null || die "curl is needed to download .NET, uv and the models: sudo apt-get install curl"
  if selected tesseract; then
    local version
    version="$(tesseract --version 2>&1 || true)"
    [[ "$version" == "tesseract 5"* ]] ||
      warn "The tesseract engine needs Tesseract 5 (found: ${version%%$'\n'*}); the app will report it unavailable."
  fi
}

prepare_account() {
  step "Preparing the service account '$APP_USER'"
  if ! id "$APP_USER" >/dev/null 2>&1; then
    ask "Create the system account '$APP_USER' (no login) with its home in $APP_HOME?" ||
      die "The app runs as '$APP_USER'; it cannot be installed without it."
    useradd --system --user-group --create-home --home-dir "$APP_HOME" --shell /usr/sbin/nologin "$APP_USER"
  elif [[ "$(getent passwd "$APP_USER" | cut -d: -f6)" != "$APP_HOME" ]]; then
    # An earlier version gave it a home in the project's .vps folder. (The service is stopped, so this is allowed.)
    if ask "Move the home of the account '$APP_USER' to $APP_HOME (it is $(getent passwd "$APP_USER" | cut -d: -f6) now)?"; then
      usermod --home "$APP_HOME" "$APP_USER"
    fi
  else
    echo "The account '$APP_USER' exists, with its home in $APP_HOME."
  fi
  if [[ ! -d $APP_HOME || "$(stat -c '%U %a' "$APP_HOME")" != "$APP_USER 750" ]] &&
    ask "Create $APP_HOME if needed, owned by '$APP_USER' and closed to other accounts (mode 750)?"; then
    mkdir -p "$APP_HOME"
    chown "$APP_USER:" "$APP_HOME"
    chmod 750 "$APP_HOME"
  fi
  run_as test -r "$ROOT/backend/NidVerify.slnx" ||
    die "The account '$APP_USER' cannot read $ROOT. Let it enter the folders above the project, for example:
  sudo chmod o+x $(dirname "$ROOT")"
  # Packages, build output and models are written inside these folders.
  if ask "Make '$APP_USER' the owner of $ROOT/services, backend and frontend (it installs packages and models there)?"; then
    chown -R "$APP_USER:" "$ROOT/services" "$ROOT/backend" "$ROOT/frontend"
  fi
}

has_sdk10() { "$1" --list-sdks 2>/dev/null | grep '^10\.' >/dev/null; }

# The server's .NET when it has the 10 SDK and the service account can run it; sets DOTNET_DIR.
find_dotnet() {
  local candidate
  candidate="$(command -v dotnet 2>/dev/null || true)"
  [[ -n $candidate ]] || return 1
  candidate="$(readlink -f "$candidate")"
  has_sdk10 "$candidate" && run_as "$candidate" --version >/dev/null 2>&1 || return 1
  DOTNET_DIR="$(dirname "$candidate")"
}

# Whether a node program is recent enough for the web app's build tools (Vite: 20.19+ or 22.12+).
node_recent() {
  "$1" -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||(a===22&&b>=12)||(a===20&&b>=19)?0:1)' \
    2>/dev/null
}

# Places where Node.js may already be, best first: NODE, root's PATH, the system folders, then the folders where
# version managers (nvm, fnm, volta, asdf, mise, n) keep it in the home of the user who ran sudo, which root's PATH
# does not include. Only folders are looked at: starting the user's shell could stop the script at the terminal.
node_candidates() {
  if [[ -n $NODE ]]; then echo "$NODE"; fi
  command -v node 2>/dev/null || true
  printf '%s\n' /usr/local/bin/node /usr/bin/node /snap/bin/node
  compgen -G "/usr/local/n/versions/node/*/bin/node" | sort -V -r || true
  if [[ -n ${SUDO_USER:-} && $SUDO_USER != root ]]; then
    local home pattern
    home="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
    [[ -n $home ]] || return 0
    for pattern in \
      "$home/.nvm/versions/node/*/bin/node" \
      "$home/.local/share/fnm/node-versions/*/installation/bin/node" \
      "$home/.fnm/node-versions/*/installation/bin/node" \
      "$home/.volta/tools/image/node/*/bin/node" \
      "$home/.asdf/installs/nodejs/*/bin/node" \
      "$home/.local/share/mise/installs/node/*/bin/node" \
      "$home/n/n/versions/node/*/bin/node"; do
      compgen -G "$pattern" | sort -V -r || true
    done
    printf '%s\n' "$home/n/bin/node" "$home/.local/bin/node"
  fi
}

# The server's Node.js, preferring a recent enough one; sets NODE_BIN_DIR and NODE_AS_ROOT. npm must be next to it.
find_node() {
  local candidate pass
  for pass in recent any; do
    while IFS= read -r candidate; do
      [[ $candidate == /* && -x $candidate && -x "$(dirname "$candidate")/npm" ]] || continue
      "$candidate" --version >/dev/null 2>&1 || continue
      if [[ $pass == recent ]] && ! node_recent "$candidate"; then continue; fi
      NODE_BIN_DIR="$(dirname "$candidate")"
      if run_as "$candidate" --version >/dev/null 2>&1; then NODE_AS_ROOT=0; else NODE_AS_ROOT=1; fi
      return 0
    done < <(node_candidates)
  done
  return 1
}

install_toolchains() {
  step ".NET 10 SDK"
  if find_dotnet; then
    echo "Using the server's .NET in $DOTNET_DIR."
  elif [[ -x $DOTNET_DIR/dotnet ]] && has_sdk10 "$DOTNET_DIR/dotnet"; then
    echo "Using $DOTNET_DIR."
  else
    echo "No .NET 10 SDK on this server."
    ask "Download the .NET 10 SDK from dot.net (about 200 MB) and install it into $DOTNET_DIR?" ||
      die "The API cannot be built without the .NET 10 SDK. Install it yourself, then run this again."
    retry curl -fsSL -o "$TMP/dotnet-install.sh" https://dot.net/v1/dotnet-install.sh
    retry bash "$TMP/dotnet-install.sh" --channel 10.0 --install-dir "$DOTNET_DIR"
  fi
  # The dotnet command for everyone, unless the server already has one.
  if [[ $DOTNET_DIR == /usr/local/share/dotnet && ! -e /usr/local/bin/dotnet ]] &&
    ask "Create the command /usr/local/bin/dotnet (a link to $DOTNET_DIR/dotnet)?"; then
    ln -s "$DOTNET_DIR/dotnet" /usr/local/bin/dotnet
  fi

  # Node.js is never installed: the server's own builds the web app, which is skipped when there is none.
  step "Node.js (not installed; the server's own is used)"
  if find_node; then
    echo "Using the server's Node.js $("$NODE_BIN_DIR/node" --version) in $NODE_BIN_DIR."
    if ((NODE_AS_ROOT)); then
      echo "The '$APP_USER' account cannot run it there, so the web app is built as root."
    fi
    node_recent "$NODE_BIN_DIR/node" ||
      warn "The web app's build tools need Node.js 20.19+ or 22.12+; the build may fail with this version."
  else
    NODE_BIN_DIR=""
    warn "No Node.js with npm found; the web app is not built. Build it later with: cd frontend && npm ci && npm run build"
  fi

  step "uv"
  if [[ -x $UV_BIN ]]; then
    echo "Using $UV_BIN."
  else
    ask "Download uv from astral.sh and install it as $UV_BIN?" ||
      die "The Python packages cannot be installed without uv. Install it as $UV_BIN, then run this again."
    retry curl -fsSL -o "$TMP/uv-install.sh" https://astral.sh/uv/install.sh
    retry env UV_INSTALL_DIR="$(dirname "$UV_BIN")" UV_NO_MODIFY_PATH=1 sh "$TMP/uv-install.sh"
  fi
}

install_python_service() {
  local dir="$ROOT/services/$1" mode="$TMP/$1.txt"
  cd "$dir"
  # Start afresh if the environment is broken (copied from another computer), built for another PyTorch, or made
  # with a Python from somewhere else (an earlier version of this script kept it in the project's .vps folder).
  if [[ "$(cat .venv/.torch-build 2>/dev/null || true)" != "$TORCH" ]] ||
    ! grep -q "^home = $APP_HOME/" .venv/pyvenv.cfg 2>/dev/null ||
    ! run_as .venv/bin/python -c '' 2>/dev/null; then
    rm -rf .venv
    retry run_as uv venv --quiet --python "$PYTHON_VERSION" .venv
    echo "$TORCH" | run_as tee .venv/.torch-build >/dev/null
  fi

  # The lock files pull several GB of NVIDIA libraries on Linux. Install the same locked versions,
  # but with the CPU build of PyTorch and without those libraries.
  # Packages the lock file takes from another index than PyPI (PaddlePaddle's Linux arm64 build, for Jonaki) are
  # installed from that index on their own: the exported list does not say where they come from.
  local others="$TMP/$1-other-index.txt" name version index skip='^(nvidia-|cuda-|triton==)'
  awk '/^\[\[package\]\]/ { name = ""; version = "" }
    /^name = / { gsub(/"/, "", $3); name = $3 }
    /^version = / { gsub(/"/, "", $3); version = $3 }
    /^source = \{ registry = "/ && !/pypi\.org/ { split($0, part, "\""); print name, version, part[2] }' uv.lock >"$others"
  while read -r name version index; do skip="$skip|^$name=="; done <"$others"
  run_as uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header |
    grep -Ev "$skip" >"$mode"
  chmod 644 "$mode"
  retry run_as uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r "$mode"
  while read -r name version index; do
    retry run_as uv pip install --python .venv/bin/python --no-deps --index-url "$index" "$name==$version"
  done <"$others"
  cd "$ROOT"
}

install_python() {
  local entry name folder installed=" "
  for entry in "${PYTHON_FOLDERS[@]}"; do
    IFS=: read -r name folder <<<"$entry"
    skipped "$name" && continue
    # qwen3-vl and qwen3-vl-4b share one folder: install it once.
    [[ $installed == *" $folder "* ]] && continue
    installed="$installed$folder "
    step "Installing Python packages: $name"
    ask "Install the Python packages of $name into services/$folder/.venv (CPU PyTorch; can be several GB)?" || continue
    install_python_service "$folder"
  done
}

# Asks an engine worker to download its model files: one JSON request on stdin, the answer on stdout. Any further
# arguments are NAME=value settings for the worker (engine_env).
download() {
  local folder="$1" answer
  answer="$(cd "$ROOT/services/$folder" && echo '{"command": "download"}' | run_as env "${@:2}" .venv/bin/python -m app.cli)" || {
    echo "$answer" >&2
    return 1
  }
  echo "$answer" | cut -c1-300
}

# Whether an engine worker has its model files already (its health command, which never uses the network).
models_present() {
  local answer
  answer="$(cd "$ROOT/services/$1" && echo '{"command": "health"}' | run_as env "${@:2}" .venv/bin/python -m app.cli 2>/dev/null)" ||
    return 1
  [[ $answer == *'"ok": true'* ]]
}

download_models() {
  if selected tesseract; then
    step "Downloading Tesseract language models"
    local tessdata="$ROOT/services/ocr-tesseract/tessdata"
    if [[ -s $tessdata/eng.traineddata && -s $tessdata/ben.traineddata && -s $tessdata/osd.traineddata ]]; then
      echo "Already downloaded."
    else
      if ask "Download the Tesseract language files into services/ocr-tesseract/tessdata?"; then
        retry run_as bash "$ROOT/services/ocr-tesseract/scripts/fetch-tessdata.sh"
      fi
    fi
  fi

  local entry name folder
  for entry in "${PYTHON_FOLDERS[@]}"; do
    IFS=: read -r name folder <<<"$entry"
    [[ $name == nidverify ]] && continue
    skipped "$name" && continue
    step "Downloading the $name models"
    if [[ ! -x $ROOT/services/$folder/.venv/bin/python ]]; then
      warn "Skipped: the Python packages of $name are not installed."
      continue
    fi
    # A gated model (Jonaki 3) needs a token; without one, the rest of the install goes on.
    if [[ $name == jonaki && -z ${HF_TOKEN:-} ]] && ! models_present "$folder"; then
      warn "Skipped: Jonaki 3 is gated on Hugging Face. Ask for access at https://huggingface.co/islamsidratul/jonaki-bangla-ocr-v3, create a read token at https://huggingface.co/settings/tokens, then run this again with HF_TOKEN=hf_... after sudo. Until then the app reports Jonaki as not downloaded."
      continue
    fi
    ask "Download the $name models into services/$folder/models (several GB for the large models; files already there are kept)?" ||
      continue
    # shellcheck disable=SC2046 # engine_env gives NAME=value words; it selects the model of a shared folder
    retry download "$folder" $(engine_env "$name")
  done
}

# services/.env (which engines are installed) and the API's .env (which models each request runs). Existing files
# are kept, so changes made on the server stay; OCR_ENGINES given on the command line replaces their OCR_ENGINES.
configure_api() {
  step "Settings: services/.env, the API's .env and frontend/.env"
  if ! ask "Write the settings: create the missing .env files from .env.example, with OCR_ENGINES=${SELECTED// /,} (existing files are kept, except OCR_ENGINES when given on the command line)?"; then
    return 0
  fi
  save_engines
  sync_api_env "$ENV_FILE"
  # Not used on a server, where your web server forwards /api; made so that the web app builds as elsewhere.
  frontend_env
  chown "$APP_USER:" "$SERVICES_ENV" "$ENV_FILE" "$ROOT/frontend/.env"
  chmod 640 "$ENV_FILE"
  echo "OCR engines to install: $(env_value "$SERVICES_ENV" OCR_ENGINES)   (services/.env)"
  echo "Run by each request:   $(env_value "$ENV_FILE" OCR_ENGINES)   (backend/NidVerify.Api/.env)"
}

build_dotnet() {
  step "Building the NID API"
  ask "Build the API (dotnet build -c Release, into backend/NidVerify.Api/bin)?" || return 0
  retry run_as dotnet build "$ROOT/backend/NidVerify.Api/NidVerify.Api.csproj" -c Release --nologo -v quiet \
    -nodeReuse:false -p:UseSharedCompilation=false
}

build_frontend() {
  step "Building the web app"
  if [[ -z $NODE_BIN_DIR ]]; then
    echo "Skipped: no Node.js on this server (see above)."
    return 0
  fi
  ask "Build the web app (npm ci, then npm run build, into frontend/dist)?" || return 0
  cd "$ROOT/frontend"
  # vite.config.ts reads these files even for a build. Your web server uses its own certificate.
  if [[ ! -f .cert/key.pem || ! -f .cert/cert.pem ]]; then
    run_as mkdir -p .cert
    run_as openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=localhost \
      -keyout .cert/key.pem -out .cert/cert.pem 2>/dev/null
  fi
  local npm_as=(run_as)
  if ((NODE_AS_ROOT)); then
    # npm runs install scripts as the owner of the folder, so root owns it during the build.
    chown -R root: "$ROOT/frontend"
    npm_as=(env "PATH=$NODE_BIN_DIR:/usr/local/bin:/usr/bin:/bin" HOME=/root)
  fi
  retry "${npm_as[@]}" npm ci --no-audit --no-fund
  "${npm_as[@]}" npm run build
  if ((NODE_AS_ROOT)); then chown -R "$APP_USER:" "$ROOT/frontend"; fi
  # nginx serves the build where it is.
  chmod -R a+rX "$WEB_DIR"
  if id www-data >/dev/null 2>&1 && ! runuser -u www-data -- test -r "$WEB_DIR/index.html"; then
    warn "The web server account www-data cannot read $WEB_DIR. Let it enter the folders above the project:
  sudo chmod o+x $(dirname "$ROOT")"
  fi
  cd "$ROOT"
}

# write_unit <name> <working folder> <command> [VARIABLE=value ...]
write_unit() {
  local name="$1" dir="$2" command="$3" variable
  shift 3
  {
    cat <<EOF
[Unit]
Description=NID Verify: $name
After=network.target
PartOf=nidverify.target

[Service]
User=$APP_USER
WorkingDirectory=$dir
ExecStart=$command
Restart=on-failure
RestartSec=10
NoNewPrivileges=true
PrivateTmp=true
# Share the server: at most MEMORY_MAX for the API and every engine it starts, less CPU and disk time than other
# services when they are busy, and the first to be stopped if the server runs out of memory.
MemoryMax=$MEMORY_MAX
CPUWeight=50
IOWeight=50
Nice=10
OOMScoreAdjust=500
EOF
    for variable in "$@"; do echo "Environment=$variable"; done
    cat <<EOF

[Install]
WantedBy=nidverify.target
EOF
  } >"$UNIT_DIR/nidverify-$name.service"
}

install_services() {
  step "Creating and starting the systemd service"
  local name old=""
  for name in $OLD_SERVICES; do
    [[ -e $UNIT_DIR/nidverify-$name.service ]] && old="$old nidverify-$name"
  done
  if [[ -n $old ]] && ask "Stop, disable and delete the services of an earlier version:$old?"; then
    for name in $OLD_SERVICES; do
      systemctl disable --quiet --now "nidverify-$name.service" 2>/dev/null || true
      rm -f "$UNIT_DIR/nidverify-$name.service"
    done
  fi

  if ! ask "Write $UNIT_DIR/nidverify-api.service and nidverify.target (MemoryMax=$MEMORY_MAX, lower CPU and disk priority) and turn them on at boot?"; then
    if [[ -e $UNIT_DIR/nidverify-api.service ]] && ask "Start the service that is already there?"; then
      systemctl start nidverify.target
      STARTED=1
    fi
    return 0
  fi

  # The engines inherit the API's environment. They default to the CPU too; this keeps an old environment file
  # from changing it. A variable set here wins over the same line in .env. The memory limit lets the app skip
  # engines that would not fit instead of being stopped while reading.
  local memory=()
  if [[ -n $LIMIT_GB ]]; then memory=("NIDVERIFY_MACHINE_MEMORY_GB=$LIMIT_GB"); fi
  write_unit api "$ROOT/backend/NidVerify.Api" \
    "$DOTNET_DIR/dotnet $ROOT/backend/NidVerify.Api/bin/Release/net10.0/NidVerify.Api.dll --urls http://127.0.0.1:$API_PORT" \
    "HOME=$APP_HOME" "DOTNET_ROOT=$DOTNET_DIR" DOTNET_CLI_TELEMETRY_OPTOUT=1 ASPNETCORE_ENVIRONMENT=Production \
    "PYTHON_TIMEOUT_SECONDS=$ENGINE_TIMEOUT" "PATH=/usr/local/bin:/usr/bin:/bin" ${memory[@]+"${memory[@]}"} \
    HF_HUB_DISABLE_TELEMETRY=1 EASYOCR_GPU=false PADDLEOCR_VL_DEVICE=cpu GLM_OCR_DEVICE=cpu QWEN3VL_DEVICE=cpu MINERU_DEVICE=cpu \
    CHANDRA_BACKEND=hf

  cat >"$UNIT_DIR/nidverify.target" <<UNIT
[Unit]
Description=NID Verify
Wants=nidverify-api.service

[Install]
WantedBy=multi-user.target
UNIT

  systemctl daemon-reload
  systemctl enable --quiet nidverify.target nidverify-api.service
  if ask "Start the app now (systemctl restart nidverify.target)?"; then
    systemctl restart nidverify.target
    STARTED=1
  fi
}

# Prints an nginx site to adapt and add to your own setup. Nothing in /etc/nginx is changed.
print_nginx_example() {
  cat <<EOF
# NID Verify: an example nginx site. Nothing in /etc/nginx was changed. Adapt it (host name, certificate), save it
# as /etc/nginx/sites-available/nidverify, then:
#   sudo ln -s /etc/nginx/sites-available/nidverify /etc/nginx/sites-enabled/
#   sudo nginx -t && sudo systemctl reload nginx
#
# The web app must be served at the root of its own host name (it is built for /). Use HTTPS: the browser allows
# the camera (live check) only on HTTPS pages. The app has no login of its own; it handles ID cards, so restrict who
# can reach it (auth_basic below, a VPN, or an allow list).

server {
    listen 443 ssl;
    listen [::]:443 ssl;
    server_name nid.example.com;                                  # your host name

    ssl_certificate     /etc/letsencrypt/live/nid.example.com/fullchain.pem;   # your certificate
    ssl_certificate_key /etc/letsencrypt/live/nid.example.com/privkey.pem;

    # auth_basic "NID Verify";
    # auth_basic_user_file /etc/nginx/nidverify.htpasswd;        # sudo htpasswd -c /etc/nginx/nidverify.htpasswd admin

    root $WEB_DIR;
    client_max_body_size 32m;

    location / {
        try_files \$uri \$uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:$API_PORT;
        # The API accepts only local host names.
        proxy_set_header Host localhost;
        proxy_set_header Authorization "";
        proxy_http_version 1.1;
        # ID cards and face pictures must not be written to temporary files.
        proxy_request_buffering off;
        proxy_max_temp_file_size 0;
        # Reading a card with a large model on a CPU can take many minutes.
        proxy_read_timeout 3600s;
        proxy_send_timeout 600s;
    }
}
EOF
}

check_health() {
  step "Waiting for the API and its engines to report ready"
  if ((!STARTED)); then
    echo "Skipped: the app was not started."
    return 0
  fi
  local url="http://127.0.0.1:$API_PORT/api/health" deadline=$((SECONDS + START_TIMEOUT)) answer=""
  until answer="$(curl -fsS --max-time 180 "$url" 2>/dev/null)" && grep -q '"ok":true' <<<"$answer"; do
    if ((SECONDS >= deadline)); then
      echo "$answer" | cut -c1-2000
      echo
      journalctl -u nidverify-api -n 30 --no-pager || true
      die "The API or one of the engines its .env selects is not ready (see above)."
    fi
    sleep 10
  done
  echo "  ok      API and every selected engine"
}

summary() {
  step "Example nginx site (not installed)"
  print_nginx_example
  step "Done"
  cat <<EOF
API:       http://127.0.0.1:$API_PORT/api  (only on this server; do not open port $API_PORT in the firewall)
Web app:   $WEB_DIR  (static files)
nginx:     not changed. To publish the app, adapt the example above and add it to your nginx.

Status:    systemctl status nidverify-api
Logs:      journalctl -u nidverify-api -f        (the engines' logs appear here too)
Models:    $ROOT/backend/NidVerify.Api/.env, then: sudo systemctl restart nidverify.target
Install:   $ROOT/services/.env lists the installed OCR engines; after adding one, run this script again.
Restart:   sudo systemctl restart nidverify.target
Stop:      sudo systemctl stop nidverify.target
Limits:    MemoryMax=$MEMORY_MAX, lower CPU and disk priority (change with MEMORY_MAX=..., then run this again)

Installed: services/*/.venv and services/*/models (each engine's packages and models)
           $APP_HOME (Python 3.12 and caches), $UV_BIN, .NET in $DOTNET_DIR

This is a research prototype: do not use it for real identity decisions.
EOF
  local place old="" nginx_left=0
  for place in $OLD_PLACES; do
    [[ -e $place || -L $place ]] || continue
    old="$old $place"
    if [[ $place == /etc/nginx/* ]]; then nginx_left=1; fi
  done
  if [[ -n $old ]]; then
    echo "
Left by an earlier version and no longer used (delete them to free space):
  sudo rm -rf$old"
    if ((nginx_left)); then echo "  then: sudo nginx -t && sudo systemctl reload nginx"; fi
  fi
}

main() {
  preflight
  cd "$ROOT"
  check_packages
  # Free memory for the install; the API is started again at the end.
  if systemctl is-active --quiet nidverify.target nidverify-api.service 2>/dev/null &&
    ask "Stop the running NID Verify service during the install (frees memory; it is started again at the end)?"; then
    systemctl stop nidverify.target
  fi
  prepare_account
  install_toolchains
  # Before the long installs, so both .env files exist even if a later step fails.
  configure_api
  install_python
  download_models
  build_dotnet
  build_frontend
  install_services
  check_health
  summary
}

main
