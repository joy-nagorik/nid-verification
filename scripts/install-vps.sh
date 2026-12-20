#!/usr/bin/env bash
# Installs NID Verify on a Linux server that already runs other services: the missing system packages, the Python
# package and the engines and models chosen in services/.env, the API and the web app, and one systemd service that
# keeps the API running on 127.0.0.1. Only the API runs as a service; it runs the engines as commands per request.
#
# It does not configure nginx or any other web server, and it does not open ports. It writes an example nginx site to
# .vps/nginx-example.conf for you to add to your own setup. It uses the Node.js already on the server.
#
# Everything it downloads or builds stays in the project folder: each engine's environment and models in its
# services/<engine>/ folder (.venv, models), and uv, Python, the package caches, the built web app and, if the server
# has no .NET 10 SDK, .NET under .vps/. Outside the project it only installs missing system packages (apt, never
# upgrading installed ones), creates the service account and writes /etc/systemd/system/nidverify-api.service and
# nidverify.target. The service has memory and CPU limits, so it cannot starve the other services.
#
# Supported: Ubuntu 24.04 or newer, Debian 12 or newer, on x86_64 or arm64, with systemd.
#
# Usage, from the project folder, wherever you cloned it (the service account must be able to enter it: under /root
# it fails; under /home/<you>, run "sudo chmod o+x /home/<you>" first):
#   sudo bash scripts/install-vps.sh
#   sudo OCR_ENGINES=paddleocr-vl,mineru MEMORY_MAX=10G bash scripts/install-vps.sh
#
# It is safe to run again, for example after "git pull". Pass the same settings each time.
#
# Settings (environment variables, put after sudo):
#   OCR_ENGINES        OCR engines to install, comma-separated, from: tesseract easyocr paddleocr-vl glm-ocr mineru
#                      chandra. Default: OCR_ENGINES in services/.env (made from services/.env.example on the first
#                      run). Given here, it is written into services/.env and the API's .env. Only these engines are
#                      installed, so after adding one to services/.env, run this script again. The face and
#                      image-quality models are always installed. The API's .env chooses what each request runs.
#   NODE               path of the node program to use. By default the script finds the server's Node.js itself:
#                      on root's PATH, in /usr/local/bin or /usr/bin, or the one of the user who ran sudo (nvm, fnm,
#                      volta, n). Only when there is none does it install a private Node.js 22 into .vps/node.
#   INSTALL_NODE       1 installs a private Node.js 22 into .vps/node even when the server has one
#   API_PORT           port of the API on 127.0.0.1 (default: 5198)
#   MEMORY_MAX         memory limit of the API and its engines, as systemd takes it: 10G, 75% (default) or infinity.
#                      Engines that need more are skipped; a request that goes over is stopped, not other services.
#   APP_USER           account that runs the API (default: nidverify, created if missing)
#   ENGINE_TIMEOUT     seconds the API waits for one Python command (default: 900)
#   START_TIMEOUT      seconds to wait for the API and its engines to report ready (default: 900)
# Started as "sh script.sh": run again with bash, which the rest of the script needs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -Eeuo pipefail
umask 022

# Every model runs on the CPU, so PyTorch is always the CPU build, even on a server with a GPU.
TORCH=cpu
NODE="${NODE:-}"
INSTALL_NODE="${INSTALL_NODE:-0}"
API_PORT="${API_PORT:-5198}"
MEMORY_MAX="${MEMORY_MAX:-75%}"
APP_USER="${APP_USER:-nidverify}"
ENGINE_TIMEOUT="${ENGINE_TIMEOUT:-900}"
START_TIMEOUT="${START_TIMEOUT:-900}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Everything this script downloads or builds, apart from what goes into services/, frontend/ and backend/.
INSTALL_DIR="$ROOT/.vps"
# .NET and Node.js: the server's own when suitable (set by find_dotnet and find_node), else these private copies.
DOTNET_DIR="$INSTALL_DIR/dotnet"
NODE_DIR="$INSTALL_DIR/node"
NODE_BIN_DIR="$NODE_DIR/bin"
# 1 when the service account cannot run that Node.js (it is in a private home folder): the web app is then built
# as root, which can, and its files are given back to the service account.
NODE_AS_ROOT=0
UV_DIR="$INSTALL_DIR/uv"
# The service account's home: Python (installed by uv) and the uv, npm and NuGet caches. Models are not here:
# each engine keeps them in services/<engine>/models.
APP_HOME="$INSTALL_DIR/home"
WEB_DIR="$INSTALL_DIR/web"
NGINX_EXAMPLE="$INSTALL_DIR/nginx-example.conf"
UNIT_DIR=/etc/systemd/system
# Left by earlier versions of this script, which installed outside the project and configured nginx. They are not
# removed automatically; the summary lists what is still there.
OLD_PLACES="/opt/dotnet /opt/node /opt/uv /var/www/nidverify /var/lib/nidverify /etc/nidverify
/etc/nginx/nidverify.htpasswd /etc/nginx/sites-enabled/nidverify /etc/nginx/sites-available/nidverify"
PYTHON_VERSION=3.12

ENV_FILE="$ROOT/backend/NidVerify.Api/.env"
# Which engines to install: OCR_ENGINES in services/.env, or given on the command line.
source "$ROOT/scripts/lib/engines.sh"
select_engines || exit 1
# name:folder under services/. Each has its own environment; nidverify is the package the API runs.
PYTHON_FOLDERS=(
  nidverify:nidverify
  easyocr:ocr-easyocr
  paddleocr-vl:ocr-paddleocr-vl
  glm-ocr:ocr-glm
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
    PATH="$UV_DIR:$DOTNET_DIR:$NODE_BIN_DIR:/usr/local/bin:/usr/bin:/bin" \
    DOTNET_ROOT="$DOTNET_DIR" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 \
    UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300 HF_HUB_DISABLE_TELEMETRY=1 \
    "$@"
}

preflight() {
  step "Checking this server"
  [[ $EUID == 0 ]] || die "Run it as root: sudo bash scripts/install-vps.sh (put settings after sudo, for example
  sudo OCR_ENGINES=paddleocr-vl,mineru bash scripts/install-vps.sh)."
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
    x86_64) NODE_ARCH=x64 ;;
    aarch64) NODE_ARCH=arm64 ;;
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
  [[ "$INSTALL_NODE" == 0 || "$INSTALL_NODE" == 1 ]] || die "INSTALL_NODE must be 0 or 1."

  # The API's port must be free, unless this app already listens on it.
  if [[ -n "$(ss -H -ltn "sport = :$API_PORT" 2>/dev/null)" ]] &&
    ! systemctl is-active --quiet nidverify-api.service 2>/dev/null; then
    die "Port $API_PORT is already used by another program (see: sudo ss -ltnp 'sport = :$API_PORT').
  Choose another one, for example: sudo API_PORT=5298 bash scripts/install-vps.sh"
  fi

  # Rough sizes in GB: packages plus models.
  local disk=12 disk_gb
  skipped easyocr || disk=$((disk + 3))
  skipped paddleocr-vl || disk=$((disk + 4))
  skipped glm-ocr || disk=$((disk + 5))
  skipped mineru || disk=$((disk + 5))
  skipped chandra || disk=$((disk + 13))
  disk_gb=$(($(df -Pk "$ROOT" | awk 'NR==2 {print $4}') / 1024 / 1024))
  ((disk_gb >= disk)) ||
    warn "$disk_gb GB of disk is free; a first install needs about $disk GB. Reruns need much less."

  RAM_GB=$((($(awk '/^MemTotal/ {print $2}' /proc/meminfo) + 524288) / 1024 / 1024))
  LIMIT_GB="$(memory_limit_gb)"
  echo "Memory: $RAM_GB GB in this server; the app may use ${LIMIT_GB:-all of it}${LIMIT_GB:+ GB} (MEMORY_MAX=$MEMORY_MAX)."
  local need=0 name
  for name in $SELECTED; do
    case "$name" in
      easyocr) ((need < 14)) && need=14 ;;
      paddleocr-vl) ((need < 7)) && need=7 ;;
      glm-ocr) ((need < 8)) && need=8 ;;
      mineru) ((need < 5)) && need=5 ;;
      chandra) ((need < 24)) && need=24 ;;
    esac
  done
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

install_packages() {
  step "Installing missing system packages"
  export DEBIAN_FRONTEND=noninteractive
  # The libgl, libegl and libgles libraries are loaded by OpenCV and MediaPipe; libicu by .NET; openssl makes the
  # certificate the web app's build reads; build-essential compiles Python packages that have no ready build.
  local wanted=(
    ca-certificates curl git unzip build-essential libicu-dev openssl
    libgl1 libegl1 libgles2 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 libfontconfig1
  )
  if ((INSTALL_NODE)); then wanted+=(xz-utils); fi
  # Only the tesseract OCR engine uses it.
  if selected tesseract; then wanted+=(tesseract-ocr); fi

  local missing=() package
  for package in "${wanted[@]}"; do installed "$package" || missing+=("$package"); done
  if ((${#missing[@]} == 0)); then
    echo "All installed."
  else
    echo "Installing: ${missing[*]}"
    apt-get update -q
    # --no-upgrade: a package that is already installed is left at its version.
    apt-get install -y -q --no-install-recommends --no-upgrade "${missing[@]}"
  fi
  if selected tesseract; then
    local version
    version="$(tesseract --version 2>&1)"
    [[ "$version" == "tesseract 5"* ]] || die "Tesseract 5 is needed. Found: ${version%%$'\n'*}"
  fi
}

prepare_account() {
  step "Preparing the service account '$APP_USER'"
  id "$APP_USER" >/dev/null 2>&1 ||
    useradd --system --user-group --no-create-home --home-dir "$APP_HOME" --shell /usr/sbin/nologin "$APP_USER"
  # An account made by an earlier version keeps its home in /etc/passwd; HOME is set to APP_HOME wherever it runs.
  mkdir -p "$APP_HOME"
  chown "$APP_USER:" "$APP_HOME"
  chmod 750 "$APP_HOME"
  run_as test -r "$ROOT/backend/NidVerify.slnx" ||
    die "The account '$APP_USER' cannot read $ROOT. Let it enter the folders above the project, for example:
  sudo chmod o+x $(dirname "$ROOT")"
  # Packages, build output and models are written inside these folders.
  chown -R "$APP_USER:" "$ROOT/services" "$ROOT/backend" "$ROOT/frontend"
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

# Places where Node.js may already be, best first: NODE, root's PATH, the system folders, then the Node.js of the
# user who ran sudo, which root's PATH does not include (nvm, fnm, volta and n install into the home folder).
node_candidates() {
  if [[ -n $NODE ]]; then echo "$NODE"; fi
  command -v node 2>/dev/null || true
  printf '%s\n' /usr/local/bin/node /usr/bin/node /snap/bin/node
  if [[ -n ${SUDO_USER:-} && $SUDO_USER != root ]]; then
    local home
    home="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
    # The user's own interactive shell knows where nvm and the like put node.
    timeout 20 runuser -u "$SUDO_USER" -- bash -ic 'command -v node' </dev/null 2>/dev/null | tail -n 1 || true
    if [[ -n $home ]]; then
      compgen -G "$home/.nvm/versions/node/*/bin/node" | sort -V -r || true
      compgen -G "$home/.local/share/fnm/node-versions/*/installation/bin/node" | sort -V -r || true
      printf '%s\n' "$home/.volta/bin/node" "$home/n/bin/node" "$home/.local/bin/node"
    fi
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

install_private_node() {
  local base=https://nodejs.org/dist/latest-v22.x file
  # The archive is .tar.xz.
  command -v xz >/dev/null || apt-get install -y -q --no-install-recommends --no-upgrade xz-utils
  retry curl -fsSL -o "$TMP/SHASUMS256.txt" "$base/SHASUMS256.txt"
  file="$(grep -o "node-v[0-9.]*-linux-$NODE_ARCH\.tar\.xz" "$TMP/SHASUMS256.txt")"
  retry curl -fL -o "$TMP/$file" "$base/$file"
  (cd "$TMP" && grep " $file\$" SHASUMS256.txt | sha256sum -c -)
  rm -rf "$NODE_DIR"
  mkdir -p "$NODE_DIR"
  tar -xJf "$TMP/$file" -C "$NODE_DIR" --strip-components=1 --no-same-owner
}

install_toolchains() {
  step ".NET 10 SDK"
  if [[ -x $INSTALL_DIR/dotnet/dotnet ]] && has_sdk10 "$INSTALL_DIR/dotnet/dotnet"; then
    DOTNET_DIR="$INSTALL_DIR/dotnet"
    echo "Using $DOTNET_DIR (installed by an earlier run)."
  elif find_dotnet; then
    echo "Using the server's .NET in $DOTNET_DIR."
  else
    echo "No .NET 10 SDK on this server; installing one into $INSTALL_DIR/dotnet."
    DOTNET_DIR="$INSTALL_DIR/dotnet"
    retry curl -fsSL -o "$TMP/dotnet-install.sh" https://dot.net/v1/dotnet-install.sh
    retry bash "$TMP/dotnet-install.sh" --channel 10.0 --install-dir "$DOTNET_DIR"
  fi

  step "Node.js"
  if ((INSTALL_NODE == 0)) && find_node; then
    echo "Using the server's Node.js $("$NODE_BIN_DIR/node" --version) in $NODE_BIN_DIR."
    if ((NODE_AS_ROOT)); then
      echo "The '$APP_USER' account cannot run it there, so the web app is built as root."
    fi
    node_recent "$NODE_BIN_DIR/node" ||
      warn "The web app's build tools need Node.js 20.19+ or 22.12+; the build may fail with this version. If it
  does, update Node.js, or run with INSTALL_NODE=1 to use a private Node.js 22 for this app only."
  elif [[ -x $NODE_DIR/bin/node ]] && node_recent "$NODE_DIR/bin/node"; then
    NODE_BIN_DIR="$NODE_DIR/bin"
    echo "Using $NODE_BIN_DIR (installed by an earlier run)."
  else
    if ((INSTALL_NODE)); then
      echo "INSTALL_NODE=1: installing Node.js 22 into $NODE_DIR."
    else
      echo "No Node.js on this server; installing Node.js 22 into $NODE_DIR for this app only."
    fi
    install_private_node
    NODE_BIN_DIR="$NODE_DIR/bin"
  fi

  step "uv"
  if [[ -x $UV_DIR/uv ]]; then
    echo "Using $UV_DIR."
  else
    retry curl -fsSL -o "$TMP/uv-install.sh" https://astral.sh/uv/install.sh
    retry env UV_INSTALL_DIR="$UV_DIR" UV_NO_MODIFY_PATH=1 sh "$TMP/uv-install.sh"
  fi
}

install_python_service() {
  local dir="$ROOT/services/$1" mode="$TMP/$1.txt"
  cd "$dir"
  # Start afresh if the environment is broken (copied from another computer), built for another PyTorch, or made
  # with a Python outside the project (an earlier version of this script installed it in /var/lib).
  if [[ "$(cat .venv/.torch-build 2>/dev/null || true)" != "$TORCH" ]] ||
    ! grep -q "^home = $APP_HOME/" .venv/pyvenv.cfg 2>/dev/null ||
    ! run_as .venv/bin/python -c '' 2>/dev/null; then
    rm -rf .venv
    retry run_as uv venv --quiet --python "$PYTHON_VERSION" .venv
    echo "$TORCH" | run_as tee .venv/.torch-build >/dev/null
  fi

  # The lock files pull several GB of NVIDIA libraries on Linux. Install the same locked versions,
  # but with the CPU build of PyTorch and without those libraries.
  run_as uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header |
    grep -Ev '^(nvidia-|cuda-|triton==)' >"$mode"
  chmod 644 "$mode"
  retry run_as uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r "$mode"
  cd "$ROOT"
}

install_python() {
  local entry name folder
  for entry in "${PYTHON_FOLDERS[@]}"; do
    IFS=: read -r name folder <<<"$entry"
    skipped "$name" && continue
    step "Installing Python packages: $name"
    install_python_service "$folder"
  done
}

# Asks an engine worker to download its model files: one JSON request on stdin, the answer on stdout.
download() {
  local folder="$1" answer
  answer="$(cd "$ROOT/services/$folder" && echo '{"command": "download"}' | run_as .venv/bin/python -m app.cli)" || {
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
      retry run_as bash "$ROOT/services/ocr-tesseract/scripts/fetch-tessdata.sh"
    fi
  fi

  local entry name folder
  for entry in "${PYTHON_FOLDERS[@]}"; do
    IFS=: read -r name folder <<<"$entry"
    [[ $name == nidverify ]] && continue
    skipped "$name" && continue
    step "Downloading the $name models (several GB for the large models; this can take a long time)"
    retry download "$folder"
  done
}

# services/.env (which engines are installed) and the API's .env (which models each request runs). Existing files
# are kept, so changes made on the server stay; OCR_ENGINES given on the command line replaces their OCR_ENGINES.
configure_api() {
  step "Settings: services/.env, the API's .env and frontend/.env"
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
  retry run_as dotnet build "$ROOT/backend/NidVerify.Api/NidVerify.Api.csproj" -c Release --nologo -v quiet \
    -nodeReuse:false -p:UseSharedCompilation=false
}

build_frontend() {
  step "Building the web app"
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
    npm_as=(env "PATH=$NODE_BIN_DIR:/usr/local/bin:/usr/bin:/bin" HOME=/root "npm_config_cache=$INSTALL_DIR/npm-cache")
  fi
  retry "${npm_as[@]}" npm ci --no-audit --no-fund
  "${npm_as[@]}" npm run build
  if ((NODE_AS_ROOT)); then chown -R "$APP_USER:" "$ROOT/frontend"; fi
  rm -rf "$WEB_DIR"
  mkdir -p "$WEB_DIR"
  cp -R dist/. "$WEB_DIR/"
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
  local name
  for name in $OLD_SERVICES; do
    systemctl disable --quiet --now "nidverify-$name.service" 2>/dev/null || true
    rm -f "$UNIT_DIR/nidverify-$name.service"
  done

  # The engines inherit the API's environment. They default to the CPU too; this keeps an old environment file
  # from changing it. A variable set here wins over the same line in .env. The memory limit lets the app skip
  # engines that would not fit instead of being stopped while reading.
  local memory=()
  if [[ -n $LIMIT_GB ]]; then memory=("NIDVERIFY_MACHINE_MEMORY_GB=$LIMIT_GB"); fi
  write_unit api "$ROOT/backend/NidVerify.Api" \
    "$DOTNET_DIR/dotnet $ROOT/backend/NidVerify.Api/bin/Release/net10.0/NidVerify.Api.dll --urls http://127.0.0.1:$API_PORT" \
    "HOME=$APP_HOME" "DOTNET_ROOT=$DOTNET_DIR" DOTNET_CLI_TELEMETRY_OPTOUT=1 ASPNETCORE_ENVIRONMENT=Production \
    "PYTHON_TIMEOUT_SECONDS=$ENGINE_TIMEOUT" "PATH=/usr/local/bin:/usr/bin:/bin" ${memory[@]+"${memory[@]}"} \
    HF_HUB_DISABLE_TELEMETRY=1 EASYOCR_GPU=false PADDLEOCR_VL_DEVICE=cpu GLM_OCR_DEVICE=cpu MINERU_DEVICE=cpu \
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
  systemctl restart nidverify.target
}

# An nginx site to adapt and add to your own setup. Nothing in /etc/nginx is changed.
write_nginx_example() {
  step "Writing an example nginx site (not installed)"
  cat >"$NGINX_EXAMPLE" <<EOF
# NID Verify: an example nginx site, written by scripts/install-vps.sh. It is NOT installed or enabled; nothing
# in /etc/nginx was changed. Adapt it (host name, certificate), then add it to your nginx setup, for example:
#   sudo cp $NGINX_EXAMPLE /etc/nginx/sites-available/nidverify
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
  chmod 644 "$NGINX_EXAMPLE"
  echo "$NGINX_EXAMPLE"
}

check_health() {
  step "Waiting for the API and its engines to report ready"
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
  local private=""
  if [[ $DOTNET_DIR == "$INSTALL_DIR"/* ]]; then private="$private, .NET"; fi
  if [[ $NODE_BIN_DIR == "$INSTALL_DIR"/* ]]; then private="$private, Node.js"; fi
  step "Done"
  cat <<EOF
API:       http://127.0.0.1:$API_PORT/api  (only on this server; do not open port $API_PORT in the firewall)
Web app:   $WEB_DIR  (static files)
nginx:     not changed. To publish the app, adapt and add $NGINX_EXAMPLE

Status:    systemctl status nidverify-api
Logs:      journalctl -u nidverify-api -f        (the engines' logs appear here too)
Models:    $ROOT/backend/NidVerify.Api/.env, then: sudo systemctl restart nidverify.target
Install:   $ROOT/services/.env lists the installed OCR engines; after adding one, run this script again.
Restart:   sudo systemctl restart nidverify.target
Stop:      sudo systemctl stop nidverify.target
Limits:    MemoryMax=$MEMORY_MAX, lower CPU and disk priority (change with MEMORY_MAX=..., then run this again)

Installed: $INSTALL_DIR (uv, Python, caches, web app$private)
           services/*/.venv and services/*/models (each engine's packages and models)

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
  # Free memory for the install; the API is started again at the end.
  systemctl stop nidverify.target 2>/dev/null || true
  install_packages
  mkdir -p "$INSTALL_DIR"
  chmod 755 "$INSTALL_DIR"
  prepare_account
  install_toolchains
  # Before the long installs, so both .env files exist even if a later step fails.
  configure_api
  install_python
  download_models
  build_dotnet
  build_frontend
  install_services
  write_nginx_example
  check_health
  summary
}

main
