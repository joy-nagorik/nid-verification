#!/usr/bin/env bash
# Installs NID Verify on a Linux server: system packages, .NET, Node.js, uv, the Python package and the
# engines and models chosen in services/.env, the web app, a systemd service for the API and an HTTPS reverse proxy (nginx).
# Only the API runs as a service; it runs the engines as commands for each request.
#
# Everything it downloads or builds stays in the project folder: each engine's environment and models in its
# services/<engine>/ folder (.venv, models), and .NET, Node.js, uv, Python, the package caches, the built web app,
# the certificate and the login file under .vps/. Outside the project it only installs system packages (apt), creates the service account and writes
# two small registration files: /etc/systemd/system/nidverify-api.service (+ nidverify.target) and
# /etc/nginx/sites-available/nidverify. A Let's Encrypt certificate stays in /etc/letsencrypt, where certbot renews it.
#
# Supported: Ubuntu 24.04 or newer, Debian 12 or newer, on x86_64 or arm64, with systemd.
#
# Usage, from the project folder, wherever you cloned it (the service account and nginx must be able to enter it:
# under /root it fails; under /home/<you>, run "sudo chmod o+x /home/<you>" first):
#   sudo scripts/install-vps.sh
#   sudo DOMAIN=nid.example.com LETSENCRYPT_EMAIL=you@example.com scripts/install-vps.sh
#   sudo OCR_ENGINES=tesseract,mineru scripts/install-vps.sh
#
# It is safe to run again, for example after "git pull". Pass the same settings each time.
#
# Settings (environment variables):
#   DOMAIN             host name that points to this server (default: none, answer on the IP address)
#   LETSENCRYPT_EMAIL  with DOMAIN, get a trusted certificate; otherwise a self-signed one is used
#   OCR_ENGINES        OCR engines to install, comma-separated, from: tesseract easyocr paddleocr-vl glm-ocr mineru
#                      chandra. Default: OCR_ENGINES in services/.env (made from services/.env.example on the first
#                      run). Given here, it is written into services/.env and the API's .env. Only these engines are
#                      installed, so after adding one to services/.env, run this script again. The face and
#                      image-quality models are always installed. The API's .env chooses what each request runs.
#   AUTH_USER          user name for the login prompt (default: admin)
#   AUTH_PASSWORD      password for the login prompt (default: generated on the first run)
#   ENABLE_AUTH        0 removes the login prompt. Only for a server that others cannot reach.
#   APP_USER           account that runs the API (default: nidverify, created if missing)
#   ENGINE_TIMEOUT     seconds the API waits for one Python command (default: 900)
#   START_TIMEOUT      seconds to wait for the API and its engines to report ready (default: 900)
# Started as "sh script.sh": run again with bash, which the rest of the script needs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -Eeuo pipefail
umask 022

DOMAIN="${DOMAIN:-}"
LETSENCRYPT_EMAIL="${LETSENCRYPT_EMAIL:-}"
# Every model runs on the CPU, so PyTorch is always the CPU build, even on a server with a GPU.
TORCH=cpu
AUTH_USER="${AUTH_USER:-admin}"
AUTH_PASSWORD="${AUTH_PASSWORD:-}"
ENABLE_AUTH="${ENABLE_AUTH:-1}"
APP_USER="${APP_USER:-nidverify}"
ENGINE_TIMEOUT="${ENGINE_TIMEOUT:-900}"
START_TIMEOUT="${START_TIMEOUT:-900}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Everything this script downloads or builds, apart from what goes into services/, frontend/ and backend/.
INSTALL_DIR="$ROOT/.vps"
DOTNET_DIR="$INSTALL_DIR/dotnet"
NODE_DIR="$INSTALL_DIR/node"
UV_DIR="$INSTALL_DIR/uv"
# The service account's home: Python (installed by uv) and the uv, npm and NuGet caches. Models are not here:
# each engine keeps them in services/<engine>/models.
APP_HOME="$INSTALL_DIR/home"
WEB_DIR="$INSTALL_DIR/web"
TLS_DIR="$INSTALL_DIR/tls"
HTPASSWD="$INSTALL_DIR/htpasswd"
UNIT_DIR=/etc/systemd/system
# Where earlier versions of this script installed. Their certificate and login file are copied over; the rest can
# be deleted by hand (the summary lists what is still there).
OLD_PLACES="/opt/dotnet /opt/node /opt/uv /var/www/nidverify /var/lib/nidverify /etc/nidverify /etc/nginx/nidverify.htpasswd"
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
API_PORT=5198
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
    PATH="$UV_DIR:$DOTNET_DIR:$NODE_DIR/bin:/usr/local/bin:/usr/bin:/bin" \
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

  local name
  echo "OCR engines to install: $SELECTED"
  [[ -z "$DOMAIN" || "$DOMAIN" =~ ^[A-Za-z0-9.-]+$ ]] || die "DOMAIN must be a plain host name."
  [[ -z "$LETSENCRYPT_EMAIL" || -n "$DOMAIN" ]] || die "LETSENCRYPT_EMAIL needs DOMAIN."
  [[ "$ENGINE_TIMEOUT" =~ ^[0-9]+$ && "$START_TIMEOUT" =~ ^[0-9]+$ ]] || die "Timeouts must be whole seconds."

  # Rough sizes in GB: packages plus models.
  local disk=15 ram_gb disk_gb
  skipped easyocr || disk=$((disk + 3))
  skipped paddleocr-vl || disk=$((disk + 4))
  skipped glm-ocr || disk=$((disk + 5))
  skipped mineru || disk=$((disk + 5))
  skipped chandra || disk=$((disk + 13))
  disk_gb=$(($(df -Pk "$ROOT" | awk 'NR==2 {print $4}') / 1024 / 1024))
  ((disk_gb >= disk)) ||
    warn "$disk_gb GB of disk is free; a first install needs about $disk GB. Reruns need much less."
  ram_gb=$((($(awk '/^MemTotal/ {print $2}' /proc/meminfo) + 524288) / 1024 / 1024))
  ((ram_gb >= 15)) || warn "This server has $ram_gb GB of memory. 16 GB or more is recommended; engines may be killed."
  if ! skipped chandra && ((ram_gb < 24)); then
    warn "Chandra OCR on a CPU needs more than 20 GB of memory; the app will skip it here. Remove it from OCR_ENGINES."
  fi
}

install_packages() {
  step "Installing system packages"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  # The libgl, libegl and libgles libraries are loaded by OpenCV and MediaPipe.
  local packages=(
    ca-certificates curl git xz-utils unzip build-essential libicu-dev
    libgl1 libegl1 libgles2 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 libfontconfig1
    nginx openssl apache2-utils
  )
  # Only the tesseract OCR engine uses it.
  selected tesseract && packages+=(tesseract-ocr)
  apt-get install -y -q --no-install-recommends "${packages[@]}"
  if selected tesseract; then
    local version
    version="$(tesseract --version 2>&1)"
    [[ "$version" == "tesseract 5"* ]] || die "Tesseract 5 is needed. Found: ${version%%$'\n'*}"
  fi
}

install_toolchains() {
  step "Installing the .NET 10 SDK"
  if [[ -x $DOTNET_DIR/dotnet ]] && "$DOTNET_DIR/dotnet" --list-sdks | grep '^10\.' >/dev/null; then
    echo "Already installed."
  else
    retry curl -fsSL -o "$TMP/dotnet-install.sh" https://dot.net/v1/dotnet-install.sh
    retry bash "$TMP/dotnet-install.sh" --channel 10.0 --install-dir "$DOTNET_DIR"
  fi

  step "Installing Node.js 22"
  if [[ -x $NODE_DIR/bin/node ]] &&
    "$NODE_DIR/bin/node" -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||(a===22&&b>=12)?0:1)'; then
    echo "Already installed."
  else
    local base=https://nodejs.org/dist/latest-v22.x file
    retry curl -fsSL -o "$TMP/SHASUMS256.txt" "$base/SHASUMS256.txt"
    file="$(grep -o "node-v[0-9.]*-linux-$NODE_ARCH\.tar\.xz" "$TMP/SHASUMS256.txt")"
    retry curl -fL -o "$TMP/$file" "$base/$file"
    (cd "$TMP" && grep " $file\$" SHASUMS256.txt | sha256sum -c -)
    rm -rf "$NODE_DIR"
    mkdir -p "$NODE_DIR"
    tar -xJf "$TMP/$file" -C "$NODE_DIR" --strip-components=1 --no-same-owner
  fi

  step "Installing uv"
  retry curl -fsSL -o "$TMP/uv-install.sh" https://astral.sh/uv/install.sh
  retry env UV_INSTALL_DIR="$UV_DIR" UV_NO_MODIFY_PATH=1 sh "$TMP/uv-install.sh"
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
  # Not used on a server, where nginx forwards /api; made so that the web app builds as it does elsewhere.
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
  # vite.config.ts reads these files even for a build. nginx uses its own certificate.
  if [[ ! -f .cert/key.pem || ! -f .cert/cert.pem ]]; then
    run_as mkdir -p .cert
    run_as openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=localhost \
      -keyout .cert/key.pem -out .cert/cert.pem 2>/dev/null
  fi
  retry run_as npm ci --no-audit --no-fund
  run_as npm run build
  rm -rf "$WEB_DIR"
  mkdir -p "$WEB_DIR"
  cp -R dist/. "$WEB_DIR/"
  chmod -R a+rX "$WEB_DIR"
  runuser -u www-data -- test -r "$WEB_DIR/index.html" ||
    die "nginx (user www-data) cannot read $WEB_DIR. Let it enter the folders above the project, for example:
  sudo chmod o+x $(dirname "$ROOT")"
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
  # from changing it. A variable set here wins over the same line in .env.
  write_unit api "$ROOT/backend/NidVerify.Api" \
    "$DOTNET_DIR/dotnet $ROOT/backend/NidVerify.Api/bin/Release/net10.0/NidVerify.Api.dll --urls http://127.0.0.1:$API_PORT" \
    "HOME=$APP_HOME" "DOTNET_ROOT=$DOTNET_DIR" DOTNET_CLI_TELEMETRY_OPTOUT=1 ASPNETCORE_ENVIRONMENT=Production \
    "PYTHON_TIMEOUT_SECONDS=$ENGINE_TIMEOUT" "PATH=/usr/local/bin:/usr/bin:/bin" \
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

write_nginx_config() {
  local cert="$1" key="$2" default="" name="_" auth="" v6_http="" v6_https=""
  if [[ -n "$DOMAIN" ]]; then name="$DOMAIN"; else default=" default_server"; fi
  if [[ -f /proc/net/if_inet6 ]]; then
    v6_http="listen [::]:80$default;"
    v6_https="listen [::]:443 ssl$default;"
  fi
  if [[ $ENABLE_AUTH != 0 ]]; then
    auth="auth_basic \"NID Verify\";
    auth_basic_user_file $HTPASSWD;"
  fi

  cat >/etc/nginx/sites-available/nidverify <<EOF
# Written by scripts/install-vps.sh. Changes are overwritten on the next run.
server {
    listen 80$default;
    $v6_http
    server_name $name;
    return 301 https://\$host\$request_uri;
}

server {
    listen 443 ssl$default;
    $v6_https
    server_name $name;

    ssl_certificate $cert;
    ssl_certificate_key $key;
    ssl_protocols TLSv1.2 TLSv1.3;
    server_tokens off;

    $auth

    root $WEB_DIR;
    client_max_body_size 32m;

    location / {
        try_files \$uri \$uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:5198;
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
  ln -sfn /etc/nginx/sites-available/nidverify /etc/nginx/sites-enabled/nidverify
  nginx -t
  systemctl reload-or-restart nginx
}

configure_nginx() {
  step "Configuring nginx with HTTPS"
  GENERATED_PASSWORD=""
  # Keep the login and the self-signed certificate made by an earlier version.
  [[ -s $HTPASSWD || ! -s /etc/nginx/nidverify.htpasswd ]] || cp -p /etc/nginx/nidverify.htpasswd "$HTPASSWD"
  if [[ ! -f $TLS_DIR/cert.pem && -f /etc/nidverify/tls/cert.pem && -f /etc/nidverify/tls/key.pem ]]; then
    mkdir -p "$TLS_DIR"
    cp -p /etc/nidverify/tls/cert.pem /etc/nidverify/tls/key.pem "$TLS_DIR/"
  fi
  if [[ $ENABLE_AUTH != 0 ]]; then
    if [[ -z "$AUTH_PASSWORD" && ! -s $HTPASSWD ]]; then
      AUTH_PASSWORD="$(openssl rand -hex 12)"
      GENERATED_PASSWORD="$AUTH_PASSWORD"
    fi
    if [[ -n "$AUTH_PASSWORD" ]]; then
      printf '%s' "$AUTH_PASSWORD" | htpasswd -icB "$HTPASSWD" "$AUTH_USER"
      chown root:www-data "$HTPASSWD"
      chmod 640 "$HTPASSWD"
    fi
  else
    warn "ENABLE_AUTH=0: anyone who can reach this server can use the app."
  fi

  # Without a domain this site answers every request, so the welcome page has to go.
  [[ -n "$DOMAIN" ]] || rm -f /etc/nginx/sites-enabled/default

  local cert="$TLS_DIR/cert.pem" key="$TLS_DIR/key.pem"
  local live="/etc/letsencrypt/live/$DOMAIN"
  if [[ -n "$DOMAIN" && -f "$live/fullchain.pem" ]]; then
    cert="$live/fullchain.pem"
    key="$live/privkey.pem"
  else
    local host="${DOMAIN:-$(hostname -I | awk '{print $1}')}" san
    if [[ "$host" =~ ^[0-9.]+$ || "$host" == *:* ]]; then san="IP:$host"; else san="DNS:$host"; fi
    mkdir -p "$TLS_DIR"
    chmod 700 "$TLS_DIR"
    if [[ ! -f $cert || ! -f $key ]]; then
      openssl req -x509 -newkey rsa:2048 -nodes -days 825 -subj "/CN=$host" \
        -addext "subjectAltName=$san" -keyout "$key" -out "$cert" 2>/dev/null
      chmod 600 "$key"
    fi
  fi
  systemctl enable --quiet nginx
  write_nginx_config "$cert" "$key"

  if [[ -n "$LETSENCRYPT_EMAIL" ]]; then
    step "Getting a Let's Encrypt certificate for $DOMAIN"
    apt-get install -y -q certbot python3-certbot-nginx
    if certbot certonly --nginx -d "$DOMAIN" -m "$LETSENCRYPT_EMAIL" --agree-tos --non-interactive \
      --keep-until-expiring --deploy-hook "systemctl reload nginx"; then
      write_nginx_config "$live/fullchain.pem" "$live/privkey.pem"
    else
      warn "No certificate was issued. Check that $DOMAIN points here and ports 80 and 443 are open, then run again."
    fi
  fi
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
  local address="${DOMAIN:-$(hostname -I | awk '{print $1}')}"
  step "Done"
  echo "Open:      https://$address/"
  if [[ -z "$DOMAIN" ]]; then
    echo "           (use the server's public IP address if this one is private)"
  fi
  [[ -f "/etc/letsencrypt/live/$DOMAIN/fullchain.pem" ]] ||
    echo "           The certificate is self-signed, so the browser shows a warning."
  if [[ $ENABLE_AUTH != 0 ]]; then
    if [[ -n "$GENERATED_PASSWORD" ]]; then
      echo "Login:     $AUTH_USER / $GENERATED_PASSWORD   (shown only now; save it)"
    else
      echo "Login:     the user and password set earlier"
    fi
  fi
  cat <<EOF

Status:    systemctl status nidverify-api
Logs:      journalctl -u nidverify-api -f        (the engines' logs appear here too)
Models:    $ROOT/backend/NidVerify.Api/.env, then: sudo systemctl restart nidverify.target
Install:   $ROOT/services/.env lists the installed OCR engines; after adding one, run this script again.
Restart:   sudo systemctl restart nidverify.target
Stop:      sudo systemctl stop nidverify.target

Installed:  $INSTALL_DIR (.NET, Node.js, uv, Python, caches, web app, certificate, login)
            services/*/.venv and services/*/models (each engine's packages and models)

Allow ports 80 and 443 (and SSH) in the firewall. Do not open port $API_PORT.
This is a research prototype: do not use it for real identity decisions.
EOF
  local place old=""
  for place in $OLD_PLACES; do [[ -e $place ]] && old="$old $place"; done
  [[ -z $old ]] || echo "
Left by an earlier version and no longer used (delete them to free space):
  sudo rm -rf$old"
}

main() {
  preflight
  cd "$ROOT"
  # Free memory for the install; the API is started again at the end.
  systemctl stop nidverify.target 2>/dev/null || true
  install_packages
  mkdir -p "$INSTALL_DIR"
  chmod 755 "$INSTALL_DIR"
  install_toolchains
  prepare_account
  # Before the long installs, so both .env files exist even if a later step fails.
  configure_api
  install_python
  download_models
  build_dotnet
  build_frontend
  install_services
  configure_nginx
  check_health
  summary
}

main
