#!/usr/bin/env bash
# Starts the two processes that listen: the web app and the NID API. Ctrl+C stops both.
#   web app   https://localhost:5180
#   NID API   http://localhost:5198
# The OCR and face engines do not listen anywhere: the API runs the Python package (services/nidverify) as a
# command for each request, and it starts each engine in that engine's own environment.
# Started as "sh script.sh": run again with bash, which the rest of the script needs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API="$ROOT/backend/NidVerify.Api"

# uv: the one on the PATH, or one installed into .tools/uv (here, if there is none).
source "$ROOT/scripts/lib/uv.sh"
has_uv || { echo "Installing uv into .tools/uv"; install_uv; }

# The .NET 10 SDK: the one on the PATH, or one installed into .tools/dotnet (here, if there is none).
source "$ROOT/scripts/lib/dotnet.sh"
has_dotnet || { echo "Installing the .NET 10 SDK into .tools/dotnet"; install_dotnet; }

# Which engines are installed: services/.env. Models each request runs, and the package folder:
# backend/NidVerify.Api/.env. The API's base URL for the web app: frontend/.env. Each is made from its .env.example
# on the first run.
source "$ROOT/scripts/lib/engines.sh"
select_engines
save_engines
sync_api_env "$API/.env"
frontend_env

# Tesseract's language models, only when services/.env selects the tesseract engine.
if selected tesseract && [[ ! -f "$ROOT/services/ocr-tesseract/tessdata/ben.traineddata" ]]; then
  "$ROOT/services/ocr-tesseract/scripts/fetch-tessdata.sh"
fi
[[ -d "$ROOT/frontend/node_modules" ]] || (cd "$ROOT/frontend" && npm install)
for folder in $FOLDERS; do
  (cd "$ROOT/services/$folder" && uv sync --quiet)
done
dotnet build "$ROOT/backend/NidVerify.slnx" --nologo -v quiet

trap 'trap - EXIT INT TERM; kill 0' EXIT INT TERM
(cd "$API" && dotnet run --no-build --launch-profile http) &
(cd "$ROOT/frontend" && npm run dev) &
wait
