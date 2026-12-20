#!/usr/bin/env bash
# Opens the running web app to the internet through ngrok, for example to test on a phone.
# Start the app first with scripts/dev.sh, in another terminal.
#
# Usage:
#   scripts/ngrok.sh                      a random ngrok address
#   scripts/ngrok.sh my-name.ngrok-free.app   your reserved ngrok domain
#
# Only the web app (port 5180) is exposed. It forwards /api to the backend itself, so the other
# services stay on this computer. Anyone with the address can use the app: stop with Ctrl+C when done.
set -euo pipefail

PORT=5180
DOMAIN="${1:-${NGROK_DOMAIN:-}}"

command -v ngrok >/dev/null ||
  { echo "ngrok is needed: brew install ngrok, then ngrok config add-authtoken <token>" >&2; exit 1; }
ngrok config check >/dev/null 2>&1 ||
  { echo "ngrok is not set up: run ngrok config add-authtoken <token>" >&2; exit 1; }
nc -z 127.0.0.1 "$PORT" 2>/dev/null ||
  { echo "Nothing is running on port $PORT. Start scripts/dev.sh first." >&2; exit 1; }

# The dev server uses a self-signed certificate; ngrok does not check the certificate of the
# local server, and visitors get ngrok's own valid certificate.
args=(http "https://localhost:$PORT")
[[ -z "$DOMAIN" ]] || args+=(--url "https://$DOMAIN")
exec ngrok "${args[@]}"
