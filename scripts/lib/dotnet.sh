# shellcheck shell=bash
# The .NET 10 SDK for scripts/install-local.sh and scripts/dev.sh, sourced after they set ROOT.
#
# A .NET 10 SDK already on the PATH is used. Otherwise install_dotnet installs one with Microsoft's dotnet-install.sh
# into .tools/dotnet in the project: no sudo, no Homebrew, nothing outside the project. Once it is there, sourcing
# this file puts it first on the PATH. (scripts/install-vps.sh installs its own into .vps/dotnet.)

LOCAL_DOTNET="$ROOT/.tools/dotnet"

use_local_dotnet() {
  export DOTNET_ROOT="$LOCAL_DOTNET" PATH="$LOCAL_DOTNET:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1
}
[[ ! -x $LOCAL_DOTNET/dotnet ]] || use_local_dotnet

has_dotnet() { command -v dotnet >/dev/null && dotnet --list-sdks 2>/dev/null | grep '^10\.' >/dev/null; }

install_dotnet() {
  local script status=0
  script="$(mktemp)"
  curl -fsSL -o "$script" https://dot.net/v1/dotnet-install.sh &&
    bash "$script" --channel 10.0 --install-dir "$LOCAL_DOTNET" || status=$?
  rm -f "$script"
  ((status == 0)) || return "$status"
  use_local_dotnet
  hash -r
}
