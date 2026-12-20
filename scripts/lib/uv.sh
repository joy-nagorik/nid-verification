# shellcheck shell=bash
# uv, for scripts/install-local.sh and scripts/dev.sh, sourced after they set ROOT.
#
# A uv already on the PATH is used. Otherwise install_uv installs it with Astral's installer into .tools/uv in the
# project: no sudo, no Homebrew, and the installer does not change your shell profile. Once it is there, sourcing
# this file puts it first on the PATH. (scripts/install-vps.sh installs its own into .vps/uv.)

LOCAL_UV="$ROOT/.tools/uv"

use_local_uv() { export PATH="$LOCAL_UV:$PATH"; }
[[ ! -x $LOCAL_UV/uv ]] || use_local_uv

has_uv() { command -v uv >/dev/null && uv --version >/dev/null 2>&1; }

install_uv() {
  local script status=0
  script="$(mktemp)"
  curl -fsSL -o "$script" https://astral.sh/uv/install.sh &&
    env UV_INSTALL_DIR="$LOCAL_UV" UV_NO_MODIFY_PATH=1 sh "$script" || status=$?
  rm -f "$script"
  ((status == 0)) || return "$status"
  use_local_uv
  hash -r
}
