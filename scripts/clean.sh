#!/usr/bin/env bash
# Removes every file and folder Git ignores, so the project is as after a fresh clone: the Python environments,
# downloaded models, node_modules, build output, caches, the tools in .tools/ and .vps/, and the .env files.
# Tracked files, and untracked files that Git does not ignore, are never touched.
#
# Usage, from anywhere in the project:
#   scripts/clean.sh                  list what would be removed, with sizes, and ask first
#   scripts/clean.sh -y               remove without asking
#   scripts/clean.sh -n               only list, remove nothing
#   scripts/clean.sh --keep-models    keep the downloaded models (services/*/models, Tesseract's *.traineddata)
#   scripts/clean.sh --keep-env       keep the .env files (your settings)
#
# samples/ (real ID cards and face photos for testing) is always kept; pass --samples to remove it too.
# Stop scripts/dev.sh first. On a server installed with install-vps.sh, run it with sudo: the files belong to the
# service account there.
# Started as "sh script.sh": run again with bash, which the rest of the script needs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; }
die() { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }

ask=1 dry_run=0 keep_models=0 keep_env=0 samples=0
for arg in "$@"; do
  case "$arg" in
    -y | --yes) ask=0 ;;
    -n | --dry-run) dry_run=1 ;;
    --keep-models) keep_models=1 ;;
    --keep-env) keep_env=1 ;;
    --samples) samples=1 ;;
    -h | --help) usage; exit 0 ;;
    *) die "Unknown option: $arg (see scripts/clean.sh --help)" ;;
  esac
done

command -v git >/dev/null || die "git is needed."
[[ "$(git rev-parse --show-toplevel 2>/dev/null)" == "$ROOT" ]] || die "$ROOT is not the top of a Git working tree."

# -X: only ignored files; -d: folders too. A "!pattern" given with -e un-ignores it here, so it is kept.
clean_args=(-d -X)
if ((samples == 0)); then clean_args+=(-e '!samples/'); fi
if ((keep_models)); then clean_args+=(-e '!models/' -e '!*.traineddata'); fi
if ((keep_env)); then clean_args+=(-e '!.env'); fi

# The ignored paths, one per line, relative to the project folder.
ignored() { git -c core.quotePath=false clean -n "${clean_args[@]}" | sed 's/^Would remove //'; }

items=()
while IFS= read -r line; do items+=("$line"); done < <(ignored)
if ((${#items[@]} == 0)); then
  echo "Nothing to remove: no ignored files or folders."
  exit 0
fi

total_kb=0
for item in "${items[@]}"; do
  kb="$(du -sk "$item" 2>/dev/null | cut -f1)" || kb=0
  total_kb=$((total_kb + ${kb:-0}))
  printf '%10s  %s\n' "$(du -sh "$item" 2>/dev/null | cut -f1)" "$item"
done
total="$(awk -v kb="$total_kb" 'BEGIN {
  if (kb >= 1048576) printf "%.1f GB", kb / 1048576; else if (kb >= 1024) printf "%.0f MB", kb / 1024; else printf "%d KB", kb
}')"
echo
echo "${#items[@]} ignored items, $total in all."
kept=()
if ((samples == 0)); then kept+=("samples/"); fi
if ((keep_models)); then kept+=("models"); fi
if ((keep_env)); then kept+=(".env files"); fi
if ((${#kept[@]} > 0)); then echo "Kept: ${kept[*]}."; fi

if ((dry_run)); then
  echo "Dry run: nothing was removed."
  exit 0
fi
if ((ask)); then
  [[ -t 0 ]] || die "Not asking without a terminal. Pass -y to remove, or -n to only list."
  read -r -p "Remove them? This cannot be undone. [y/N] " answer
  [[ $answer == [yY] || $answer == [yY][eE][sS] ]] || { echo "Nothing was removed."; exit 0; }
fi

git clean -f -q "${clean_args[@]}" || true

# git clean can leave a folder behind when something writes into it meanwhile ("Directory not empty").
for item in "${items[@]}"; do
  [[ -e $item ]] || continue
  case "$item" in
    /* | *..*) continue ;; # only paths inside the project
  esac
  rm -rf -- "$item" || true
done

left=()
while IFS= read -r line; do
  # macOS Finder writes .DS_Store again as soon as a folder is open; it does not matter.
  [[ $line == *.DS_Store ]] || left+=("$line")
done < <(ignored)
if ((${#left[@]} > 0)); then
  printf 'Could not remove (in use, or owned by another user; try sudo):\n'
  printf '  %s\n' "${left[@]}"
  exit 1
fi
echo "Removed $total. Run scripts/install-local.sh (or install-vps.sh on a server) to set everything up again."
