#!/usr/bin/env bash
# Fetch the pinned build of our kernel (os-image/kernel/PINNED) from GitHub
# Actions into dist/kernel/<arch>, where build-image.sh looks for it, and
# check it.
#
#   ./os-image/kernel/fetch-kernel.sh [--arch arm64|x86_64|all] [--dir DIR]
#   ./os-image/kernel/fetch-kernel.sh --verify-only [--arch ARCH] [--dir DIR]
#
#   --arch ARCH     arm64, x86_64 or all (default all)
#   --dir DIR       the kernel directory, for one --arch only (default
#                   dist/kernel/<arch> in the repository)
#   --verify-only   download nothing: only check the directory
#
# The check: (a) the SHA-256 of the directory's SHA256SUMS is the one pinned
# for that architecture in PINNED, and (b) every file SHA256SUMS lists has
# its checksum (vmlinuz-airt and modules-airt-<arch>.tar.gz must be listed,
# and Image-airt for arm64). Exit status: 0 the pinned build; 3 a build that
# passes (b) but is not the pinned one, such as one built locally with
# build-kernel.sh; 1 anything else.
#
# The download uses the gh CLI (`gh run download`, logged in to GitHub) for
# the artifact airt-kernel-<arch> of the pinned run, into a new directory
# next to the target, which becomes the target only once it passes the check.
# A target directory that already holds the pinned build is kept as it is; one
# that holds anything else is never replaced (move it away first).
#
# GitHub keeps a run's artifacts 30 days: the pinned run's expire about
# 2027-01-12. After that the kernel must be built (build-kernel.sh, or the
# workflow, and a new pin) until it has a durable home.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
PIN="$ROOT_DIR/os-image/kernel/PINNED"
ARCHES="arm64 x86_64"; DIR=""; VERIFY_ONLY=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --arch)
      case "${2:-}" in
        arm64|aarch64) ARCHES=arm64 ;;
        x86_64|amd64) ARCHES=x86_64 ;;
        all) ARCHES="arm64 x86_64" ;;
        *) echo "error: --arch must be arm64, x86_64 or all" >&2; exit 1 ;;
      esac
      shift 2 ;;
    --dir) DIR="${2:?--dir needs a directory}"; shift 2 ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    -h|--help) sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "error: unknown argument $1 (see --help)" >&2; exit 1 ;;
  esac
done
[ -z "$DIR" ] || [ "$ARCHES" != "arm64 x86_64" ] || { echo "error: --dir goes with one --arch" >&2; exit 1; }
[ -f "$PIN" ] || { echo "error: no $PIN" >&2; exit 1; }

# pin KEY: the value of KEY in PINNED.
pin() { sed -n "s/^$1[[:space:]][[:space:]]*\([^[:space:]]*\).*/\1/p" "$PIN" | head -n 1; }
REPO="$(pin repo)"; RUN="$(pin run)"

# check DIR ARCH: the check above; prints what failed, returns 0, 3 or 1.
check() {
  local dir="$1" arch="$2" want got f
  want="$(pin "sha256sums-$arch")"
  case "$want" in *[!0-9a-f]*|"") echo "error: no sha256sums-$arch in $PIN" >&2; return 1 ;; esac
  [ ${#want} = 64 ] || { echo "error: sha256sums-$arch in $PIN is not a SHA-256" >&2; return 1; }
  [ -f "$dir/SHA256SUMS" ] || { echo "error: no SHA256SUMS in $dir" >&2; return 1; }
  # Only "<sha256>  <plain file name>" lines, so the list names nothing
  # outside the directory.
  if grep -v -E '^[0-9a-f]{64}  [A-Za-z0-9._+-]+$' "$dir/SHA256SUMS" >/dev/null; then
    echo "error: $dir/SHA256SUMS has a line that is not '<sha256>  <file name>'" >&2; return 1
  fi
  got="$(shasum -a 256 "$dir/SHA256SUMS" | cut -d' ' -f1)"
  if ! (cd "$dir" && shasum -a 256 -c SHA256SUMS >/dev/null 2>&1); then
    echo "error: $dir does not match its SHA256SUMS:" >&2
    (cd "$dir" && shasum -a 256 -c SHA256SUMS 2>&1 | grep -v ': OK$' | sed 's/^/       /' >&2) || true
    return 1
  fi
  for f in vmlinuz-airt "modules-airt-$arch.tar.gz"; do
    grep -q "  $f\$" "$dir/SHA256SUMS" || { echo "error: $dir/SHA256SUMS does not list $f (is it a build for $arch?)" >&2; return 1; }
  done
  if [ "$arch" = arm64 ]; then
    grep -q '  Image-airt$' "$dir/SHA256SUMS" || { echo "error: $dir/SHA256SUMS does not list Image-airt" >&2; return 1; }
  fi
  [ "$got" = "$want" ] || return 3
  return 0
}

RC=0
for arch in $ARCHES; do
  dir="${DIR:-$ROOT_DIR/dist/kernel/$arch}"
  if [ "$VERIFY_ONLY" = 1 ] || [ -e "$dir" ]; then
    rc=0
    if [ -d "$dir" ]; then
      check "$dir" "$arch" || rc=$?
    else
      echo "error: no directory $dir (fetch it with $0 --arch $arch, or build it: os-image/kernel/README.md)" >&2
      rc=1
    fi
    case "$rc" in
      0) echo "ok: $dir is the pinned $arch kernel (run $RUN)" ;;
      3) echo "$dir: a $arch kernel build that matches its SHA256SUMS, but not the pinned one (os-image/kernel/PINNED)" >&2 ;;
    esac
    if [ "$VERIFY_ONLY" = 0 ] && [ "$rc" != 0 ]; then
      echo "error: $dir is there and is not the pinned build; move it away to fetch" >&2
      rc=1
    fi
    [ "$rc" = 0 ] || { [ "$RC" = 1 ] || RC="$rc"; }
    continue
  fi
  command -v gh >/dev/null || { echo "error: the gh CLI is needed (https://cli.github.com), or build the kernel: os-image/kernel/README.md" >&2; exit 1; }
  mkdir -p "$(dirname "$dir")"
  tmp="$(mktemp -d "$(dirname "$dir")/.fetch-$arch.XXXXXX")"
  echo "[fetch-kernel] airt-kernel-$arch of run $RUN ($REPO) -> $dir"
  if ! gh run download "$RUN" -R "$REPO" -n "airt-kernel-$arch" -D "$tmp"; then
    rm -rf "$tmp"
    echo "error: the download failed (artifacts expire 30 days after the run; see os-image/kernel/README.md)" >&2
    exit 1
  fi
  rc=0; check "$tmp" "$arch" || rc=$?
  if [ "$rc" != 0 ]; then
    rm -rf "$tmp"
    echo "error: the downloaded airt-kernel-$arch is not the pinned build; nothing was kept" >&2
    exit 1
  fi
  mv "$tmp" "$dir"
  echo "ok: $dir is the pinned $arch kernel (run $RUN)"
done
exit "$RC"
