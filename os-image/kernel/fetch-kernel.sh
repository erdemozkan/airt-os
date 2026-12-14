#!/usr/bin/env bash
# Fetch the pinned build of our kernel (os-image/kernel/PINNED) from its
# GitHub release into dist/kernel/<arch>, where build-image.sh looks for it,
# and check it.
#
#   ./os-image/kernel/fetch-kernel.sh [--arch arm64|x86_64|all] [--dir DIR]
#   ./os-image/kernel/fetch-kernel.sh --verify-only [--arch ARCH] [--dir DIR]
#
#   --arch ARCH     arm64, x86_64 or all (default all)
#   --dir DIR       the kernel directory, for one --arch only (default
#                   dist/kernel/<arch> in the repository)
#   --verify-only   download nothing: only check the directory
#   --from DIR      take the release tarballs from DIR instead of downloading
#                   them (offline; the same checks)
#   --from-run      download the pinned CI run's artifacts with the gh CLI
#                   (logged in) instead; they expire 30 days after the run
#
# The check: (a) the SHA-256 of the directory's SHA256SUMS is the one pinned
# for that architecture in PINNED, and (b) every file SHA256SUMS lists has
# its checksum (vmlinuz-airt and modules-airt-<arch>.tar.gz must be listed,
# and Image-airt for arm64). Exit status: 0 the pinned build; 3 a build that
# passes (b) but is not the pinned one, such as one built locally with
# build-kernel.sh; 1 anything else.
#
# The download: airt-kernel-<release>-<arch>.tar.gz from the release <tag> of
# <repo> (PINNED), with curl over HTTPS, no login. It goes into a new
# directory next to the target. Its SHA-256 must be PINNED's
# tarball-sha256-<arch>. Then it is unpacked with python3: only plain files
# directly in airt-kernel-<arch>/, each listed in its SHA256SUMS (no absolute
# paths, "..", links or subdirectories). The result must pass the check
# above, and only then becomes the target. A target directory that already
# holds the pinned build is kept as it is; one that holds anything else is
# never replaced (move it away first).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$HERE/../.." && pwd)"
PIN="$HERE/PINNED"
ARCHES="arm64 x86_64"; DIR=""; VERIFY_ONLY=0; FROM=""; FROM_RUN=0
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
    --from) FROM="${2:?--from needs a directory}"; shift 2 ;;
    --from-run) FROM_RUN=1; shift ;;
    -h|--help) sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "error: unknown argument $1 (see --help)" >&2; exit 1 ;;
  esac
done
[ -z "$DIR" ] || [ "$ARCHES" != "arm64 x86_64" ] || { echo "error: --dir goes with one --arch" >&2; exit 1; }
[ -z "$FROM" ] || [ "$FROM_RUN" = 0 ] || { echo "error: --from and --from-run do not go together" >&2; exit 1; }
[ -z "$FROM" ] || [ -d "$FROM" ] || { echo "error: no directory $FROM" >&2; exit 1; }
[ -f "$PIN" ] || { echo "error: no $PIN" >&2; exit 1; }

# pin KEY: the value of KEY in PINNED.
pin() { sed -n "s/^$1[[:space:]][[:space:]]*\([^[:space:]]*\).*/\1/p" "$PIN" | head -n 1; }
# is_sha256 VALUE: 64 lowercase hex digits.
is_sha256() { case "$1" in *[!0-9a-f]*|"") return 1 ;; esac; [ ${#1} = 64 ]; }
REPO="$(pin repo)"; RUN="$(pin run)"; TAG="$(pin tag)"; RELEASE="$(pin release)"

# check DIR ARCH: the check above; prints what failed, returns 0, 3 or 1.
check() {
  local dir="$1" arch="$2" want got f
  want="$(pin "sha256sums-$arch")"
  is_sha256 "$want" || { echo "error: no SHA-256 for sha256sums-$arch in $PIN" >&2; return 1; }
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

# The temporary directory of the fetch under way, removed on any exit.
TMPD=""
trap '[ -z "$TMPD" ] || rm -rf "$TMPD"' EXIT

# get_tarball ARCH OUT: the release tarball of ARCH into OUT, its SHA-256
# checked against PINNED.
get_tarball() {
  local arch="$1" out="$2" name want got url
  want="$(pin "tarball-sha256-$arch")"
  if ! is_sha256 "$want" || [ -z "$TAG" ] || [ "$TAG" = none ]; then
    echo "error: $PIN names no release for this build (tag, tarball-sha256-$arch);" >&2
    echo "       use --from-run, or pin its release: os-image/kernel/README.md" >&2
    return 1
  fi
  name="airt-kernel-$RELEASE-$arch.tar.gz"
  if [ -n "$FROM" ]; then
    echo "[fetch-kernel] $name from $FROM"
    [ -f "$FROM/$name" ] || { echo "error: no $FROM/$name" >&2; return 1; }
    cp "$FROM/$name" "$out"
  else
    command -v curl >/dev/null || { echo "error: curl is needed" >&2; return 1; }
    url="https://github.com/$REPO/releases/download/$TAG/$name"
    echo "[fetch-kernel] $url"
    if ! curl --proto '=https' --tlsv1.2 -fsSL --connect-timeout 20 --max-time 900 \
              --retry 2 -o "$out" "$url"; then
      echo "error: the download of $url failed" >&2; return 1
    fi
  fi
  got="$(shasum -a 256 "$out" | cut -d' ' -f1)"
  if [ "$got" != "$want" ]; then
    echo "error: $name has SHA-256 $got; $PIN pins $want (tarball-sha256-$arch)" >&2; return 1
  fi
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
      0) echo "ok: $dir is the pinned $arch kernel ($RELEASE, release $TAG, run $RUN)" ;;
      3) echo "$dir: a $arch kernel build that matches its SHA256SUMS, but not the pinned one (os-image/kernel/PINNED)" >&2 ;;
    esac
    if [ "$VERIFY_ONLY" = 0 ] && [ "$rc" != 0 ]; then
      echo "error: $dir is there and is not the pinned build; move it away to fetch" >&2
      rc=1
    fi
    [ "$rc" = 0 ] || { [ "$RC" = 1 ] || RC="$rc"; }
    continue
  fi
  mkdir -p "$(dirname "$dir")"
  TMPD="$(mktemp -d "$(dirname "$dir")/.fetch-$arch.XXXXXX")"
  new="$TMPD/airt-kernel-$arch"
  if [ "$FROM_RUN" = 1 ]; then
    command -v gh >/dev/null || { echo "error: --from-run needs the gh CLI (https://cli.github.com)" >&2; exit 1; }
    echo "[fetch-kernel] airt-kernel-$arch of run $RUN ($REPO) -> $dir"
    if ! gh run download "$RUN" -R "$REPO" -n "airt-kernel-$arch" -D "$new"; then
      echo "error: the download failed (a run's artifacts expire 30 days after it)" >&2
      exit 1
    fi
  else
    command -v python3 >/dev/null || { echo "error: python3 is needed to unpack the tarball" >&2; exit 1; }
    get_tarball "$arch" "$TMPD/kernel.tar.gz" || { echo "error: nothing was kept" >&2; exit 1; }
    python3 -I "$HERE/bump-kernel.py" unpack "$TMPD/kernel.tar.gz" "$arch" "$new" \
      || { echo "error: nothing was kept" >&2; exit 1; }
  fi
  rc=0; check "$new" "$arch" || rc=$?
  if [ "$rc" != 0 ]; then
    echo "error: the fetched airt-kernel-$arch is not the pinned build; nothing was kept" >&2
    exit 1
  fi
  [ ! -e "$dir" ] || { echo "error: $dir appeared during the fetch; nothing was kept" >&2; exit 1; }
  mv "$new" "$dir"
  rm -rf "$TMPD"; TMPD=""
  echo "ok: $dir is the pinned $arch kernel ($RELEASE, release $TAG, run $RUN)"
done
exit "$RC"
