#!/usr/bin/env bash
# Keep the AIRT kernel's source (VERSION) on the newest 6.12.y, and pin a new
# build of it (PINNED). Runs on macOS and Linux; needs curl and python3.
#
#   os-image/kernel/bump-kernel.sh --check     is there a newer 6.12.y?
#   os-image/kernel/bump-kernel.sh             move VERSION to the newest 6.12.y
#   os-image/kernel/bump-kernel.sh --pin RUN   pin CI run RUN's build in PINNED
#   os-image/kernel/bump-kernel.sh --pin-release TAG --tarballs DIR
#                                              pin that build's GitHub release
#   os-image/kernel/bump-kernel.sh --age       offline: warn if VERSION is old
#
# --check reads https://www.kernel.org/releases.json, finds the longterm entry
# of VERSION's branch (6.12) and prints the pinned and the newest version and
# how far behind the pin is. Exit status: 0 current, 10 a newer 6.12.y
# exists, 1 an error.
#
# With no mode, the same check, and if there is a newer 6.12.y: the line for
# linux-<new>.tar.xz from https://cdn.kernel.org/pub/linux/kernel/v6.x/sha256sums.asc
# (exactly one well-formed line), then all five values of VERSION are
# rewritten at once. It never downloads the tarball, never leaves the 6.12
# branch and never goes back. If gpg is installed and kernel.org's checksum
# key is in the keyring, the signature of sha256sums.asc is checked (a bad
# signature stops it); otherwise it says the list came over HTTPS unsigned.
# It never imports keys.
#
# --pin RUN, after `gh run download RUN -R erdemozkan/airt-os` has put the two
# artifacts in DIR/arm64 and DIR/x86_64 (--kernel-dir DIR, default
# dist/kernel): checks each against its own SHA256SUMS, checks that both
# modules tarballs are release <KERNEL_VERSION>-airt, and only then rewrites
# PINNED's run, release and both SHA256SUMS hashes. For a new build it sets
# tag and tarball-sha256-* to "none" (fetch-kernel.sh then cannot fetch it)
# until its release is pinned with --pin-release.
#
# --pin-release TAG, after the release TAG (kernel-<release>) of the pinned
# build is made, with DIR holding its two tarballs
# airt-kernel-<release>-<arch>.tar.gz: unpacks each safely into a temporary
# directory, checks every file against its SHA256SUMS and that SHA256SUMS
# against PINNED's sha256sums-<arch>, and only then writes tag and both
# tarball-sha256-<arch> in PINNED. Offline.
#
# --age prints a note when VERSION's release is more than 30 days old, and a
# warning when PINNED's release is not VERSION's. It never fails;
# build-image.sh runs it.
#
# Options (mostly for tests and offline use):
#   --releases-json FILE   use FILE instead of downloading releases.json
#   --sha256sums FILE      use FILE instead of downloading sha256sums.asc
#   --version-file FILE    act on FILE instead of os-image/kernel/VERSION
#   --pinned-file FILE     act on FILE instead of os-image/kernel/PINNED
#   --kernel-dir DIR       for --pin: DIR/arm64 and DIR/x86_64
#   --tarballs DIR         for --pin-release: the directory with the tarballs
#   --today YYYY-MM-DD     the date to count days from (or AIRT_TODAY)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$HERE/../.." && pwd)"
PY="$HERE/bump-kernel.py"

RELEASES_URL="https://www.kernel.org/releases.json"
SUMS_URL="https://cdn.kernel.org/pub/linux/kernel/v6.x/sha256sums.asc"
# Kernel.org checksum autosigner <autosigner@kernel.org>, the key that signs
# sha256sums.asc. That page describes the key but lists no fingerprint, so
# this value is not yet confirmed from a kernel.org source; if it is wrong, a
# real signature is only reported as "not trusted" (the bump still needs HTTPS).
SIGNER_FPR="B8868C80BA62A1FFFAF5FDA9632D3A06589DA6B1"

die() { echo "bump-kernel: error: $*" >&2; exit 1; }

MODE=bump; RUN=""; RELEASES=""; SUMS=""; TAG=""; TARBALLS=""
VERSION_FILE="$HERE/VERSION"; PINNED_FILE="$HERE/PINNED"
KERNEL_DIR="$ROOT_DIR/dist/kernel"; TODAY="${AIRT_TODAY:-}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --check) MODE=check; shift ;;
    --age) MODE=age; shift ;;
    --pin) MODE=pin; RUN="${2:?--pin needs a run id}"; shift 2 ;;
    --pin-release) MODE=pin-release; TAG="${2:?--pin-release needs a tag}"; shift 2 ;;
    --tarballs) TARBALLS="${2:?--tarballs needs a directory}"; shift 2 ;;
    --releases-json) RELEASES="${2:?--releases-json needs a file}"; shift 2 ;;
    --sha256sums) SUMS="${2:?--sha256sums needs a file}"; shift 2 ;;
    --version-file) VERSION_FILE="${2:?--version-file needs a file}"; shift 2 ;;
    --pinned-file) PINNED_FILE="${2:?--pinned-file needs a file}"; shift 2 ;;
    --kernel-dir) KERNEL_DIR="${2:?--kernel-dir needs a directory}"; shift 2 ;;
    --today) TODAY="${2:?--today needs a date}"; shift 2 ;;
    -h|--help) sed -n '2,52p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
done
[ -n "$TODAY" ] || TODAY="$(date +%Y-%m-%d)"
command -v python3 >/dev/null || die "python3 is needed"
[ -f "$VERSION_FILE" ] || die "no $VERSION_FILE"
py() { python3 -I "$PY" "$@"; }

case "$MODE" in
  age)
    py age "$VERSION_FILE" "$PINNED_FILE" "$TODAY" || true
    exit 0 ;;
  pin)
    [ -f "$PINNED_FILE" ] || die "no $PINNED_FILE"
    py pin "$PINNED_FILE" "$VERSION_FILE" "$RUN" "$KERNEL_DIR/arm64" "$KERNEL_DIR/x86_64" "$TODAY"
    exit 0 ;;
  pin-release)
    [ -f "$PINNED_FILE" ] || die "no $PINNED_FILE"
    [ -n "$TARBALLS" ] || die "--pin-release needs --tarballs DIR"
    py release "$PINNED_FILE" "$TAG" "$TARBALLS" "$TODAY"
    exit 0 ;;
esac

TMP="$(mktemp -d "${TMPDIR:-/tmp}/bump-kernel.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# fetch URL FILE: HTTPS only, TLS 1.2 or newer, fail on HTTP errors.
fetch() {
  command -v curl >/dev/null || die "curl is needed"
  echo "fetching $1" >&2
  curl --proto '=https' --tlsv1.2 -fsSL --connect-timeout 20 --max-time 120 -o "$2" "$1" \
    || die "could not fetch $1"
}

if [ -z "$RELEASES" ]; then RELEASES="$TMP/releases.json"; fetch "$RELEASES_URL" "$RELEASES"; fi
[ -f "$RELEASES" ] || die "no $RELEASES"

rc=0; py check "$VERSION_FILE" "$RELEASES" "$TODAY" >/dev/null 2>&1 || rc=$?
if [ "$MODE" = check ] || [ "$rc" != 10 ]; then
  # Print the report (and any error) once.
  rc=0; py check "$VERSION_FILE" "$RELEASES" "$TODAY" || rc=$?
  if [ "$MODE" = check ]; then
    [ "$rc" != 10 ] || echo "To move to it: os-image/kernel/bump-kernel.sh"
    exit "$rc"
  fi
  [ "$rc" = 0 ] || exit 1
  echo "nothing to do: $VERSION_FILE is unchanged"
  exit 0
fi

if [ -z "$SUMS" ]; then SUMS="$TMP/sha256sums.asc"; fetch "$SUMS_URL" "$SUMS"; fi
[ -f "$SUMS" ] || die "no $SUMS"

# The signature: checked only with a key already in the keyring.
if command -v gpg >/dev/null; then
  st="$(gpg --batch --no-tty --no-auto-key-retrieve --no-auto-check-trustdb \
          --status-fd 1 --verify "$SUMS" 2>/dev/null || true)"
  if printf '%s\n' "$st" | grep -q '^\[GNUPG:\] BADSIG '; then
    die "$SUMS has a BAD signature; nothing changed"
  elif printf '%s\n' "$st" | grep -E -q "^\[GNUPG:\] VALIDSIG ($SIGNER_FPR |.* $SIGNER_FPR\$)"; then
    echo "signature: good, by kernel.org's checksum autosigner ($SIGNER_FPR)"
  elif printf '%s\n' "$st" | grep -q '^\[GNUPG:\] VALIDSIG '; then
    echo "signature: valid, but not by kernel.org's checksum autosigner ($SIGNER_FPR): not trusted;"
    echo "           the sum list was taken over HTTPS without a signature check"
  else
    echo "signature: not checked (kernel.org's key $SIGNER_FPR is not in the gpg keyring);"
    echo "           the sum list was taken over HTTPS without a signature check"
  fi
else
  echo "signature: not checked (no gpg); the sum list was taken over HTTPS without a signature check"
fi

py bump "$VERSION_FILE" "$RELEASES" "$SUMS" "$TODAY"

cat <<'EOF'

Next steps:
  1. Push to the kernel-build branch (or run Actions > AIRT kernel by hand) to build both
     architectures in CI. Check that every patch applied, the config check passed and the
     diffconfig changed only as expected.
  2. Test the new build: os-image/test-qemu.sh --gateway --tls on a selftest image, and a boot
     under libkrun (run-libkrun.sh).
  3. Pin the run: gh run download RUN -R erdemozkan/airt-os -n airt-kernel-arm64 -D DIR/arm64
     (and -n airt-kernel-x86_64 -D DIR/x86_64), then
     os-image/kernel/bump-kernel.sh --pin RUN --kernel-dir DIR
  4. Make the GitHub release kernel-<release> with both tarballs, then pin it:
     os-image/kernel/bump-kernel.sh --pin-release kernel-<release> --tarballs DIR
     (os-image/kernel/README.md, "The pinned build").
EOF
