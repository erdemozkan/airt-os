#!/usr/bin/env bash
# Run the AIRT-OS arm64 image in a browser tab: serves a small page that boots
# the image's own initramfs on unkernel (Linux compiled to WebAssembly).
#
#   ./os-image/run-browser.sh                 # dist/airt-os-arm64.img on http://localhost:8787/
#   ./os-image/run-browser.sh path/to/x.img   # another arm64 image
#   PORT=9000 ./os-image/run-browser.sh
#   ./os-image/run-browser.sh --models-disk models.img [--data-disk data.img] x.img
#
# --models-disk serves a models disk (make-models-disk.sh) that the page
# attaches read-only, for an image built with AIRT_MODELS=none; the model is
# then read from it as needed instead of being packed into the initramfs.
# --data-disk serves a data disk (make-data-disk.sh): the page keeps the
# guest's changes to it in the browser (IndexedDB), so /data survives a
# reload; the file itself is never written (?data=reset starts it afresh).
#
# The page has a prompt box beside the terminal: it talks to airtd in the
# guest over vsock (the image's airt-cli serve-vsock), not through the shell.
#
# The browser needs WebAssembly JSPI: Chrome or Edge 137+, Firefox 153+,
# Safari 27+. Page parameters: ?mem=2048 (guest MiB; default: enough for the image
# and the models disk, at least 1024), ?cpus=4 (guest CPUs, each in a Web Worker;
# default half the device's threads, at most 4), ?verbose=1, ?max=N (most tokens per
# answer, default 256), ?models=off, ?data=off, ?data=reset.
# Like test-unkernel.sh, this runs /init, busybox, airtd and airt-cli on
# unkernel's kernel; GRUB, UEFI and the image's own kernel are not involved.
set -euo pipefail

UNKERNEL_VERSION="${UNKERNEL_VERSION:-0.2.0-261127-3b71fa5}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
IMG="$ROOT_DIR/dist/airt-os-arm64.img"
MODELS_DISK=""; DATA_DISK=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --models-disk) MODELS_DISK="${2:?--models-disk needs a file}"; shift ;;
    --data-disk) DATA_DISK="${2:?--data-disk needs a file}"; shift ;;
    -h|--help) sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) IMG="$1" ;;
  esac
  shift
done
# Where the initramfs taken out of the image goes (AIRT_WEB_INITRAMFS overrides it).
OUT="${AIRT_WEB_INITRAMFS:-$ROOT_DIR/dist/airt-os-arm64.initramfs.cpio.gz}"
for d in "$MODELS_DISK" "$DATA_DISK"; do
  [ -z "$d" ] || [ -f "$d" ] || { echo "error: no disk image at $d" >&2; exit 2; }
done

[ -f "$IMG" ] || { echo "error: no image at $IMG (run ./os-image/build-image.sh arm64 first)" >&2; exit 2; }
command -v node >/dev/null || { echo "error: node not found" >&2; exit 2; }
command -v hdiutil >/dev/null || { echo "error: hdiutil not found (this script is for macOS)" >&2; exit 2; }

# 1. Take the initramfs out of the image (read-only mount of its FAT partition).
MNT="$(mktemp -d "${TMPDIR:-/tmp}/airt-web.XXXXXX")"
MOUNTED=0
cleanup() {
  [ "$MOUNTED" = 1 ] && hdiutil detach "$MNT" >/dev/null 2>&1 || true
  rmdir "$MNT" 2>/dev/null || true
}
# Detach on any exit, Ctrl-C included (exec below replaces the trap once the copy is done).
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
MOUNTED=1   # set first: an interrupt during attach may still leave it mounted
hdiutil attach -readonly -nobrowse -imagekey diskimage-class=CRawDiskImage \
  -mountpoint "$MNT" "$IMG" >/dev/null
cp "$MNT/boot/initramfs.cpio.gz" "$OUT" || exit 2
hdiutil detach "$MNT" >/dev/null
MOUNTED=0
cleanup

# 2. Install unkernel once (no install scripts run; it has no dependencies).
UNK_DIR="$ROOT_DIR/dist/cache/unkernel"
HAVE="$(node -p "try{require('$UNK_DIR/node_modules/unkernel/package.json').version}catch(e){''}" 2>/dev/null || true)"
if [ "$HAVE" != "$UNKERNEL_VERSION" ]; then
  echo "[web] installing unkernel@$UNKERNEL_VERSION into dist/cache/unkernel ..."
  mkdir -p "$UNK_DIR"
  npm install --ignore-scripts --no-audit --no-fund --loglevel=error \
    --prefix "$UNK_DIR" "unkernel@$UNKERNEL_VERSION" >/dev/null
fi

# 3. Serve the page.
export AIRT_INITRAMFS="$OUT"
[ -z "$MODELS_DISK" ] || export AIRT_MODELS_DISK="$(cd "$(dirname "$MODELS_DISK")" && pwd)/$(basename "$MODELS_DISK")"
[ -z "$DATA_DISK" ] || export AIRT_DATA_DISK="$(cd "$(dirname "$DATA_DISK")" && pwd)/$(basename "$DATA_DISK")"
export UNKERNEL_DIST="$UNK_DIR/node_modules/unkernel/dist"
exec node "$ROOT_DIR/os-image/web/serve.mjs"
