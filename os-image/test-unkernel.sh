#!/usr/bin/env bash
# Boot test for the AIRT-OS arm64 image without a VM: runs the image's own
# initramfs on unkernel (Linux compiled to WebAssembly, https://unkernel.dev)
# under Node, types a few airt-cli commands and checks the answers.
#
#   ./os-image/test-unkernel.sh                 # test dist/airt-os-arm64.img
#   ./os-image/test-unkernel.sh path/to/x.img   # test another arm64 image
#   ./os-image/test-unkernel.sh --shell         # interactive console (Ctrl-] quits)
#   ./os-image/test-unkernel.sh --models-disk M.img [--data-disk D.img] x.img
#                                               # the model from a models disk
#
# --models-disk attaches a models disk (make-models-disk.sh) read-only, for an
# image built with AIRT_MODELS=none; --data-disk attaches a data disk
# (make-data-disk.sh), which is written. With a models disk the test then
# boots again the way the browser page does and talks to airtd over vsock
# (os-image/web/vsock-check.mjs): a question, a follow-up, a prompt full of
# shell syntax, a refused request, a stopped reply, /models read-only.
#
# With a model packed into the image (the default once fetch-model.sh has run)
# it also chats with it: a real answer, a second session reusing the first
# one's cached system prompt, a fork, and a session evicted and continued.
#
# What it covers: /init, busybox, airtd and airt-cli as packed in the image.
# What it does not: GRUB, UEFI and the image's kernel (unkernel brings its own
# kernel), so a pass here still needs one real boot in UTM. arm64 only:
# unkernel runs aarch64 user space.
#
# Needs macOS (hdiutil), Node and npm. unkernel wants Node >= 24; on older
# Node with JSPI behind a flag (22, 23) the flag is passed automatically.
# The unkernel package is installed once into dist/cache/unkernel.
#
# Environment: AIRT_TEST_MEM (guest MiB; default 1024 with a model, else 512),
# AIRT_TEST_TIMEOUT (seconds; default 400 with a model, else 60),
# UNKERNEL_VERSION (npm version to install), AIRT_CACHE_DIR (where unkernel is
# installed; default dist/cache).
set -euo pipefail

UNKERNEL_VERSION="${UNKERNEL_VERSION:-0.2.0-261127-3b71fa5}"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SHELL_MODE=0
IMG="$ROOT_DIR/dist/airt-os-arm64.img"
MODELS_DISK=""; DATA_DISK=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --shell) SHELL_MODE=1 ;;
    --models-disk) MODELS_DISK="${2:?--models-disk needs a file}"; shift ;;
    --data-disk) DATA_DISK="${2:?--data-disk needs a file}"; shift ;;
    -h|--help) sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) IMG="$1" ;;
  esac
  shift
done
for d in "$MODELS_DISK" "$DATA_DISK"; do
  [ -z "$d" ] || [ -f "$d" ] || { echo "error: no disk image at $d" >&2; exit 2; }
done

[ -f "$IMG" ] || { echo "error: no image at $IMG (run ./os-image/build-image.sh arm64 first)" >&2; exit 2; }
command -v node >/dev/null || { echo "error: node not found" >&2; exit 2; }
command -v npm >/dev/null || { echo "error: npm not found" >&2; exit 2; }
command -v hdiutil >/dev/null || { echo "error: hdiutil not found (this script is for macOS)" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-test.XXXXXX")"
MNT="$WORK/mnt"
MOUNTED=0
cleanup() {
  [ "$MOUNTED" = 1 ] && hdiutil detach "$MNT" >/dev/null 2>&1 || true
  rm -rf "$WORK"
}
trap cleanup EXIT

# 1. Take the initramfs out of the image (read-only mount of its FAT partition).
mkdir -p "$MNT"
hdiutil attach -readonly -nobrowse -imagekey diskimage-class=CRawDiskImage \
  -mountpoint "$MNT" "$IMG" >/dev/null
MOUNTED=1
[ -f "$MNT/boot/initramfs.cpio.gz" ] || { echo "error: $IMG has no boot/initramfs.cpio.gz" >&2; exit 2; }
if [ -f "$MNT/EFI/BOOT/BOOTX64.EFI" ] && [ ! -f "$MNT/EFI/BOOT/BOOTAA64.EFI" ]; then
  echo "error: $IMG is an x86_64 image; unkernel runs arm64 user space only" >&2
  exit 2
fi
cp "$MNT/boot/initramfs.cpio.gz" "$WORK/initramfs.cpio.gz"
hdiutil detach "$MNT" >/dev/null
MOUNTED=0

# A model in the image means real inference: more memory, more time, other checks.
HAS_MODEL=0
if gzip -dc "$WORK/initramfs.cpio.gz" | cpio -it 2>/dev/null | grep -q '^\(\./\)\{0,1\}models/.*\.gguf$'; then
  HAS_MODEL=1
fi
# A model on a models disk takes the place of a packed one (init prefers the disk).
[ -z "$MODELS_DISK" ] || HAS_MODEL=1
if [ "$HAS_MODEL" = 1 ]; then
  MEM="${AIRT_TEST_MEM:-1024}"; TIMEOUT="${AIRT_TEST_TIMEOUT:-400}"
else
  MEM="${AIRT_TEST_MEM:-512}"; TIMEOUT="${AIRT_TEST_TIMEOUT:-60}"
fi

# 2. Install unkernel once (no install scripts run; it has no dependencies).
UNK_DIR="${AIRT_CACHE_DIR:-$ROOT_DIR/dist/cache}/unkernel"
CLI="$UNK_DIR/node_modules/unkernel/dist/cli.mjs"
HAVE="$(node -p "try{require('$UNK_DIR/node_modules/unkernel/package.json').version}catch(e){''}" 2>/dev/null || true)"
if [ "$HAVE" != "$UNKERNEL_VERSION" ]; then
  echo "[test] installing unkernel@$UNKERNEL_VERSION into $UNK_DIR ..."
  mkdir -p "$UNK_DIR"
  npm install --ignore-scripts --no-audit --no-fund --loglevel=error \
    --prefix "$UNK_DIR" "unkernel@$UNKERNEL_VERSION" >/dev/null
fi

NODE_FLAGS=""
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
if [ "$NODE_MAJOR" -lt 24 ]; then
  NODE_FLAGS="--experimental-wasm-jspi"
  echo "[test] Node $(node --version) is older than 24: using $NODE_FLAGS (unsupported by unkernel, works on 23)"
fi

DISK_ARGS=()
[ -z "$MODELS_DISK" ] || DISK_ARGS+=(--disk "$MODELS_DISK:ro")
[ -z "$DATA_DISK" ] || DISK_ARGS+=(--disk "$DATA_DISK")
run_unkernel() {
  # shellcheck disable=SC2086
  node $NODE_FLAGS "$CLI" --initrd "$WORK/initramfs.cpio.gz" --no-net --mem "$MEM" --cpus "${AIRT_TEST_CPUS:-2}" ${DISK_ARGS[@]+"${DISK_ARGS[@]}"} "$@"
}

if [ "$SHELL_MODE" = 1 ]; then
  echo "[test] interactive AIRT-OS console; Ctrl-] quits"
  run_unkernel
  exit $?
fi

# 3. Boot, type commands, power off. {N} pauses N seconds, \n is Enter. The
#    commands are typed ahead: the shell runs each when the one before ends.
if [ "$HAS_MODEL" = 1 ]; then
  INPUT='{12}airt-cli ping\n{1}airt-cli chat --max 8 What is the capital of France?\n{1}airt-cli chat --max 6 Name one color.\n{1}airt-cli fork 1\n{1}airt-cli chat --session 3 --max 8 And of Italy?\n{1}airt-cli evict 1\n{1}airt-cli chat --session 1 --max 4 Thanks.\n{1}airt-cli stats\n{1}sync\n{1}poweroff -f\n'
else
  INPUT='{3}airt-cli ping\n{1}airt-cli create qwen3-4b 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16\n{1}airt-cli create qwen3-4b 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16\n{1}airt-cli fork 1\n{1}airt-cli evict 1\n{1}airt-cli stats\n{1}poweroff -f\n'
fi
LOG="$WORK/console.log"
echo "[test] booting $(basename "$IMG") on unkernel (${MEM} MiB, timeout ${TIMEOUT}s) ..."
set +e
run_unkernel --timeout "$TIMEOUT" --input "$INPUT" >"$LOG" 2>&1
CODE=$?
[ -z "${AIRT_TEST_KEEP_LOG:-}" ] || cp "$LOG" "$AIRT_TEST_KEEP_LOG"
set -e

# 4. Check what the guest printed. Commands are typed ahead, so the terminal's
#    echo of one can land in the middle of the reply before it: the checks
#    read the log with every typed command line taken out.
FAILS=0
printf '%s' "$INPUT" | perl -pe 's/\{\d+\}//g; s/\\n/\n/g' >"$WORK/typed.txt"
TYPED="$WORK/typed.txt" perl -0777 -pe 'BEGIN { open my $f, "<", $ENV{TYPED} or die; @c = grep { length } split /\r?\n/, do { local $/; <$f> } } for my $c (@c) { s/\Q$c\E\r?\n//g }' "$LOG" >"$LOG.clean"
check() { # check "description" "fixed string expected in the console log" [-E: $2 is a regex]
  if grep -q "${3:--F}" -- "$2" "$LOG.clean"; then
    echo "  ok    $1"
  else
    echo "  FAIL  $1  (expected: $2)"
    FAILS=$((FAILS + 1))
  fi
}
check "kernel started /init"            "Run /init as init process"
check "init printed the banner"         "AIRT-OS v0.1.0"
check "airtd is listening"              "airtd v0.1.0 listening on /run/airtd.sock"
check "ping answers"                    '"status": "pong"'
if [ -n "$MODELS_DISK" ]; then
  check "the models disk is mounted read-only" "Models : disk airt-models \\(/dev/wd[a-z], read-only at /models\\)" -E
  check "airtd loaded the model from it"  "airtd: model .* loaded from /models/" -E
fi
if [ -n "$DATA_DISK" ]; then
  check "the data disk is mounted"        "Data   : disk airt-data \\(/dev/wd[a-z] at /data\\)" -E
fi
if [ "$HAS_MODEL" = 1 ]; then
  check "airtd loaded the model"          "airtd: model "
  check "the model answers a question"    "The capital of France is Paris"
  check "a second session reuses the cached system prompt" "(16 reused)"
  check "fork shares blocks"              '"status": "session_forked"'
  check "the fork remembers the conversation" "The capital of Italy is Rome"
  check "evict moves the session to swap" '"blocks_moved_to_ssd": 3'
  # 12 new prompt tokens when the first answer ended with its end marker,
  # 13 when --max 8 cut it off first (the marker is then added to the prompt).
  check "an evicted session continues"    '\[session 1: 1[23] prompt tokens' -E
  check "its blocks were read back"       '"ssd_reloads": 3'
else
  check "create makes a session"          '"session_id": 1'
  check "second create hits prefix cache" '"prefix_cache_hits": 1'
  check "fork shares blocks"              '"status": "session_forked"'
  check "evict moves a block to swap"     '"blocks_moved_to_ssd": 1'
fi
check "stats counts three sessions"     '"active_sessions": 3'
if [ "$CODE" -eq 0 ]; then
  echo "  ok    guest powered off cleanly"
else
  echo "  FAIL  unkernel exit code $CODE (0 power off, 124 timeout, 253 kernel panic, 254 wasm trap)"
  FAILS=$((FAILS + 1))
fi

# 5. With a models disk: the browser page's way in, airtd over vsock (a second boot).
if [ -n "$MODELS_DISK" ] && [ "$FAILS" -eq 0 ]; then
  echo "[test] booting again: airtd over vsock, as the browser page talks to it ..."
  VSOCK_ARGS=(--models "$MODELS_DISK" --mem "$MEM" --cpus "${AIRT_TEST_CPUS:-2}" --timeout "$TIMEOUT")
  [ -z "$DATA_DISK" ] || VSOCK_ARGS+=(--data "$DATA_DISK")
  # shellcheck disable=SC2086
  if ! node $NODE_FLAGS "$ROOT_DIR/os-image/web/vsock-check.mjs" \
      "$UNK_DIR/node_modules/unkernel/dist/node.mjs" "$WORK/initramfs.cpio.gz" "${VSOCK_ARGS[@]}"; then
    FAILS=$((FAILS + 1))
  fi
fi

if [ "$FAILS" -ne 0 ]; then
  echo ""
  echo "---- last 25 console lines ----"
  tail -25 "$LOG"
  echo ""
  echo "FAILED: $FAILS check(s)"
  exit 1
fi
if [ "$HAS_MODEL" = 1 ]; then
  grep -F "[session " "$LOG" | sed 's/^/  /'
  if [ -n "$MODELS_DISK" ]; then
    echo "PASSED: AIRT-OS boots on unkernel, its model on a models disk answers (console and vsock)"
  else
    echo "PASSED: AIRT-OS boots on unkernel and its model answers"
  fi
else
  echo "PASSED: AIRT-OS userland boots and answers on unkernel (no model in this image)"
fi
