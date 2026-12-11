#!/usr/bin/env bash
# A models disk for AIRT-OS: an ext4 file system labelled airt-models with
# GGUF files in its top directory. /init mounts it read-only at /models and
# airtd loads the first *.gguf (sorted by name) at boot.
#
#   ./os-image/make-models-disk.sh OUT.img model1.gguf [model2.gguf ...]
#
# Needs e2fsprogs (mkfs.ext4 and debugfs; Homebrew's keg is found without
# being on PATH). No mount and no root: the files are written into the image
# with debugfs, owned by root (uid 0, gid 0) and read-only (mode 0444).
# The image is the files plus a small margin; it has no journal (the disk is
# only ever mounted read-only). OUT.img must not exist yet.
set -euo pipefail

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ "$#" -ge 2 ] || usage
OUT="$1"; shift

E2BIN=""
for d in /opt/homebrew/opt/e2fsprogs/sbin /usr/local/opt/e2fsprogs/sbin /sbin /usr/sbin; do
  [ -x "$d/mkfs.ext4" ] && [ -x "$d/debugfs" ] && { E2BIN="$d"; break; }
done
[ -n "$E2BIN" ] || { echo "error: mkfs.ext4 and debugfs not found (e2fsprogs)" >&2; exit 2; }

[ -e "$OUT" ] && { echo "error: $OUT exists; remove it first" >&2; exit 1; }

# Names go into debugfs commands: keep them to plain characters.
TOTAL=0
for m in "$@"; do
  [ -f "$m" ] || { echo "error: $m is not a file" >&2; exit 1; }
  name="$(basename "$m")"
  case "$name" in
    *.gguf) ;;
    *) echo "error: $name does not end in .gguf" >&2; exit 1 ;;
  esac
  case "$name" in
    *[!A-Za-z0-9._-]*) echo "error: $name: use only letters, digits, '.', '_' and '-' in model names" >&2; exit 1 ;;
  esac
  TOTAL=$(( TOTAL + $(stat -f %z "$m" 2>/dev/null || stat -c %s "$m") ))
done

# Size: the files, 3% for the file system's own blocks, and 16 MiB.
MB=$(( TOTAL / 1048576 * 103 / 100 + 16 ))

WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-models.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
case "$WORK" in *[!A-Za-z0-9._/-]*) echo "error: temporary directory $WORK has unusual characters" >&2; exit 1 ;; esac

# debugfs reads each file through a link with a plain name, so a source path
# with spaces in it still works; the sources are only read.
mkdir "$WORK/src"
: > "$WORK/cmds"
for m in "$@"; do
  name="$(basename "$m")"
  [ -e "$WORK/src/$name" ] && { echo "error: $name given twice" >&2; exit 1; }
  ln -s "$(cd "$(dirname "$m")" && pwd)/$name" "$WORK/src/$name"
  {
    echo "write $WORK/src/$name $name"
    echo "sif $name uid 0"
    echo "sif $name gid 0"
    echo "sif $name mode 0100444"
  } >> "$WORK/cmds"
done

dd if=/dev/zero of="$OUT" bs=1048576 count=0 seek="$MB" 2>/dev/null
"$E2BIN/mkfs.ext4" -q -F -L airt-models -b 4096 -O ^has_journal -m 0 -N 64 -E root_owner=0:0 "$OUT"
"$E2BIN/debugfs" -w -f "$WORK/cmds" "$OUT" >"$WORK/debugfs.log" 2>&1 || { cat "$WORK/debugfs.log" >&2; rm -f "$OUT"; exit 1; }
# debugfs reports a failed write on its output, not in its exit code.
if grep -qiE 'error|cannot|could not|not found|no space' "$WORK/debugfs.log"; then
  cat "$WORK/debugfs.log" >&2
  rm -f "$OUT"
  echo "error: writing the models into $OUT failed" >&2
  exit 1
fi
"$E2BIN/e2fsck" -fn "$OUT" >/dev/null 2>&1 || { echo "error: e2fsck finds $OUT inconsistent" >&2; exit 1; }

echo "Models disk: $OUT ($MB MiB, label airt-models)"
for m in "$@"; do echo "  $(basename "$m")"; done
