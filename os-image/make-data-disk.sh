#!/usr/bin/env bash
# A data disk for AIRT-OS: an ext4 file system labelled airt-data. /init
# mounts it read-write at /data and keeps airtd's swap file and audit log in
# /data/airt/run (mode 0700, made at boot).
#
#   ./os-image/make-data-disk.sh [--tls DIR] OUT.img SIZE_MB [settings-file] [gateway-keys-file]
#
# settings-file becomes /data/airt/settings (KEY=VALUE lines, see
# os-image/README.md); gateway-keys-file becomes /data/airt/gateway-keys, mode
# 0600. --tls DIR copies DIR/cert.pem and DIR/key.pem (as made by
# make-tls-cert.sh) to /data/airt/tls/, the key mode 0600, for GATEWAY_TLS=on.
# Every file belongs to root. Pass "" to skip the settings file and still
# give a keys file. Needs e2fsprogs (Homebrew's keg is found without being on
# PATH); no mount and no root. OUT.img must not exist yet.
set -euo pipefail

usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
TLS_DIR=""
if [ "${1:-}" = --tls ]; then
  [ "$#" -ge 2 ] || usage
  TLS_DIR="$2"; shift 2
fi
[ "$#" -ge 2 ] && [ "$#" -le 4 ] || usage
OUT="$1"; SIZE_MB="$2"; SETTINGS="${3:-}"; KEYS="${4:-}"

E2BIN=""
for d in /opt/homebrew/opt/e2fsprogs/sbin /usr/local/opt/e2fsprogs/sbin /sbin /usr/sbin; do
  [ -x "$d/mkfs.ext4" ] && [ -x "$d/debugfs" ] && { E2BIN="$d"; break; }
done
[ -n "$E2BIN" ] || { echo "error: mkfs.ext4 and debugfs not found (e2fsprogs)" >&2; exit 2; }

case "$SIZE_MB" in ''|*[!0-9]*) echo "error: SIZE_MB must be a number" >&2; exit 2 ;; esac
[ "$SIZE_MB" -ge 64 ] || { echo "error: SIZE_MB must be 64 or more" >&2; exit 2; }
[ -e "$OUT" ] && { echo "error: $OUT exists; remove it first" >&2; exit 1; }
[ -z "$SETTINGS" ] || [ -f "$SETTINGS" ] || { echo "error: $SETTINGS is not a file" >&2; exit 1; }
[ -z "$KEYS" ] || [ -f "$KEYS" ] || { echo "error: $KEYS is not a file" >&2; exit 1; }
if [ -n "$TLS_DIR" ]; then
  for f in cert.pem key.pem; do
    [ -f "$TLS_DIR/$f" ] || { echo "error: $TLS_DIR/$f is not a file (make it with os-image/make-tls-cert.sh)" >&2; exit 1; }
  done
  grep -q -- '-----BEGIN CERTIFICATE-----' "$TLS_DIR/cert.pem" || { echo "error: $TLS_DIR/cert.pem has no certificate" >&2; exit 1; }
  grep -q -- '-----BEGIN .*PRIVATE KEY-----' "$TLS_DIR/key.pem" || { echo "error: $TLS_DIR/key.pem has no private key" >&2; exit 1; }
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-data.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
case "$WORK" in *[!A-Za-z0-9._/-]*) echo "error: temporary directory $WORK has unusual characters" >&2; exit 1 ;; esac

# The tree to copy in, then owners and modes fixed with debugfs (mkfs.ext4 -d
# keeps the builder's uid and gid).
mkdir -p "$WORK/root/airt"
FIX="sif airt uid 0
sif airt gid 0
sif airt mode 040755"
if [ -n "$SETTINGS" ]; then
  cp "$SETTINGS" "$WORK/root/airt/settings"
  FIX="$FIX
sif airt/settings uid 0
sif airt/settings gid 0
sif airt/settings mode 0100644"
fi
if [ -n "$KEYS" ]; then
  cp "$KEYS" "$WORK/root/airt/gateway-keys"
  FIX="$FIX
sif airt/gateway-keys uid 0
sif airt/gateway-keys gid 0
sif airt/gateway-keys mode 0100600"
fi
if [ -n "$TLS_DIR" ]; then
  mkdir -p "$WORK/root/airt/tls"
  (umask 077; cp "$TLS_DIR/key.pem" "$WORK/root/airt/tls/key.pem")
  cp "$TLS_DIR/cert.pem" "$WORK/root/airt/tls/cert.pem"
  FIX="$FIX
sif airt/tls uid 0
sif airt/tls gid 0
sif airt/tls mode 040755
sif airt/tls/cert.pem uid 0
sif airt/tls/cert.pem gid 0
sif airt/tls/cert.pem mode 0100644
sif airt/tls/key.pem uid 0
sif airt/tls/key.pem gid 0
sif airt/tls/key.pem mode 0100600"
fi
echo "$FIX" > "$WORK/cmds"

dd if=/dev/zero of="$OUT" bs=1048576 count=0 seek="$SIZE_MB" 2>/dev/null
"$E2BIN/mkfs.ext4" -q -F -L airt-data -b 4096 -m 1 -E root_owner=0:0 -d "$WORK/root" "$OUT"
"$E2BIN/debugfs" -w -f "$WORK/cmds" "$OUT" >"$WORK/debugfs.log" 2>&1 || { cat "$WORK/debugfs.log" >&2; rm -f "$OUT"; exit 1; }
if grep -qiE 'error|cannot|could not|not found' "$WORK/debugfs.log"; then
  cat "$WORK/debugfs.log" >&2
  rm -f "$OUT"
  echo "error: setting owners in $OUT failed" >&2
  exit 1
fi
"$E2BIN/e2fsck" -fn "$OUT" >/dev/null 2>&1 || { echo "error: e2fsck finds $OUT inconsistent" >&2; exit 1; }

echo "Data disk: $OUT ($SIZE_MB MiB, label airt-data)"
[ -z "$SETTINGS" ] || echo "  /data/airt/settings"
[ -z "$KEYS" ] || echo "  /data/airt/gateway-keys (0600)"
[ -z "$TLS_DIR" ] || echo "  /data/airt/tls/cert.pem, /data/airt/tls/key.pem (0600)"
