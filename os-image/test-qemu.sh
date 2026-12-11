#!/usr/bin/env bash
# Boot test for AIRT-OS in QEMU with a models disk, a data disk and the
# network: boots a selftest image (AIRT_SELFTEST=1 build-image.sh, best with
# AIRT_MODELS=none) headless and checks its serial log.
#
#   ./os-image/test-qemu.sh [options] IMAGE
#
#   --model FILE.gguf   the model for the models disk (default: the test model
#                       in $AIRT_CACHE_DIR/models, else dist/cache/models)
#   --plain IMAGE2      the image for the boot without disks (default IMAGE;
#                       a selftest image with a packed model also chats there)
#   --gateway           the image carries an airt-gateway: turn it on and
#                       check it starts as user airt and answers over HTTP
#   --tls               with --gateway: HTTPS (GATEWAY_TLS=on and a new
#                       certificate on the data disk); checks it answers over
#                       HTTPS with that certificate and refuses plain HTTP
#   --only-disks        only the first boot (for the slow x86_64 emulation)
#
# Boot 1: both disks and DHCP. Checks the models disk is mounted read-only and
#   the model comes from it, the data disk is mounted with airtd's runtime
#   directory (0700) on it, the settings were read (bad lines reported), the
#   guest got a 10.0.2.x address and fetched a file from a server on this Mac
#   (python3 -m http.server on 127.0.0.1), and a chat answered.
# Boot 2: no disk, no network: everything as before.
# Boot 3 (arm64): kernel booted directly with airt.net=static:... (and
#   airt.gateway=off with --gateway), which win over the settings file.
#
# Environment: AIRT_TEST_TIMEOUT (seconds per boot; default 900 for arm64,
# 3600 for x86_64), AIRT_TEST_LOG_DIR (keep the serial logs there).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CACHE_DIR="${AIRT_CACHE_DIR:-$ROOT_DIR/dist/cache}"
MODEL="$CACHE_DIR/models/SmolLM2-135M-Instruct-Q8_0.gguf"
PLAIN=""; GATEWAY=0; TLS=0; ONLY_DISKS=0; IMG=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --plain) PLAIN="$2"; shift 2 ;;
    --gateway) GATEWAY=1; shift ;;
    --tls) TLS=1; shift ;;
    --only-disks) ONLY_DISKS=1; shift ;;
    -h|--help) sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "error: unknown option $1" >&2; exit 2 ;;
    *) IMG="$1"; shift ;;
  esac
done
[ -n "$IMG" ] && [ -f "$IMG" ] || { echo "error: give a selftest image (AIRT_SELFTEST=1 ./os-image/build-image.sh arm64)" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "error: no model at $MODEL (--model FILE.gguf)" >&2; exit 2; }
PLAIN="${PLAIN:-$IMG}"
[ "$TLS" = 0 ] || [ "$GATEWAY" = 1 ] || { echo "error: --tls goes with --gateway" >&2; exit 2; }
case "$(basename "$IMG")" in *x86_64*|*amd64*) ARCH=x86_64; TIMEOUT="${AIRT_TEST_TIMEOUT:-3600}" ;; *) ARCH=arm64; TIMEOUT="${AIRT_TEST_TIMEOUT:-900}" ;; esac
command -v python3 >/dev/null || { echo "error: python3 not found" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-qemu-test.XXXXXX")"
HTTP_PID=""; QEMU_PIDFILE=""
stop_qemu() {
  # Only the QEMU this script started, by the pid it wrote.
  if [ -n "$QEMU_PIDFILE" ] && [ -s "$QEMU_PIDFILE" ]; then
    kill "$(cat "$QEMU_PIDFILE")" 2>/dev/null || true
  fi
}
cleanup() {
  stop_qemu
  if [ -n "$HTTP_PID" ]; then
    kill "$HTTP_PID" 2>/dev/null || true
    wait "$HTTP_PID" 2>/dev/null || true
  fi
  if [ -n "${AIRT_TEST_LOG_DIR:-}" ]; then
    mkdir -p "$AIRT_TEST_LOG_DIR"
    cp "$WORK"/boot*.log "$AIRT_TEST_LOG_DIR/" 2>/dev/null || true
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT

free_port() {
  python3 -I -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'
}

# A file for the guest to fetch, served on the Mac's loopback (the guest sees
# it as 10.0.2.2).
mkdir -p "$WORK/www"
TOKEN="airt-probe-$RANDOM$RANDOM"
echo "$TOKEN" > "$WORK/www/probe.txt"
HTTP_PORT="$(free_port)"
python3 -I -m http.server --bind 127.0.0.1 --directory "$WORK/www" "$HTTP_PORT" >"$WORK/http.log" 2>&1 &
HTTP_PID=$!
FWD_PORT="$(free_port)"
case "$FWD_PORT" in 8787|8790|8792) FWD_PORT="$(free_port)" ;; esac

# The disks: the model, and settings with one unknown key and one bad value
# (both must be reported and ignored), the test file and, with --gateway, a
# keys file.
"$ROOT_DIR/os-image/make-models-disk.sh" "$WORK/models.img" "$MODEL" >/dev/null
{
  echo "# test settings"
  echo "NET=dhcp"
  echo "COLOR=blue"
  echo "NET_GW=300.1.1.1"
  if [ "$GATEWAY" = 1 ]; then echo "GATEWAY=on"; echo "GATEWAY_PORT=8080"; fi
  if [ "$TLS" = 1 ]; then echo "GATEWAY_TLS=on"; fi
} > "$WORK/settings"
KEYS=""
if [ "$GATEWAY" = 1 ]; then
  echo "sk-test-$RANDOM$RANDOM" > "$WORK/keys"
  KEYS="$WORK/keys"
fi
TLS_ARGS=()
if [ "$TLS" = 1 ]; then
  "$ROOT_DIR/os-image/make-tls-cert.sh" "$WORK/tls" 10.0.2.15 >/dev/null
  TLS_ARGS=(--tls "$WORK/tls")
fi
"$ROOT_DIR/os-image/make-data-disk.sh" ${TLS_ARGS[@]+"${TLS_ARGS[@]}"} "$WORK/data.img" 256 "$WORK/settings" "$KEYS" >/dev/null
printf 'fetch http://10.0.2.2:%s/probe.txt\nquality off\n' "$HTTP_PORT" > "$WORK/selftest"
E2=/opt/homebrew/opt/e2fsprogs/sbin
[ -x "$E2/debugfs" ] || E2=/usr/local/opt/e2fsprogs/sbin
printf 'write %s airt/selftest\nsif airt/selftest uid 0\nsif airt/selftest gid 0\n' "$WORK/selftest" > "$WORK/selftest.cmds"
"$E2/debugfs" -w -f "$WORK/selftest.cmds" "$WORK/data.img" >/dev/null 2>&1

FAILS=0
check() { # check LOG "description" PATTERN [-E]: PATTERN (fixed, or a regex with -E) is in LOG
  if grep -q "${4:--F}" -- "$3" "$1"; then
    echo "  ok    $2"
  else
    echo "  FAIL  $2  (expected: $3)"
    FAILS=$((FAILS + 1))
  fi
}
check_not() { # check_not LOG "description" FIXED: FIXED is not in LOG
  if grep -qF -- "$3" "$1"; then
    echo "  FAIL  $2  (found: $3)"
    FAILS=$((FAILS + 1))
  else
    echo "  ok    $2"
  fi
}

# boot N LOG run-qemu-args...: boot until the guest powers off or the timeout.
HTTP_ANSWER=""; PLAIN_ANSWER=""
boot() {
  local log="$1"; shift
  QEMU_PIDFILE="$WORK/qemu.pid"
  rm -f "$QEMU_PIDFILE" "$log"
  "$ROOT_DIR/os-image/run-qemu.sh" --log "$log" --pidfile "$QEMU_PIDFILE" "$@" 2>"$log.qemu" &
  local rq=$! t=0
  HTTP_ANSWER=""; PLAIN_ANSWER=""
  while kill -0 "$rq" 2>/dev/null && [ "$t" -lt "$TIMEOUT" ]; do
    # With the gateway on, ask it over the forwarded port while the guest runs.
    if [ "$GATEWAY" = 1 ] && grep -q 'Gateway: airt-gateway on' "$log" 2>/dev/null; then
      if [ "$TLS" = 0 ] && [ -z "$HTTP_ANSWER" ]; then
        HTTP_ANSWER="$(curl -s -m 5 -i "http://127.0.0.1:$FWD_PORT/" 2>/dev/null | head -n 1 | tr -d '\r' || true)"
      elif [ "$TLS" = 1 ] && [ -z "$HTTP_ANSWER" ]; then
        # HTTPS with the test certificate (the first answer may take some seconds: the
        # guest may wait for random numbers before it can load the key).
        HTTP_ANSWER="$(curl -s -m 5 -i --cacert "$WORK/tls/ca.pem" "https://127.0.0.1:$FWD_PORT/health" 2>/dev/null | head -n 1 | tr -d '\r' || true)"
      fi
      if [ "$TLS" = 1 ] && [ -n "$HTTP_ANSWER" ] && [ -z "$PLAIN_ANSWER" ]; then
        # Then plain HTTP must get only the "use https" 400.
        PLAIN_ANSWER="$(curl -s -m 5 "http://127.0.0.1:$FWD_PORT/health" 2>/dev/null | head -c 300 || true)"
      fi
    fi
    sleep 2
    t=$((t + 2))
  done
  if kill -0 "$rq" 2>/dev/null; then
    echo "  FAIL  the guest did not power off within ${TIMEOUT}s; stopping QEMU"
    FAILS=$((FAILS + 1))
    stop_qemu
  fi
  wait "$rq" 2>/dev/null || true
  QEMU_PIDFILE=""
}

# 1. Both disks and the network.
echo "[test] boot 1: $(basename "$IMG") with a models disk, a data disk and DHCP (forward 127.0.0.1:$FWD_PORT) ..."
L1="$WORK/boot1.log"
boot "$L1" --arch "$ARCH" --models "$WORK/models.img" --data "$WORK/data.img" --net --port "$FWD_PORT" "$IMG"
MNAME="$(basename "$MODEL")"
check "$L1" "models disk found by label"             "[init] Models : disk airt-models"
check "$L1" "models disk mounted read-only"          ' /models ext4 ro,' -E
check "$L1" "the model comes from the models disk"   "[init] Model  : /models/$MNAME (models disk)"
check "$L1" "airtd loaded it"                        "airtd: model "
check "$L1" "data disk mounted read-write"           ' /data ext4 rw,' -E
check "$L1" "swap and audit log on the data disk"    "[init] Swap   : on the data disk (/data/airt/run, mode 0700)"
check "$L1" "runtime directory is 0700"              'runtime dir: 700 [a-z]+:[a-z]+ /data/airt/run' -E
check_not "$L1" "the swap file is not on a RAM file system" "on a RAM file system"
check "$L1" "settings read"                          "[init] Settings: /data/airt/settings read (NET=dhcp"
check "$L1" "an unknown settings key is reported"    "[init] settings line 3: unknown key, ignored"
check "$L1" "a bad settings value is reported"       "[init] settings line 4: bad value for NET_GW, ignored"
check "$L1" "DHCP gave a 10.0.2.x address"           '\[init\] Network: [a-z0-9]+ 10\.0\.2\.[0-9]+/[0-9]+, gateway 10\.0\.2\.2, dns [0-9.,]+ \(dhcp\)' -E
check "$L1" "the guest fetched a file from the Mac"  "fetch http://10.0.2.2:$HTTP_PORT/probe.txt: $TOKEN"
check "$L1" "a chat answered"                        "Paris"
check "$L1" "selftest finished"                      "=== AIRT SELFTEST DONE ==="
check "$L1" "data disk unmounted at the end"         "data disk unmounted"
if [ "$GATEWAY" = 1 ]; then
  check "$L1" "gateway started"                      "[init] Gateway: airt-gateway on 0.0.0.0:8080 (user airt"
  check "$L1" "airtd runs as airt with the gateway"  "airtd user: airt"
  check "$L1" "gateway runs as airt"                 'gateway pid [0-9]+ user: airt' -E
  if grep -q '^stub:' "$L1"; then
    check "$L1" "the gateway reaches airtd's socket" "stub: ping ok"
    check "$L1" "the gateway reads its keys file"    "stub: keys readable"
  fi
  if printf '%s' "$HTTP_ANSWER" | grep -q '^HTTP/1\.[01] '; then
    echo "  ok    the gateway answers on 127.0.0.1:$FWD_PORT ($HTTP_ANSWER)"
  else
    echo "  FAIL  no HTTP answer on 127.0.0.1:$FWD_PORT (got: '$HTTP_ANSWER')"
    FAILS=$((FAILS + 1))
  fi
  if [ "$TLS" = 1 ]; then
    check "$L1" "the gateway speaks HTTPS only"      "[init] Gateway: HTTPS only (certificate /data/airt/tls/cert.pem)"
    check "$L1" "the TLS key belongs to airt, 0600"  "tls key: 600 airt"
    if printf '%s' "$PLAIN_ANSWER" | grep -q 'https_required'; then
      echo "  ok    plain HTTP is refused (use https)"
    else
      echo "  FAIL  plain HTTP was not refused (got: '$PLAIN_ANSWER')"
      FAILS=$((FAILS + 1))
    fi
  fi
else
  check "$L1" "airtd runs as root without the gateway" "airtd user: root"
fi
if "$E2/e2fsck" -fn "$WORK/data.img" >/dev/null 2>&1; then
  echo "  ok    the data disk is clean after the boot (e2fsck -fn)"
else
  echo "  FAIL  e2fsck finds the data disk unclean"
  FAILS=$((FAILS + 1))
fi

if [ "$ONLY_DISKS" = 0 ]; then
  # 2. No disk, no network: as before the disks existed.
  echo "[test] boot 2: $(basename "$PLAIN") with no disk and no network ..."
  L2="$WORK/boot2.log"
  boot "$L2" --arch "$ARCH" "$PLAIN"
  check "$L2" "banner"                               "AIRT-OS v0.1.0"
  check "$L2" "no disks mounted"                     "no disks mounted"
  check_not "$L2" "no models disk"                   "[init] Models : disk"
  check "$L2" "swap stays in memory, as before"      "[init] Swap   : none (no disk); evicted cache blocks stay in memory"
  check "$L2" "network off"                          "[init] Network: off"
  check "$L2" "airtd listens on /run/airtd.sock"     "airtd v0.1.0 listening on /run/airtd.sock"
  check "$L2" "airtd runs as root"                   "airtd user: root"
  if grep -q '^\[init\] Model  : ' "$L2"; then
    check "$L2" "the packed model answers"           "Paris"
  fi
  check "$L2" "selftest finished"                    "=== AIRT SELFTEST DONE ==="

  if [ "$ARCH" = arm64 ]; then
    # 3. The kernel command line wins over the settings file.
    echo "[test] boot 3: kernel booted directly, airt.net=static:... on the command line ..."
    L3="$WORK/boot3.log"
    EXTRA="airt.selftest airt.net=static:10.0.2.15/24,10.0.2.2,10.0.2.3"
    [ "$GATEWAY" = 0 ] || EXTRA="$EXTRA airt.gateway=off"
    boot "$L3" --arch "$ARCH" --models "$WORK/models.img" --data "$WORK/data.img" --net --port "$FWD_PORT" --append "$EXTRA" "$IMG"
    check "$L3" "settings still read"                "[init] Settings: /data/airt/settings read (NET=dhcp"
    check "$L3" "static address from the command line" "[init] Network: eth0 10.0.2.15/24, gateway 10.0.2.2, dns 10.0.2.3 (static)"
    check "$L3" "the guest fetched a file from the Mac" "fetch http://10.0.2.2:$HTTP_PORT/probe.txt: $TOKEN"
    check "$L3" "the data disk mounts a second time" "[init] Swap   : on the data disk"
    check "$L3" "airtd runs as root"                 "airtd user: root"
    check_not "$L3" "no gateway"                     "[init] Gateway: airt-gateway on"
    check "$L3" "a chat answered"                    "Paris"
    check "$L3" "data disk unmounted at the end"     "data disk unmounted"
  fi
fi

if [ "$FAILS" -ne 0 ]; then
  for l in "$WORK"/boot*.log; do
    echo ""
    echo "---- last 30 lines of $(basename "$l") ----"
    tail -30 "$l"
  done
  echo ""
  echo "FAILED: $FAILS check(s)"
  exit 1
fi
echo "PASSED: AIRT-OS in QEMU ($ARCH) with disks and network"
