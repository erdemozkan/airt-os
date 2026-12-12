#!/usr/bin/env bash
# Boot an AIRT-OS image in QEMU on this Mac, with an optional models disk,
# data disk and network. No root needed.
#
#   ./os-image/run-qemu.sh [options] IMAGE
#
#   --arch arm64|x86_64  the image's architecture (default: from its name;
#                        arm64 unless the name has x86_64 or amd64)
#   --models DISK        a models disk (make-models-disk.sh), attached read-only
#   --data DISK          a data disk (make-data-disk.sh), attached read-write
#   --net                a network card (QEMU's user network: the guest gets
#                        10.0.2.15 by DHCP and reaches the Mac at 10.0.2.2)
#   --port PORT          with --net: 127.0.0.1:PORT on the Mac forwards to the
#                        guest's port 8080 (default 18080)
#   --mem MiB            guest memory (default 2048)
#   --cpus N             guest CPUs (default 4)
#   --direct             boot the image's kernel and initramfs directly (no
#                        UEFI, no GRUB), so --append can add kernel arguments
#   --append "ARGS"      extra kernel arguments (implies --direct)
#   --headless           no console on this terminal; with --log, the serial
#                        console goes to the file
#   --log FILE           write the serial console to FILE (implies --headless)
#   --pidfile FILE       QEMU writes its pid there
#
# arm64 runs on the Mac's own CPU (HVF), so it is fast. x86_64 is emulated
# (TCG): it works on Apple silicon but is many times slower. Interactive: the
# serial console is this terminal; Ctrl-A X quits QEMU. The x86_64 image (not
# the selftest one) has its shell on the screen, so use --direct for a serial
# shell there.
set -euo pipefail

usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

ARCH=""; MODELS=""; DATA=""; NET=0; PORT=18080; MEM=2048; CPUS=4
DIRECT=0; APPEND=""; HEADLESS=0; LOG=""; PIDFILE=""; IMG=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --net) NET=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --direct) DIRECT=1; shift ;;
    --append) APPEND="$2"; DIRECT=1; shift 2 ;;
    --headless) HEADLESS=1; shift ;;
    --log) LOG="$2"; HEADLESS=1; shift 2 ;;
    --pidfile) PIDFILE="$2"; shift 2 ;;
    -h|--help) usage ;;
    -*) echo "error: unknown option $1" >&2; usage ;;
    *) [ -z "$IMG" ] || usage; IMG="$1"; shift ;;
  esac
done
[ -n "$IMG" ] || usage
[ -f "$IMG" ] || { echo "error: no image at $IMG" >&2; exit 2; }
[ -z "$MODELS" ] || [ -f "$MODELS" ] || { echo "error: no models disk at $MODELS" >&2; exit 2; }
[ -z "$DATA" ] || [ -f "$DATA" ] || { echo "error: no data disk at $DATA" >&2; exit 2; }
case "$PORT" in ''|*[!0-9]*) echo "error: --port needs a number" >&2; exit 2 ;; esac
[ "$PORT" -ge 1024 ] && [ "$PORT" -le 65535 ] || { echo "error: --port must be 1024-65535" >&2; exit 2; }
case "$MEM$CPUS" in *[!0-9]*) echo "error: --mem and --cpus need numbers" >&2; exit 2 ;; esac
if [ -z "$ARCH" ]; then
  case "$(basename "$IMG")" in *x86_64*|*amd64*) ARCH=x86_64 ;; *) ARCH=arm64 ;; esac
fi

QEMU_SHARE=""
for d in /opt/homebrew/share/qemu /usr/local/share/qemu; do
  [ -d "$d" ] && { QEMU_SHARE="$d"; break; }
done
[ -n "$QEMU_SHARE" ] || { echo "error: QEMU's firmware directory not found" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-qemu.XXXXXX")"
MNT="$WORK/mnt"; MOUNTED=0
cleanup() {
  [ "$MOUNTED" = 1 ] && hdiutil detach "$MNT" >/dev/null 2>&1 || true
  rm -rf "$WORK"
}
trap cleanup EXIT

case "$ARCH" in
  arm64|aarch64)
    QEMU=qemu-system-aarch64
    ARGS=(-machine virt -accel hvf -cpu host)
    CODE="$QEMU_SHARE/edk2-aarch64-code.fd"; VARS="$QEMU_SHARE/edk2-arm-vars.fd"
    CONSOLES="console=tty0 console=ttyAMA0,115200"
    ;;
  x86_64|amd64)
    QEMU=qemu-system-x86_64
    ARGS=(-machine q35 -accel tcg,thread=multi -cpu max)
    CODE="$QEMU_SHARE/edk2-x86_64-code.fd"; VARS="$QEMU_SHARE/edk2-i386-vars.fd"
    CONSOLES="console=tty0 console=ttyS0,115200"
    echo "[run-qemu] x86_64 is emulated (TCG): expect a slow boot and slow chats" >&2
    ;;
  *) echo "error: --arch must be arm64 or x86_64" >&2; exit 2 ;;
esac
command -v "$QEMU" >/dev/null || { echo "error: $QEMU not found" >&2; exit 2; }
ARGS+=(-m "$MEM" -smp "$CPUS" -nodefaults -no-user-config)

if [ "$DIRECT" = 1 ]; then
  # Kernel and initramfs out of the image's FAT partition (read-only mount).
  mkdir -p "$MNT"
  hdiutil attach -readonly -nobrowse -imagekey diskimage-class=CRawDiskImage \
    -mountpoint "$MNT" "$IMG" >/dev/null
  MOUNTED=1
  cp "$MNT/boot/vmlinuz" "$MNT/boot/initramfs.cpio.gz" "$WORK/"
  hdiutil detach "$MNT" >/dev/null
  MOUNTED=0
  ARGS+=(-kernel "$WORK/vmlinuz" -initrd "$WORK/initramfs.cpio.gz" -append "$CONSOLES $APPEND")
else
  # UEFI: the firmware read-only, its variables in a copy of their own.
  cp "$VARS" "$WORK/vars.fd"
  ARGS+=(-drive "if=pflash,format=raw,unit=0,readonly=on,file=$CODE"
         -drive "if=pflash,format=raw,unit=1,file=$WORK/vars.fd")
  # The boot image is read-only to the guest, so the file never changes.
  ARGS+=(-drive "if=none,id=boot,format=raw,readonly=on,file=$IMG" -device virtio-blk-pci,drive=boot,bootindex=0)
fi
# Random numbers from the Mac: without them the guest's random pool may take seconds to
# fill after a UEFI boot (the gateway's TLS key load waits for it).
ARGS+=(-object rng-random,id=rng0,filename=/dev/urandom -device virtio-rng-pci,rng=rng0)
[ -z "$MODELS" ] || ARGS+=(-drive "if=none,id=models,format=raw,readonly=on,file=$MODELS" -device virtio-blk-pci,drive=models)
[ -z "$DATA" ] || ARGS+=(-drive "if=none,id=data,format=raw,file=$DATA" -device virtio-blk-pci,drive=data)
if [ "$NET" = 1 ]; then
  # Port forwards bind to the Mac's loopback only.
  ARGS+=(-netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$PORT-:8080" -device virtio-net-pci,netdev=n0)
fi
[ "$ARCH" = arm64 ] || [ "$ARCH" = aarch64 ] || ARGS+=(-device VGA)
[ -z "$PIDFILE" ] || ARGS+=(-pidfile "$PIDFILE")

if [ "$HEADLESS" = 1 ]; then
  ARGS+=(-display none -monitor none)
  if [ -n "$LOG" ]; then ARGS+=(-serial "file:$LOG"); else ARGS+=(-serial null); fi
else
  ARGS+=(-nographic -serial mon:stdio)
fi

echo "[run-qemu] $QEMU ${ARGS[*]}" >&2
set +e
"$QEMU" "${ARGS[@]}"
CODE_RC=$?
set -e
exit "$CODE_RC"
