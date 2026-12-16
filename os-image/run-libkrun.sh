#!/usr/bin/env bash
# Boot an AIRT-OS arm64 image under libkrun on this Mac (Apple silicon,
# Hypervisor.framework), with an optional models disk, data disk and network.
# No root needed. Needs Homebrew's libkrun and libkrunfw.
#
#   ./os-image/run-libkrun.sh [options] IMAGE
#
#   --kernel airt|alpine|krunfw  airt (default): our own kernel
#                        (os-image/kernel) with the image's initramfs, for an
#                        image built with our kernel (build-image.sh's
#                        default, airt-os-arm64.img). The launcher adds a fresh
#                        random KASLR seed to its command line
#                        (airt.kaslr_seed=, which that kernel reads and
#                        overwrites with zeros). Without --kernel, an image
#                        with no airt kernel modules (an Alpine-kernel image)
#                        boots as with alpine. alpine: the image's own kernel
#                        and initramfs, as is (AIRT_KERNEL=alpine
#                        build-image.sh, *-alpinek.img). krunfw: libkrunfw's
#                        kernel (Linux 6.12, everything built in, no modules)
#                        booting the image's initramfs unpacked into a
#                        directory, as a virtio-fs root (that kernel cannot
#                        load an initramfs)
#   --airt-kernel FILE   with --kernel airt: the raw arm64 Image (Image-airt
#                        from the same kernel build as the image; default
#                        $AIRT_KERNEL_IMAGE, else dist/kernel/arm64/Image-airt
#                        when the image's vmlinuz is that build's
#                        vmlinuz-airt). Without one, the image's own vmlinuz
#                        is booted instead (EFI zboot, which libkrun unpacks
#                        first)
#   --models DISK        a models disk (make-models-disk.sh), read-only
#   --data DISK          a data disk (make-data-disk.sh), read-write
#   --port PORT          a network card on QEMU's user network (the guest gets
#                        10.0.2.15 by DHCP), with 127.0.0.1:PORT on the Mac
#                        forwarded to the guest's port 8080 (the gateway).
#                        Without it: no network card
#   --mem MiB            guest memory (default 2048)
#   --cpus N             guest CPUs (default 4)
#   --gpu                a virtio-gpu device for Vulkan through Venus
#                        (experimental; the guest needs Mesa's Venus driver).
#                        Off by default
#   --gpu-shm MiB        with --gpu: the host window for GPU memory the guest
#                        maps (guest-physical address space, not RAM;
#                        default 8192)
#   --append "ARGS"      extra kernel arguments
#   --log FILE           the console to FILE (no input)
#   --pidfile FILE       the VM process's pid goes there
#
# The launcher (os-image/libkrun/run-libkrun.c) is built into
# dist/libkrun/run-libkrun when missing or older than its source, and signed
# ad hoc with the hypervisor entitlement. Interactive: the console is this
# terminal; `poweroff -f` in the guest ends the VM (Ctrl-C too: the console
# is a serial port).
#
# The network: libkrun's own TSI (the guest's sockets carried by the Mac's)
# would put the gateway on the Mac's every address, and Alpine's kernel has
# no TSI; so a network card is used instead, on a stream socket served by a
# second, display-less QEMU process that runs only QEMU's user network (the
# same one run-qemu.sh --net uses), its port forward on 127.0.0.1 only.
set -euo pipefail

usage() { sed -n '2,58p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

KERNEL=""; MODELS=""; DATA=""; PORT=""; MEM=2048; CPUS=4
APPEND=""; LOG=""; PIDFILE=""; IMG=""; AIRT_IMAGE="${AIRT_KERNEL_IMAGE:-}"
GPU=0; GPU_SHM=8192
while [ "$#" -gt 0 ]; do
  case "$1" in
    --kernel) KERNEL="$2"; shift 2 ;;
    --airt-kernel) AIRT_IMAGE="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --gpu) GPU=1; shift ;;
    --gpu-shm) GPU_SHM="$2"; shift 2 ;;
    --append) APPEND="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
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
case "$KERNEL" in ""|alpine|krunfw|airt) ;; *) echo "error: --kernel must be alpine, krunfw or airt" >&2; exit 2 ;; esac
if [ "$KERNEL" = airt ] && [ -n "$AIRT_IMAGE" ] && [ ! -f "$AIRT_IMAGE" ]; then
  echo "error: no kernel at $AIRT_IMAGE (--airt-kernel / AIRT_KERNEL_IMAGE)" >&2; exit 2
fi
if [ -n "$PORT" ]; then
  case "$PORT" in *[!0-9]*) echo "error: --port needs a number" >&2; exit 2 ;; esac
  [ "$PORT" -ge 1024 ] && [ "$PORT" -le 65535 ] || { echo "error: --port must be 1024-65535" >&2; exit 2; }
fi
case "$MEM$CPUS" in *[!0-9]*) echo "error: --mem and --cpus need numbers" >&2; exit 2 ;; esac
case "$GPU_SHM" in ""|0|*[!0-9]*) echo "error: --gpu-shm needs a number above 0" >&2; exit 2 ;; esac
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "error: needs a Mac with Apple silicon" >&2; exit 2; }

KRUN=/opt/homebrew/opt/libkrun
[ -f "$KRUN/include/libkrun.h" ] || { echo "error: libkrun not found (brew install libkrun)" >&2; exit 2; }

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT_DIR/os-image/libkrun/run-libkrun.c"
ENT="$ROOT_DIR/os-image/libkrun/entitlements.plist"
BIN_DIR="${AIRT_KRUN_BIN_DIR:-$ROOT_DIR/dist/libkrun}"
BIN="$BIN_DIR/run-libkrun"
if [ ! -x "$BIN" ] || [ "$SRC" -nt "$BIN" ] || [ "$ENT" -nt "$BIN" ]; then
  mkdir -p "$BIN_DIR"
  echo "[run-libkrun] building $BIN" >&2
  clang -O2 -Wall -Wextra -I"$KRUN/include" -L"$KRUN/lib" -lkrun -Wl,-rpath,"$KRUN/lib" \
    -o "$BIN.tmp" "$SRC"
  codesign -s - -f --entitlements "$ENT" "$BIN.tmp" 2>/dev/null
  mv -f "$BIN.tmp" "$BIN"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-krun.XXXXXX")"
MNT="$WORK/mnt"; MOUNTED=0; NET_PID=""; VM_PID=""; STTY=""
cleanup() {
  [ -z "$VM_PID" ] || kill "$VM_PID" 2>/dev/null || true
  [ -z "$NET_PID" ] || kill "$NET_PID" 2>/dev/null || true
  [ -z "$STTY" ] || stty "$STTY" 2>/dev/null || true
  [ "$MOUNTED" = 1 ] && hdiutil detach "$MNT" >/dev/null 2>&1 || true
  rm -rf "$WORK"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Kernel and initramfs out of the image's FAT partition (read-only mount).
mkdir -p "$MNT"
hdiutil attach -readonly -nobrowse -imagekey diskimage-class=CRawDiskImage \
  -mountpoint "$MNT" "$IMG" >/dev/null
MOUNTED=1
cp "$MNT/boot/vmlinuz" "$MNT/boot/initramfs.cpio.gz" "$WORK/"
hdiutil detach "$MNT" >/dev/null
MOUNTED=0

# The release of the airt kernel modules in the image's initramfs, if any.
REL="$(gzip -dc "$WORK/initramfs.cpio.gz" | bsdtar -tf - 2>/dev/null | sed -n 's|^\(\./\)\{0,1\}lib/modules/\([^/]*-airt\)/modules\.builtin$|\2|p' | head -n 1)"
if [ -z "$KERNEL" ]; then
  KERNEL=airt
  if [ -z "$REL" ]; then
    echo "[run-libkrun] $IMG has no airt kernel modules: booting its own kernel (--kernel alpine)" >&2
    KERNEL=alpine
  fi
fi
# The default raw Image: the kernel build in dist/kernel/arm64 (fetch-kernel.sh),
# when the image's vmlinuz is that build's vmlinuz-airt.
KDIR="$ROOT_DIR/dist/kernel/arm64"
if [ "$KERNEL" = airt ] && [ -n "$REL" ] && [ -z "$AIRT_IMAGE" ] && [ -f "$KDIR/Image-airt" ] && [ -f "$KDIR/vmlinuz-airt" ]; then
  if [ "$(shasum -a 256 < "$WORK/vmlinuz")" = "$(shasum -a 256 < "$KDIR/vmlinuz-airt")" ]; then
    AIRT_IMAGE="$KDIR/Image-airt"
  else
    echo "[run-libkrun] the image's kernel is not the build in $KDIR: booting the image's vmlinuz" >&2
  fi
fi

ARGS=(-m "$MEM" -p "$CPUS")
if [ "$KERNEL" = alpine ]; then
  # The image's vmlinuz is an arm64 EFI zboot file (PE, gzip inside): libkrun
  # format 2. Its virtio-mmio is a module, so the console is the serial port
  # (ttyAMA0) and /init loads virtio_mmio before it looks for disks.
  ARGS+=(-s -k "$WORK/vmlinuz" -f 2 -i "$WORK/initramfs.cpio.gz"
         -c "console=ttyAMA0 quiet $APPEND")
elif [ "$KERNEL" = airt ]; then
  # Our kernel and the image's initramfs, whose modules must be that kernel's
  # (same release string). Its virtio-mmio is built in, but the console stays
  # on the serial port as with the others (libkrun's virtio console turns into
  # log lines when its input is not a terminal).
  [ -n "$REL" ] || { echo "error: $IMG has no airt kernel modules (an Alpine-kernel image: --kernel alpine)" >&2; exit 2; }
  if [ -n "$AIRT_IMAGE" ]; then
    # A raw arm64 Image: libkrun format 0, nothing to unpack.
    KREL="$(LC_ALL=C grep -a -o -m 1 'Linux version [^ ]*' "$AIRT_IMAGE" | head -n 1 | cut -d' ' -f3)"
    [ "$KREL" = "$REL" ] || { echo "error: $AIRT_IMAGE is release '${KREL:-unknown}', the image's modules are $REL" >&2; exit 2; }
    ARGS+=(-s -k "$AIRT_IMAGE" -f 0)
  else
    ARGS+=(-s -k "$WORK/vmlinuz" -f 2)
  fi
  # -K: the launcher appends airt.kaslr_seed=<random> to the command line
  # (libkrun gives the guest no other KASLR seed); never on its argv.
  ARGS+=(-i "$WORK/initramfs.cpio.gz" -c "console=ttyAMA0 quiet $APPEND" -K)
else
  # libkrunfw's kernel as a raw Image (what libkrun itself would load), so
  # the command line is ours; the initramfs, fresh for each boot, as the root.
  # The console is the serial port here too: libkrun's virtio console turns
  # into log lines when its input is not a terminal.
  "$BIN" -D "$WORK/krunfw-Image" 2>/dev/null
  mkdir -p "$WORK/root"
  gzip -dc "$WORK/initramfs.cpio.gz" | (cd "$WORK/root" && bsdtar -xf - 2>/dev/null) || true
  [ -x "$WORK/root/init" ] || { echo "error: could not unpack the initramfs" >&2; exit 1; }
  # Owners and modes as in the archive (root, its modes), not ours and the
  # umask's: libkrun's virtio-fs shows the guest what an xattr says.
  python3 -I -B "$ROOT_DIR/os-image/libkrun/root-owners.py" "$WORK/initramfs.cpio.gz" "$WORK/root"
  ARGS+=(-s -k "$WORK/krunfw-Image" -f 0 -r "$WORK/root" -n
         -c "console=ttyAMA0 root=/dev/root rootfstype=virtiofs rw init=/init quiet $APPEND")
fi
[ -z "$MODELS" ] || ARGS+=(-d "models:$MODELS:ro")
[ -z "$DATA" ] || ARGS+=(-d "data:$DATA:rw")
[ -z "$LOG" ] || ARGS+=(-l "$LOG")
[ "$GPU" = 0 ] || ARGS+=(-g "$GPU_SHM")

if [ -n "$PORT" ]; then
  command -v qemu-system-aarch64 >/dev/null || { echo "error: qemu-system-aarch64 not found (needed for --port)" >&2; exit 2; }
  SOCK="$WORK/net.sock"
  qemu-system-aarch64 -machine none -nodefaults -no-user-config -display none -monitor none -serial none \
    -netdev "user,id=u0,hostfwd=tcp:127.0.0.1:$PORT-10.0.2.15:8080" \
    -netdev "stream,id=s0,server=on,addr.type=unix,addr.path=$SOCK" \
    -netdev hubport,id=h0,hubid=0,netdev=u0 -netdev hubport,id=h1,hubid=0,netdev=s0 \
    >"$WORK/net.log" 2>&1 </dev/null &
  NET_PID=$!
  i=0
  while [ ! -S "$SOCK" ] && [ "$i" -lt 100 ] && kill -0 "$NET_PID" 2>/dev/null; do sleep 0.05; i=$((i + 1)); done
  [ -S "$SOCK" ] || { echo "error: the network helper did not start: $(cat "$WORK/net.log")" >&2; exit 1; }
  ARGS+=(-S "$SOCK")
fi

# A serial console in a terminal: no local echo or line editing (the guest
# does both); Ctrl-C still ends the VM.
if [ -z "$LOG" ] && [ -t 0 ]; then
  STTY="$(stty -g)"
  stty -echo -icanon
fi

echo "[run-libkrun] $BIN ${ARGS[*]}" >&2
# (In the background so the pid is known and the cleanup runs; the explicit
# <&0 keeps the terminal as its input.)
if [ -n "$LOG" ]; then "$BIN" "${ARGS[@]}" </dev/null & else "$BIN" "${ARGS[@]}" <&0 & fi
VM_PID=$!
[ -z "$PIDFILE" ] || echo "$VM_PID" > "$PIDFILE"
set +e
wait "$VM_PID"
RC=$?
set -e
VM_PID=""
exit "$RC"
