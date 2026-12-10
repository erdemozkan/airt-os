#!/usr/bin/env bash
# Pure native macOS bootable AIRT-OS UEFI image builder (ZERO Docker!).
# Uses only: rustup + rust-lld + curl + bsdtar + cpio + gzip + macOS hdiutil.
set -euo pipefail

ARCH="${1:-arm64}"
ALPINE_VER="3.21.3"
ALPINE_BRANCH="v3.21"

case "$ARCH" in
  arm64|aarch64)
    RUST_TARGET="aarch64-unknown-linux-musl"
    ALPINE_ARCH="aarch64"
    EFI_NAME="bootaa64.efi"
    EFI_UPPER="BOOTAA64.EFI"
    OUT_IMG="dist/airt-os-arm64.img"
    CONSOLES="console=tty0 console=ttyS0,115200 console=ttyAMA0,115200"
    ;;
  amd64|x86_64)
    RUST_TARGET="x86_64-unknown-linux-musl"
    ALPINE_ARCH="x86_64"
    EFI_NAME="bootx64.efi"
    EFI_UPPER="BOOTX64.EFI"
    OUT_IMG="dist/airt-os-x86_64.img"
    # The last console is /dev/console, where init and the shell run: the
    # screen (tty0) on a PC or in UTM's window, with the serial port as well.
    CONSOLES="console=ttyS0,115200 console=tty0"
    ;;
esac

# AIRT_SELFTEST=1: an image that checks itself at boot (CPU features, every
# kernel with airt-quality, one chat) and powers off, with the serial port as
# the main console so a headless VM's log holds the whole report.
QUIET="quiet"
if [ -n "${AIRT_SELFTEST:-}" ]; then
  OUT_IMG="${OUT_IMG%.img}-selftest.img"
  # The serial port the machine has goes last (an absent one there would leave
  # /dev/console on the screen), and the kernel log is kept, from its first
  # lines on (earlycon), so a hang shows where it stopped.
  case "$ARCH" in
    arm64|aarch64) CONSOLES="console=tty0 console=ttyS0,115200 console=ttyAMA0,115200 earlycon" ;;
    *) CONSOLES="console=tty0 console=ttyS0,115200 earlycon=uart8250,io,0x3f8,115200" ;;
  esac
  CONSOLES="$CONSOLES airt.selftest"
  QUIET=""
fi
case "$ARCH" in
  *) ;;
  *)
    echo "Usage: $0 [arm64|amd64]"
    echo "  arm64 -> Native UTM VM image for 2024 M3 MacBook Air"
    echo "  amd64 -> Bootable USB / UTM x86_64 image for 2017 Intel MacBook Pro"
    exit 1
    ;;
esac

# Alpine's busybox is dynamically linked against musl, so the initramfs must
# carry musl's loader (which is also its libc) or the kernel cannot run /init.
MUSL_LD="ld-musl-${ALPINE_ARCH}.so.1"
MUSL_LIBC="libc.musl-${ALPINE_ARCH}.so.1"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

# Models packed into the image under /models (airtd loads the first at boot).
# AIRT_MODELS="a.gguf b.gguf" names them; unset, the test model is used if
# ./os-image/fetch-model.sh has downloaded it; AIRT_MODELS=none packs none.
# A packed model lives in RAM, so the machine needs its size twice over at
# boot: keep this for small models.
DEFAULT_MODEL="$ROOT_DIR/dist/cache/models/SmolLM2-135M-Instruct-Q8_0.gguf"
if [ -z "${AIRT_MODELS+set}" ]; then
  AIRT_MODELS=""
  [ -f "$DEFAULT_MODEL" ] && AIRT_MODELS="$DEFAULT_MODEL"
fi
[ "$AIRT_MODELS" = "none" ] && AIRT_MODELS=""

CACHE_DIR="$ROOT_DIR/dist/cache"
WORK_DIR="$ROOT_DIR/dist/_work_${ARCH}"
mkdir -p "$CACHE_DIR" "$ROOT_DIR/dist"
rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR/alpine" "$WORK_DIR/initramfs/bin" "$WORK_DIR/initramfs/usr/bin" \
         "$WORK_DIR/initramfs/lib" \
         "$WORK_DIR/initramfs/proc" "$WORK_DIR/initramfs/sys" "$WORK_DIR/initramfs/dev" \
         "$WORK_DIR/initramfs/tmp" "$WORK_DIR/initramfs/run" \
         "$WORK_DIR/esp/EFI/BOOT" "$WORK_DIR/esp/boot/grub"

# 1. Cross-compile static Linux musl binaries natively on macOS using bundled rust-lld
echo "[1/4] Cross-compiling static airtd & airt-cli ($RUST_TARGET)..."
if ! rustup target list --installed | grep -q "^${RUST_TARGET}$"; then
  rustup target add "$RUST_TARGET"
fi
RUSTFLAGS="-C linker=rust-lld -C link-self-contained=yes" \
  cargo build --release --target "$RUST_TARGET" --no-default-features -p airtd -p airt-cli
# The quality gate, so a machine can check its own kernels: `airt-quality /models/X.gguf`
# runs every kernel its CPU has against the float reference and prints PASS or FAIL.
RUSTFLAGS="-C linker=rust-lld -C link-self-contained=yes" \
  cargo build --release --target "$RUST_TARGET" -p airt-engine --no-default-features --example quality

# verify_sha256 FILE SHA256: stop the build when FILE does not have that SHA-256.
verify_sha256() {
  echo "$2  $1" | shasum -a 256 -c - >/dev/null 2>&1 && return 0
  echo "error: $1 does not match its pinned SHA-256 ($2)." >&2
  echo "       Delete it to download it again; if a fresh download fails too, do not use it." >&2
  exit 1
}

# 2. Download & cache minimal Alpine virt ISO (~50 MB) for kernel + signed UEFI GRUB + busybox and its musl loader
# (SHA-256 values from Alpine's published .sha256 files for these releases).
ISO_NAME="alpine-virt-${ALPINE_VER}-${ALPINE_ARCH}.iso"
case "$ALPINE_ARCH" in
  aarch64) ISO_SHA256="693b5d99d00b27688617d3c64a12848d8961a9b4240d1472c3fe66a327c31c0b" ;;
  x86_64)  ISO_SHA256="f28171c35bbf623aa3cbaec4b8b29297f13095b892c1a283b15970f7eb490f2d" ;;
esac
ISO_PATH="$CACHE_DIR/$ISO_NAME"
if [ ! -f "$ISO_PATH" ]; then
  echo "[2/4] Downloading Alpine kernel & UEFI bootloader ($ISO_NAME)..."
  curl -fL "https://dl-cdn.alpinelinux.org/alpine/${ALPINE_BRANCH}/releases/${ALPINE_ARCH}/${ISO_NAME}" \
    -o "$ISO_PATH.part"
  if ! echo "$ISO_SHA256  $ISO_PATH.part" | shasum -a 256 -c - >/dev/null 2>&1; then
    rm -f "$ISO_PATH.part"
    echo "error: the downloaded $ISO_NAME does not match its pinned SHA-256 ($ISO_SHA256); nothing was kept" >&2
    exit 1
  fi
  mv "$ISO_PATH.part" "$ISO_PATH"
else
  echo "[2/4] Using cached $ISO_NAME"
fi
verify_sha256 "$ISO_PATH" "$ISO_SHA256"

# Keyboard layouts for the console (busybox loadkmap's binary keymaps, from
# Alpine's kbd-bkeymaps package; the same files serve every architecture).
# AIRT_KEYMAP=tr (Turkish Q), tr-f, de, fr, gb, ... picks the one loaded at boot;
# unset or "us" keeps the kernel's US layout. airt.keymap=NAME on the kernel
# command line overrides it, and in the shell:
#   zcat /usr/share/bkeymaps/de/de.bmap.gz | loadkmap
KEYMAPS_APK="kbd-bkeymaps-2.6.4-r2.apk"
KEYMAPS_SHA256="0a32fcbae3cecff61c4aeb265046dc3b485f0cfbb79b2fac7908dfdd12960a7e"
KEYMAPS_PATH="$CACHE_DIR/bkeymaps/$KEYMAPS_APK"
if [ ! -f "$KEYMAPS_PATH" ]; then
  echo "[2/4] Downloading keyboard layouts ($KEYMAPS_APK)..."
  mkdir -p "$CACHE_DIR/bkeymaps"
  curl -fL --http1.1 --retry 3 "https://dl-cdn.alpinelinux.org/alpine/${ALPINE_BRANCH}/main/x86_64/${KEYMAPS_APK}" \
    -o "$KEYMAPS_PATH"
fi
echo "$KEYMAPS_SHA256  $KEYMAPS_PATH" | shasum -a 256 -c - >/dev/null \
  || { echo "error: $KEYMAPS_PATH does not match its SHA-256" >&2; exit 1; }
AIRT_KEYMAP="${AIRT_KEYMAP:-us}"

# Extract kernel, GRUB EFI binary, and stock initramfs (for busybox) using macOS bsdtar
tar -xf "$ISO_PATH" -C "$WORK_DIR/alpine" boot/vmlinuz-virt boot/initramfs-virt "efi/boot/${EFI_NAME}"

# Extract busybox and the musl loader it needs from Alpine's initramfs-virt
# (tar fails here if either is missing, which stops the build).
mkdir -p "$WORK_DIR/stock_initrd"
tar -xf "$WORK_DIR/alpine/boot/initramfs-virt" -C "$WORK_DIR/stock_initrd" bin/busybox "lib/${MUSL_LD}"

# 3. Pack our custom minimal initramfs (PID 1 -> airtd + airt-cli)
echo "[3/4] Packing custom AIRT-OS initramfs..."
cp "$WORK_DIR/stock_initrd/bin/busybox" "$WORK_DIR/initramfs/bin/busybox"
chmod +x "$WORK_DIR/initramfs/bin/busybox"
cp "$WORK_DIR/stock_initrd/lib/${MUSL_LD}" "$WORK_DIR/initramfs/lib/${MUSL_LD}"
chmod +x "$WORK_DIR/initramfs/lib/${MUSL_LD}"
ln -sf "${MUSL_LD}" "$WORK_DIR/initramfs/lib/${MUSL_LIBC}"
for cmd in sh mount mkdir ls cat echo clear sleep awk uname ps kill poweroff reboot \
           grep cut head tail cp mv rm setsid dmesg free loadkmap zcat gunzip; do
  ln -sf busybox "$WORK_DIR/initramfs/bin/$cmd"
done

# Keyboard layouts (see AIRT_KEYMAP above): every layout, about 0.7 MiB, and
# the name of the one /init loads.
tar -xf "$KEYMAPS_PATH" -C "$WORK_DIR/initramfs" usr/share/bkeymaps 2>/dev/null \
  || tar -xf "$KEYMAPS_PATH" -C "$WORK_DIR/initramfs" usr/share/bkeymaps
if [ "$AIRT_KEYMAP" != "us" ] && [ ! -f "$WORK_DIR/initramfs/usr/share/bkeymaps/${AIRT_KEYMAP%%-*}/${AIRT_KEYMAP}.bmap.gz" ]; then
  echo "error: no keyboard layout '$AIRT_KEYMAP' (see the names in usr/share/bkeymaps of $KEYMAPS_APK)" >&2
  exit 1
fi
mkdir -p "$WORK_DIR/initramfs/etc"
echo "$AIRT_KEYMAP" > "$WORK_DIR/initramfs/etc/keymap"

# Kernel modules for a screen and a keyboard (Alpine's kernel builds them as
# modules): the firmware's framebuffer (simpledrm) shows the console on a
# VM's or PC's screen, and the USB and virtio drivers bring in a keyboard. /init
# loads them with busybox modprobe. Taken from Alpine's initramfs, which has
# the ones a VM needs, with modules.dep so modprobe finds what each depends on.
tar -xf "$WORK_DIR/alpine/boot/initramfs-virt" -C "$WORK_DIR/stock_initrd" lib/modules
for mdir in "$WORK_DIR"/stock_initrd/lib/modules/*; do
  kver="$(basename "$mdir")"
  mkdir -p "$WORK_DIR/initramfs/lib/modules/$kver/kernel/drivers"
  cp "$mdir"/modules.* "$WORK_DIR/initramfs/lib/modules/$kver/"
  for sub in gpu video i2c usb hid virtio input; do
    [ -d "$mdir/kernel/drivers/$sub" ] && cp -R "$mdir/kernel/drivers/$sub" "$WORK_DIR/initramfs/lib/modules/$kver/kernel/drivers/"
  done
done
mkdir -p "$WORK_DIR/initramfs/sbin"
ln -sf ../bin/busybox "$WORK_DIR/initramfs/sbin/modprobe"

cp "target/${RUST_TARGET}/release/airtd" "$WORK_DIR/initramfs/usr/bin/airtd"
cp "target/${RUST_TARGET}/release/airt-cli" "$WORK_DIR/initramfs/usr/bin/airt-cli"
cp "target/${RUST_TARGET}/release/examples/quality" "$WORK_DIR/initramfs/usr/bin/airt-quality"
cp "os-image/init" "$WORK_DIR/initramfs/init"
chmod +x "$WORK_DIR/initramfs/init" "$WORK_DIR/initramfs/usr/bin/airtd" "$WORK_DIR/initramfs/usr/bin/airt-cli" "$WORK_DIR/initramfs/usr/bin/airt-quality"

for model in $AIRT_MODELS; do
  [ -f "$model" ] || { echo "error: model $model not found" >&2; exit 1; }
  mkdir -p "$WORK_DIR/initramfs/models"
  cp "$model" "$WORK_DIR/initramfs/models/"
  echo "      + model $(basename "$model") ($(du -m "$model" | cut -f1) MiB)"
done

# Every file in the image belongs to root (uid 0, gid 0), not to the user who builds it
# (-R 0:0 sets the owner in the archive; macOS's bsdcpio and GNU cpio both take it).
(cd "$WORK_DIR/initramfs" && find . | cpio -o -H newc -R 0:0 --quiet) \
  | gzip -9 > "$WORK_DIR/esp/boot/initramfs.cpio.gz"

# 4. Assemble UEFI FAT32 bootable disk image using macOS built-in hdiutil
echo "[4/4] Building bootable UEFI image -> $OUT_IMG ..."
cp "$WORK_DIR/alpine/boot/vmlinuz-virt" "$WORK_DIR/esp/boot/vmlinuz"
cp "$WORK_DIR/alpine/efi/boot/${EFI_NAME}" "$WORK_DIR/esp/EFI/BOOT/${EFI_UPPER}"

cat <<EOF > "$WORK_DIR/esp/boot/grub/grub.cfg"
set default=0
set timeout=2

menuentry "AIRT-OS v0.1.0 (AI Runtime Appliance)" {
    linux /boot/vmlinuz $CONSOLES $QUIET
    initrd /boot/initramfs.cpio.gz
}
EOF

# 96 MiB, or more when packed models need it (contents plus room for the file system).
IMG_MB=$(( $(du -sm "$WORK_DIR/esp" | cut -f1) + 32 ))
[ "$IMG_MB" -lt 96 ] && IMG_MB=96

rm -f "$OUT_IMG" "${OUT_IMG}.dmg"
hdiutil create \
  -size "${IMG_MB}m" \
  -fs MS-DOS \
  -volname AIRTOS \
  -layout GPTSPUD \
  -srcfolder "$WORK_DIR/esp" \
  -format UDRW \
  -ov \
  "${OUT_IMG}.dmg" >/dev/null

mv "${OUT_IMG}.dmg" "$OUT_IMG"
rm -rf "$WORK_DIR"

echo ""
echo "Built bootable UEFI image (ZERO Docker): $ROOT_DIR/$OUT_IMG"
ls -lh "$OUT_IMG"
echo ""
if [ "$ARCH" = "arm64" ]; then
  echo "Run in UTM (M3 Air): Create New VM -> Virtualize -> Linux -> Import Drive -> select $OUT_IMG"
else
  echo "Run in UTM on an Intel Mac: Create New VM -> Virtualize -> Linux -> Import Drive -> select $OUT_IMG"
  echo "  (Virtualize runs it on the real CPU, so the AVX2 kernels are used; on Apple silicon only Emulate exists)"
  echo "Flash to USB (2017 Intel MBP): sudo dd if=$OUT_IMG of=/dev/rdiskX bs=4m status=progress"
fi
