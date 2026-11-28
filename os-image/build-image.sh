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

# 2. Download & cache minimal Alpine virt ISO (~50 MB) for kernel + signed UEFI GRUB + busybox and its musl loader
ISO_NAME="alpine-virt-${ALPINE_VER}-${ALPINE_ARCH}.iso"
ISO_PATH="$CACHE_DIR/$ISO_NAME"
if [ ! -f "$ISO_PATH" ]; then
  echo "[2/4] Downloading Alpine kernel & UEFI bootloader ($ISO_NAME)..."
  curl -fL "https://dl-cdn.alpinelinux.org/alpine/${ALPINE_BRANCH}/releases/${ALPINE_ARCH}/${ISO_NAME}" \
    -o "$ISO_PATH"
else
  echo "[2/4] Using cached $ISO_NAME"
fi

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
for cmd in sh mount mkdir ls cat echo clear sleep awk uname ps kill poweroff reboot; do
  ln -sf busybox "$WORK_DIR/initramfs/bin/$cmd"
done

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

(cd "$WORK_DIR/initramfs" && find . | cpio -o -H newc --quiet 2>/dev/null || find . | cpio -o -H newc) \
  | gzip -9 > "$WORK_DIR/esp/boot/initramfs.cpio.gz"

# 4. Assemble UEFI FAT32 bootable disk image using macOS built-in hdiutil
echo "[4/4] Building bootable UEFI image -> $OUT_IMG ..."
cp "$WORK_DIR/alpine/boot/vmlinuz-virt" "$WORK_DIR/esp/boot/vmlinuz"
cp "$WORK_DIR/alpine/efi/boot/${EFI_NAME}" "$WORK_DIR/esp/EFI/BOOT/${EFI_UPPER}"

cat <<EOF > "$WORK_DIR/esp/boot/grub/grub.cfg"
set default=0
set timeout=2

menuentry "AIRT-OS v0.1.0 (AI Runtime Appliance)" {
    linux /boot/vmlinuz $CONSOLES quiet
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
