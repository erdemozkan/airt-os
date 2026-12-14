#!/usr/bin/env bash
# Pure native macOS bootable AIRT-OS UEFI image builder (ZERO Docker!).
# Uses only: rustup + rust-lld + curl + bsdtar + cpio + gzip + python3 + macOS hdiutil.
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
    OUT_NAME="airt-os-arm64.img"
    CONSOLES="console=tty0 console=ttyS0,115200 console=ttyAMA0,115200"
    ;;
  amd64|x86_64)
    RUST_TARGET="x86_64-unknown-linux-musl"
    ALPINE_ARCH="x86_64"
    EFI_NAME="bootx64.efi"
    EFI_UPPER="BOOTX64.EFI"
    OUT_NAME="airt-os-x86_64.img"
    # The last console is /dev/console, where init and the shell run: the
    # screen (tty0) on a PC or in UTM's window, with the serial port as well.
    CONSOLES="console=ttyS0,115200 console=tty0"
    ;;
  *) echo "Usage: $0 [arm64|amd64]" >&2; exit 1 ;;
esac

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# The kernel: AIRT_KERNEL=airt (default) boots our own build
# (os-image/kernel/README.md). AIRT_KERNEL_DIR names that build's output for
# this architecture (vmlinuz-airt, modules-airt-<arch>.tar.gz, SHA256SUMS);
# default dist/kernel/<arch>, where os-image/kernel/fetch-kernel.sh puts the
# pinned build (os-image/kernel/PINNED). Every file must match SHA256SUMS,
# and SHA256SUMS the pin; a build that is not the pinned one (built locally,
# say) is used only with AIRT_KERNEL_UNPINNED=1.
# AIRT_KERNEL=alpine boots Alpine's linux-virt from the pinned ISO, with its
# modules; that image is named ...-alpinek.img, so neither replaces the other.
AIRT_KERNEL="${AIRT_KERNEL:-airt}"
case "$AIRT_KERNEL" in
  alpine)
    OUT_NAME="${OUT_NAME%.img}-alpinek.img"
    ;;
  airt)
    case "$ARCH" in arm64|aarch64) KARCH=arm64 ;; *) KARCH=x86_64 ;; esac
    if [ -z "${AIRT_KERNEL_DIR:-}" ]; then
      AIRT_KERNEL_DIR="$ROOT_DIR/dist/kernel/$KARCH"
      if [ ! -d "$AIRT_KERNEL_DIR" ]; then
        echo "error: no kernel at $AIRT_KERNEL_DIR. Images boot our own kernel by default; either" >&2
        echo "       fetch the pinned build:   ./os-image/kernel/fetch-kernel.sh --arch $KARCH" >&2
        echo "       build it (on Linux):      os-image/kernel/build-kernel.sh --arch $KARCH --out DIR," >&2
        echo "                                 then AIRT_KERNEL_DIR=DIR AIRT_KERNEL_UNPINNED=1 $0 $ARCH" >&2
        echo "       or use Alpine's kernel:   AIRT_KERNEL=alpine $0 $ARCH" >&2
        exit 1
      fi
    fi
    AIRT_KERNEL_DIR="$(cd "$AIRT_KERNEL_DIR" && pwd)"
    for f in vmlinuz-airt "modules-airt-$KARCH.tar.gz" SHA256SUMS; do
      [ -f "$AIRT_KERNEL_DIR/$f" ] || { echo "error: no $f in $AIRT_KERNEL_DIR (a $KARCH kernel build?)" >&2; exit 1; }
    done
    # Every file the build listed must still have its checksum, and the list
    # must be the pinned build's.
    pin_rc=0
    "$ROOT_DIR/os-image/kernel/fetch-kernel.sh" --verify-only --arch "$KARCH" --dir "$AIRT_KERNEL_DIR" >/dev/null || pin_rc=$?
    case "$pin_rc" in
      0) ;;
      3)
        if [ "${AIRT_KERNEL_UNPINNED:-}" = 1 ]; then
          echo "note: $AIRT_KERNEL_DIR is not the pinned kernel build (os-image/kernel/PINNED); used because AIRT_KERNEL_UNPINNED=1" >&2
        else
          echo "error: $AIRT_KERNEL_DIR is not the pinned kernel build (os-image/kernel/PINNED)." >&2
          echo "       To build with it anyway (a kernel you built yourself): AIRT_KERNEL_UNPINNED=1" >&2
          exit 1
        fi
        ;;
      *) echo "error: $AIRT_KERNEL_DIR failed its checks (see above)" >&2; exit 1 ;;
    esac
    AIRT_KREL="$(tar -tzf "$AIRT_KERNEL_DIR/modules-airt-$KARCH.tar.gz" | sed -n 's|^lib/modules/\([^/]*\)/modules\.builtin$|\1|p' | head -n 1)"
    case "$AIRT_KREL" in *-airt) ;; *) echo "error: no lib/modules/<release>-airt/modules.builtin in modules-airt-$KARCH.tar.gz" >&2; exit 1 ;; esac
    echo "      kernel: $AIRT_KREL from $AIRT_KERNEL_DIR"
    # A reminder only (offline, never fails): a note when the pinned 6.12.y
    # is more than 30 days old, a warning when PINNED and VERSION disagree.
    "$ROOT_DIR/os-image/kernel/bump-kernel.sh" --age || true
    ;;
  *) echo "error: AIRT_KERNEL must be airt or alpine" >&2; exit 1 ;;
esac

# AIRT_SELFTEST=1: an image that checks itself at boot (CPU features, every
# kernel with airt-quality, one chat) and powers off, with the serial port as
# the main console so a headless VM's log holds the whole report.
QUIET="quiet"
if [ -n "${AIRT_SELFTEST:-}" ]; then
  OUT_NAME="${OUT_NAME%.img}-selftest.img"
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

cd "$ROOT_DIR"

# Where the image goes (AIRT_OUT_DIR, default dist) and where downloads are
# cached (AIRT_CACHE_DIR, default dist/cache); relative paths are taken from
# the repository's top directory.
OUT_DIR="${AIRT_OUT_DIR:-dist}"
CACHE_DIR="${AIRT_CACHE_DIR:-dist/cache}"
case "$OUT_DIR" in /*) ;; *) OUT_DIR="$ROOT_DIR/$OUT_DIR" ;; esac
case "$CACHE_DIR" in /*) ;; *) CACHE_DIR="$ROOT_DIR/$CACHE_DIR" ;; esac
OUT_IMG="$OUT_DIR/$OUT_NAME"

# Models packed into the image under /models (airtd loads the first at boot).
# AIRT_MODELS="a.gguf b.gguf" names them; unset, the test model is used if
# ./os-image/fetch-model.sh has downloaded it; AIRT_MODELS=none packs none.
# A packed model lives in RAM, so the machine needs its size twice over at
# boot: keep this for small models. With a models disk
# (os-image/make-models-disk.sh), build with AIRT_MODELS=none.
DEFAULT_MODEL="$CACHE_DIR/models/SmolLM2-135M-Instruct-Q8_0.gguf"
if [ -z "${AIRT_MODELS+set}" ]; then
  AIRT_MODELS=""
  [ -f "$DEFAULT_MODEL" ] && AIRT_MODELS="$DEFAULT_MODEL"
fi
[ "$AIRT_MODELS" = "none" ] && AIRT_MODELS=""

WORK_DIR="$OUT_DIR/_work_${ARCH}_${AIRT_KERNEL}"
mkdir -p "$CACHE_DIR" "$OUT_DIR"
rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR/alpine" "$WORK_DIR/initramfs/bin" "$WORK_DIR/initramfs/usr/bin" \
         "$WORK_DIR/initramfs/lib" \
         "$WORK_DIR/initramfs/proc" "$WORK_DIR/initramfs/sys" "$WORK_DIR/initramfs/dev" \
         "$WORK_DIR/initramfs/tmp" "$WORK_DIR/initramfs/run" \
         "$WORK_DIR/initramfs/models" "$WORK_DIR/initramfs/data" \
         "$WORK_DIR/initramfs/usr/share/udhcpc" \
         "$WORK_DIR/esp/EFI/BOOT" "$WORK_DIR/esp/boot/grub"

# 1. Cross-compile static Linux musl binaries natively on macOS using bundled rust-lld
echo "[1/4] Cross-compiling static airtd, airt-cli & airt-gateway ($RUST_TARGET)..."
if ! rustup target list --installed | grep -q "^${RUST_TARGET}$"; then
  rustup target add "$RUST_TARGET"
fi
# The gateway's TLS (rustls with ring) has some C and assembly: the Mac's clang
# builds it for the musl target with no musl headers, from ring's own headers
# and clang's built-in ones (__musl__ undefined so those do not look for
# musl's). CC_<target>, AR_<target> and CFLAGS_<target> already set win.
TARGET_ENV="$(echo "$RUST_TARGET" | tr '-' '_')"
TARGET_CC="clang"; [ -x /usr/bin/clang ] && TARGET_CC="/usr/bin/clang"
TARGET_AR="ar"; [ -x /usr/bin/ar ] && TARGET_AR="/usr/bin/ar"
[ -n "$(printenv "CC_$TARGET_ENV" || true)" ] || export "CC_$TARGET_ENV=$TARGET_CC"
[ -n "$(printenv "AR_$TARGET_ENV" || true)" ] || export "AR_$TARGET_ENV=$TARGET_AR"
[ -n "$(printenv "CFLAGS_$TARGET_ENV" || true)" ] || export "CFLAGS_$TARGET_ENV=-U__musl__ -ffreestanding -nostdlibinc -DRING_CORE_NOSTDLIBINC=1"
RUSTFLAGS="-C linker=rust-lld -C link-self-contained=yes" \
  cargo build --release --target "$RUST_TARGET" --no-default-features -p airtd -p airt-cli -p airt-gateway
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
tar -xf "$ISO_PATH" -C "$WORK_DIR/alpine" boot/vmlinuz-virt boot/initramfs-virt boot/modloop-virt "efi/boot/${EFI_NAME}"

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
           grep cut head tail cp mv rm setsid dmesg free loadkmap zcat gunzip \
           umount sync df stat chown chmod id su findfs blkid \
           ip hostname udhcpc wget ping nslookup nc; do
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

# Users (root, and airt, which runs airtd and the gateway when the gateway is
# on), the host name, and udhcpc's hook for DHCP.
printf 'root:x:0:0:root:/root:/bin/sh\nairt:x:1000:1000:airt:/var/empty:/sbin/nologin\n' \
  > "$WORK_DIR/initramfs/etc/passwd"
printf 'root:x:0:\nairt:x:1000:\n' > "$WORK_DIR/initramfs/etc/group"
echo "airt-os" > "$WORK_DIR/initramfs/etc/hostname"
printf '127.0.0.1\tlocalhost airt-os\n::1\tlocalhost\n' > "$WORK_DIR/initramfs/etc/hosts"
cp "os-image/udhcpc.script" "$WORK_DIR/initramfs/usr/share/udhcpc/default.script"
chmod 0755 "$WORK_DIR/initramfs/usr/share/udhcpc/default.script"

# Kernel modules for a screen and a keyboard (Alpine's kernel builds them as
# modules): the firmware's framebuffer (simpledrm) shows the console on a
# VM's or PC's screen, and the USB and virtio drivers bring in a keyboard. /init
# loads them with busybox modprobe. Taken from Alpine's initramfs, which has
# the ones a VM needs, with modules.dep so modprobe finds what each depends on.
tar -xf "$WORK_DIR/alpine/boot/initramfs-virt" -C "$WORK_DIR/stock_initrd" lib/modules
# The modules beyond the screen's: disks (virtio, SCSI, NVMe, SATA), ext4 for
# the models and data disks, network cards (virtio, Intel e1000/e1000e) with
# af_packet, which DHCP needs, and virtio-rng (see below).
EXTRA_MODULES="virtio_blk virtio_scsi sd_mod nvme ahci ext4 crc32c_generic crc32c-intel
               virtio_net e1000 e1000e af_packet virtio-rng"
if [ "$AIRT_KERNEL" = airt ]; then
  # Our kernel: the same modules by name, from its own tarball. The ones it has
  # built in (virtio's transports, disk, network, rng and console, ext4,
  # af_packet, the virtio GPU) drop out; modules.builtin goes in, so busybox
  # modprobe treats them as loaded. modules.dep is written for the modules
  # kept, from each one's own dependency list.
  STOCK_MODULES="$(cd "$WORK_DIR/stock_initrd/lib/modules"/* && for sub in gpu video i2c usb hid virtio input; do
      if [ -d "kernel/drivers/$sub" ]; then find "kernel/drivers/$sub" -name '*.ko*' -type f; fi; done | sed 's|.*/||; s|\.ko.*||' | sort -u)"
  # shellcheck disable=SC2086
  python3 -I os-image/kernel/pick-modules.py "$AIRT_KERNEL_DIR/modules-airt-$KARCH.tar.gz" "$AIRT_KREL" \
    "$WORK_DIR/initramfs" $STOCK_MODULES $EXTRA_MODULES > "$WORK_DIR/modules.txt"
  echo "      kernel $AIRT_KREL: $(grep -c '^module ' "$WORK_DIR/modules.txt") modules kept, $(grep -c '^builtin ' "$WORK_DIR/modules.txt") built in"
fi
# Alpine's kernel: its modules from initramfs-virt and the modloop.
[ "$AIRT_KERNEL" = airt ] || for mdir in "$WORK_DIR"/stock_initrd/lib/modules/*; do
  kver="$(basename "$mdir")"
  mkdir -p "$WORK_DIR/initramfs/lib/modules/$kver/kernel/drivers"
  for sub in gpu video i2c usb hid virtio input; do
    [ -d "$mdir/kernel/drivers/$sub" ] && cp -R "$mdir/kernel/drivers/$sub" "$WORK_DIR/initramfs/lib/modules/$kver/kernel/drivers/"
  done
  # Disks (virtio, SCSI, NVMe, SATA), ext4 for the models and data disks, and
  # network cards (virtio, Intel e1000/e1000e) with af_packet, which DHCP
  # needs. initramfs-virt lacks some of these (af_packet, e1000), so they come
  # from the modloop in the same pinned ISO (every module of this kernel, in a
  # squashfs that os-image/squashfs-extract.py reads), with its modules.dep and
  # what each module depends on. Ones built into this kernel are skipped.
  # virtio-rng: the host's random numbers (QEMU's virtio-rng-pci, libkrun's
  # virtio-rng), so the kernel's random pool is ready early in boot.
  ML_DIR="$WORK_DIR/modloop"
  python3 -I os-image/squashfs-extract.py "$WORK_DIR/alpine/boot/modloop-virt" "$ML_DIR" \
    "modules/$kver/modules.dep" "modules/$kver/modules.alias" "modules/$kver/modules.softdep" \
    "modules/$kver/modules.symbols" "modules/$kver/modules.builtin" "modules/$kver/modules.order"
  cp "$ML_DIR/modules/$kver"/modules.* "$WORK_DIR/initramfs/lib/modules/$kver/"
  ko_files=""
  for mod in $EXTRA_MODULES; do
    dep_line="$(grep -E "(^|/)${mod}\.ko(\.[a-z]+)?:" "$ML_DIR/modules/$kver/modules.dep" || true)"
    [ -n "$dep_line" ] || continue
    for f in ${dep_line%%:*} ${dep_line#*:}; do ko_files="$ko_files modules/$kver/$f"; done
  done
  # shellcheck disable=SC2086
  python3 -I os-image/squashfs-extract.py "$WORK_DIR/alpine/boot/modloop-virt" "$ML_DIR" $ko_files
  (cd "$ML_DIR/modules/$kver" && find kernel -name '*.ko*' -type f) | while read -r f; do
    mkdir -p "$WORK_DIR/initramfs/lib/modules/$kver/$(dirname "$f")"
    cp "$ML_DIR/modules/$kver/$f" "$WORK_DIR/initramfs/lib/modules/$kver/$f"
  done
done
mkdir -p "$WORK_DIR/initramfs/sbin"
ln -sf ../bin/busybox "$WORK_DIR/initramfs/sbin/modprobe"

cp "target/${RUST_TARGET}/release/airtd" "$WORK_DIR/initramfs/usr/bin/airtd"
cp "target/${RUST_TARGET}/release/airt-cli" "$WORK_DIR/initramfs/usr/bin/airt-cli"
cp "target/${RUST_TARGET}/release/examples/quality" "$WORK_DIR/initramfs/usr/bin/airt-quality"
cp "os-image/init" "$WORK_DIR/initramfs/init"
# The HTTP gateway (crates/airt-gateway), when it has been built for this
# target; AIRT_GATEWAY_BIN names another file.
GATEWAY_BIN="${AIRT_GATEWAY_BIN:-target/${RUST_TARGET}/release/airt-gateway}"
if [ -f "$GATEWAY_BIN" ]; then
  cp "$GATEWAY_BIN" "$WORK_DIR/initramfs/usr/bin/airt-gateway"
  chmod 0755 "$WORK_DIR/initramfs/usr/bin/airt-gateway"
  echo "      + airt-gateway ($GATEWAY_BIN)"
elif [ -n "${AIRT_GATEWAY_BIN:-}" ]; then
  echo "error: AIRT_GATEWAY_BIN=$AIRT_GATEWAY_BIN not found" >&2
  exit 1
fi
chmod +x "$WORK_DIR/initramfs/init" "$WORK_DIR/initramfs/usr/bin/airtd" "$WORK_DIR/initramfs/usr/bin/airt-cli" "$WORK_DIR/initramfs/usr/bin/airt-quality"

for model in $AIRT_MODELS; do
  [ -f "$model" ] || { echo "error: model $model not found" >&2; exit 1; }
  cp "$model" "$WORK_DIR/initramfs/models/"
  echo "      + model $(basename "$model") ($(du -m "$model" | cut -f1) MiB)"
done

# Every file in the image belongs to root (uid 0, gid 0), not to the user who builds it
# (-R 0:0 sets the owner in the archive; macOS's bsdcpio and GNU cpio both take it).
(cd "$WORK_DIR/initramfs" && find . | cpio -o -H newc -R 0:0 --quiet) \
  | gzip -9 > "$WORK_DIR/esp/boot/initramfs.cpio.gz"

# 4. Assemble UEFI FAT32 bootable disk image using macOS built-in hdiutil
echo "[4/4] Building bootable UEFI image -> $OUT_IMG ..."
if [ "$AIRT_KERNEL" = airt ]; then
  cp "$AIRT_KERNEL_DIR/vmlinuz-airt" "$WORK_DIR/esp/boot/vmlinuz"
else
  cp "$WORK_DIR/alpine/boot/vmlinuz-virt" "$WORK_DIR/esp/boot/vmlinuz"
fi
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
echo "Built bootable UEFI image (ZERO Docker): $OUT_IMG"
ls -lh "$OUT_IMG"
echo ""
if [ "$ARCH" = "arm64" ]; then
  echo "Run in UTM (M3 Air): Create New VM -> Virtualize -> Linux -> Import Drive -> select $OUT_IMG"
else
  echo "Run in UTM on an Intel Mac: Create New VM -> Virtualize -> Linux -> Import Drive -> select $OUT_IMG"
  echo "  (Virtualize runs it on the real CPU, so the AVX2 kernels are used; on Apple silicon only Emulate exists)"
  echo "Flash to USB (2017 Intel MBP): sudo dd if=$OUT_IMG of=/dev/rdiskX bs=4m status=progress"
fi
