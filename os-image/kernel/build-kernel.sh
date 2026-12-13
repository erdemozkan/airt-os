#!/usr/bin/env bash
# Build the AIRT kernel on Linux (natively: arm64 on an arm64 machine, x86_64
# on an x86_64 one; set CROSS_COMPILE to build for the other).
#
#   os-image/kernel/build-kernel.sh --arch arm64|x86_64 --out DIR [--jobs N]
#                                   [--work DIR] [--config-only]
#
# Steps: fetch the pinned source (VERSION), check its SHA-256, apply our
# patches (patches/*.patch, in name order; a patch that only touches
# arch/arm64/ or only arch/x86/ is applied for that architecture only), start
# from Alpine's config (base/), merge airt.config (+ airt-<arch>.config if there is
# one), `make olddefconfig`, check every fragment line landed, build the kernel
# and modules, sign the modules with a key made for this build only (the
# private key is deleted afterwards), and write the outputs to --out:
#
#   arm64:  Image-airt (raw, for libkrun), vmlinuz-airt (EFI zboot)
#   x86_64: vmlinuz-airt (bzImage, EFI stub)
#   both:   modules-airt-<arch>.tar.gz (lib/modules/<release>/...),
#           modules.builtin, modules.builtin.modinfo, config-airt-<arch>,
#           diffconfig-airt-<arch>.txt (Alpine -> AIRT), config-check.txt,
#           module-signing-cert-<arch>.pem (public half only), build-info.txt,
#           the patches applied (as they are), SHA256SUMS
#
# --config-only stops after the config step (config, check and diffconfig).
# Needs: gcc, make, bc, bison, flex, libssl-dev, libelf-dev, cpio, kmod (depmod),
# python3, openssl, xz, curl, perl, tar, gzip, patch.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

die() { echo "build-kernel: $*" >&2; exit 1; }
log() { echo "==> $*"; }

usage() {
  sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

ARCH=""; OUT=""; WORK=""; CONFIG_ONLY=0
JOBS="$(nproc 2>/dev/null || echo 2)"
while [ $# -gt 0 ]; do
  case "$1" in
    --arch) ARCH="${2:-}"; shift 2 ;;
    --out) OUT="${2:-}"; shift 2 ;;
    --jobs) JOBS="${2:-}"; shift 2 ;;
    --work) WORK="${2:-}"; shift 2 ;;
    --config-only) CONFIG_ONLY=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 1 ;;
  esac
done

case "$ARCH" in
  arm64) KARCH=arm64; BASE_NAME=config-alpine-6.12.13-virt-aarch64; HOST_M=aarch64 ;;
  x86_64) KARCH=x86_64; BASE_NAME=config-alpine-6.12.13-virt-x86_64; HOST_M=x86_64 ;;
  *) die "--arch must be arm64 or x86_64" ;;
esac
[ -n "$OUT" ] || die "--out DIR is required"
case "$JOBS" in ''|*[!0-9]*) die "--jobs must be a number" ;; esac
[ "$(uname -s)" = Linux ] || die "this builds on Linux only"
if [ "$(uname -m)" != "$HOST_M" ] && [ -z "${CROSS_COMPILE:-}" ]; then
  die "host is $(uname -m); building $ARCH needs CROSS_COMPILE (e.g. ${HOST_M}-linux-gnu-)"
fi
for tool in curl sha256sum tar xz gzip make gcc bc bison flex openssl python3 perl depmod patch; do
  command -v "$tool" >/dev/null 2>&1 || die "missing tool: $tool"
done

# ---------------------------------------------------------------- inputs
VERSION_FILE="$HERE/VERSION"
val() {
  local v
  v="$(sed -n "s/^$1=//p" "$VERSION_FILE" | tail -n 1)"
  [ -n "$v" ] || die "$1 missing from $VERSION_FILE"
  printf '%s' "$v"
}
KVER="$(val KERNEL_VERSION)"
KRELEASED="$(val KERNEL_RELEASED)"
KTARBALL="$(val KERNEL_TARBALL)"
KURL="$(val KERNEL_URL)"
KSHA="$(val KERNEL_SHA256)"
case "$KSHA" in *[!0-9a-f]*|"") die "KERNEL_SHA256 is not a hex SHA-256" ;; esac
[ "${#KSHA}" -eq 64 ] || die "KERNEL_SHA256 is not 64 hex digits"

BASE_CONFIG="$HERE/base/$BASE_NAME"
[ -f "$BASE_CONFIG" ] || die "missing $BASE_CONFIG"
FRAGMENTS=("$HERE/airt.config")
[ -f "$HERE/airt-$ARCH.config" ] && FRAGMENTS+=("$HERE/airt-$ARCH.config")

# Which architecture a patch is for, from the files it touches: all under
# arch/arm64/ -> arm64, all under arch/x86/ -> x86_64, anything else -> all.
patch_arch() {
  local files
  files="$(sed -n -e 's|^--- a/||p' -e 's|^+++ b/||p' "$1" | sed 's/[[:space:]].*$//' | sort -u)"
  [ -n "$files" ] || die "$(basename "$1"): no a/... b/... file names in it"
  if ! printf '%s\n' "$files" | grep -qv '^arch/arm64/'; then
    echo arm64
  elif ! printf '%s\n' "$files" | grep -qv '^arch/x86/'; then
    echo x86_64
  else
    echo all
  fi
}
ALL_PATCHES=()
for p in "$HERE"/patches/*.patch; do
  [ -f "$p" ] && ALL_PATCHES+=("$p")
done

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
WORK="${WORK:-${TMPDIR:-/tmp}/airt-kernel-work}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
case "$OUT/" in "$WORK"/*) die "--out must not be inside --work" ;; esac
SRC="$WORK/linux-$KVER"

# Reproducible build identity: the release date of the source, fixed user/host.
# LOCALVERSION comes from the config (CONFIG_LOCALVERSION="-airt"); the make
# variable is set empty so nothing else (such as a "+" for a dirty tree) is
# appended.
export SOURCE_DATE_EPOCH
SOURCE_DATE_EPOCH="$(date -u -d "$KRELEASED 00:00:00" +%s)"
export KBUILD_BUILD_TIMESTAMP
KBUILD_BUILD_TIMESTAMP="$(date -u -d "@$SOURCE_DATE_EPOCH" '+%a %b %e %H:%M:%S UTC %Y')"
export KBUILD_BUILD_USER=airt
export KBUILD_BUILD_HOST=airt-build
export LOCALVERSION=
export LC_ALL=C TZ=UTC
MAKE_ARGS=(ARCH="$KARCH" LOCALVERSION=)
[ -n "${CROSS_COMPILE:-}" ] && MAKE_ARGS+=(CROSS_COMPILE="$CROSS_COMPILE")

# The private signing key must not outlive the build, whatever happens.
remove_private_key() {
  rm -f "$SRC/certs/signing_key.pem" 2>/dev/null || true
}
trap remove_private_key EXIT

# ---------------------------------------------------------------- 1. source
TARBALL="$WORK/$KTARBALL"
if [ ! -f "$TARBALL" ]; then
  log "Fetching $KURL"
  curl -fL --retry 3 --proto '=https' --tlsv1.2 -o "$TARBALL.part" "$KURL"
  mv "$TARBALL.part" "$TARBALL"
fi
log "Checking SHA-256 of $KTARBALL"
GOT_SHA="$(sha256sum "$TARBALL" | cut -d' ' -f1)"
if [ "$GOT_SHA" != "$KSHA" ]; then
  rm -f "$TARBALL"
  die "SHA-256 mismatch for $KTARBALL: expected $KSHA, got $GOT_SHA (file deleted)"
fi

log "Unpacking into $SRC"
rm -rf "$SRC"
tar -xf "$TARBALL" -C "$WORK"
[ -f "$SRC/Makefile" ] || die "unpacked source not found at $SRC"

# Our patches, in name order; any hunk that does not apply exactly (no fuzz)
# stops the build.
PATCH_INFO=()
APPLIED_PATCHES=()
for p in ${ALL_PATCHES[@]+"${ALL_PATCHES[@]}"}; do
  name="$(basename "$p")"
  sum="$(sha256sum "$p" | cut -d' ' -f1)"
  for_arch="$(patch_arch "$p")"
  if [ "$for_arch" != all ] && [ "$for_arch" != "$ARCH" ]; then
    log "Skipping $name ($for_arch only)"
    PATCH_INFO+=("patch=$name sha256=$sum applied=no for=$for_arch")
    continue
  fi
  log "Applying $name"
  (cd "$SRC" && patch -p1 --forward --fuzz=0 --batch --no-backup-if-mismatch < "$p") \
    || die "$name did not apply cleanly to linux-$KVER"
  if [ -n "$(find "$SRC" -name '*.rej' -print -quit)" ]; then
    die "$name left .rej files in $SRC"
  fi
  PATCH_INFO+=("patch=$name sha256=$sum applied=yes for=$for_arch")
  APPLIED_PATCHES+=("$p")
done

# ---------------------------------------------------------------- 2. config
log "Merging config: $(basename "$BASE_CONFIG") + ${FRAGMENTS[*]##*/}"
cp "$BASE_CONFIG" "$SRC/.config.base"
(
  cd "$SRC"
  ARCH="$KARCH" scripts/kconfig/merge_config.sh -m -O "$SRC" .config.base "${FRAGMENTS[@]}"
  make "${MAKE_ARGS[@]}" olddefconfig
)

# Every fragment line must hold in the final config. "is not set" is also met
# by a symbol that no longer appears (its menu or dependency is off).
CHECK="$OUT/config-check.txt"
: > "$CHECK"
mismatches=0
for frag in "${FRAGMENTS[@]}"; do
  while IFS= read -r line; do
    sym=""; want=""
    case "$line" in
      CONFIG_*=*) sym="${line%%=*}"; want="${line#*=}" ;;
      "# CONFIG_"*" is not set") sym="${line#\# }"; sym="${sym%% is not set}"; want="n" ;;
      *) continue ;;
    esac
    got="$(grep -E "^${sym}=" "$SRC/.config" | head -n 1 || true)"
    if [ -n "$got" ]; then
      got="${got#*=}"
    else
      got="n"
    fi
    if [ "$got" = "$want" ]; then
      echo "ok        $sym=$want" >> "$CHECK"
    else
      echo "MISMATCH  $sym: wanted $want, got $got" >> "$CHECK"
      mismatches=$((mismatches + 1))
    fi
  done < "$frag"
done
cp "$SRC/.config" "$OUT/config-airt-$ARCH"
python3 "$SRC/scripts/diffconfig" "$BASE_CONFIG" "$SRC/.config" > "$OUT/diffconfig-airt-$ARCH.txt"
if [ "$mismatches" -gt 0 ]; then
  grep '^MISMATCH' "$CHECK" >&2
  die "$mismatches fragment option(s) did not end up as asked (see $CHECK)"
fi
log "Config check: all fragment options as asked"

KREL="$(make -s -C "$SRC" "${MAKE_ARGS[@]}" kernelrelease)"
log "Kernel release: $KREL"

write_build_info() {
  local f="$OUT/build-info.txt"
  {
    echo "kernel_release=$KREL"
    echo "kernel_version=$KVER"
    echo "arch=$ARCH"
    echo "source_url=$KURL"
    echo "source_sha256=$KSHA"
    echo "source_released=$KRELEASED"
    echo "base_config=$BASE_NAME"
    echo "base_config_sha256=$(sha256sum "$BASE_CONFIG" | cut -d' ' -f1)"
    for frag in "${FRAGMENTS[@]}"; do
      echo "fragment=$(basename "$frag") sha256=$(sha256sum "$frag" | cut -d' ' -f1)"
    done
    echo "patches=${#APPLIED_PATCHES[@]} applied of ${#ALL_PATCHES[@]}"
    for line in ${PATCH_INFO[@]+"${PATCH_INFO[@]}"}; do
      echo "$line"
    done
    echo "version_file_sha256=$(sha256sum "$VERSION_FILE" | cut -d' ' -f1)"
    echo "build_script_sha256=$(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
    echo "repo_commit=${GITHUB_SHA:-$(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)}"
    echo "kbuild_build_timestamp=$KBUILD_BUILD_TIMESTAMP"
    echo "kbuild_build_user=$KBUILD_BUILD_USER"
    echo "kbuild_build_host=$KBUILD_BUILD_HOST"
    echo "config_only=$CONFIG_ONLY"
    echo "host=$(uname -srm)"
    echo "gcc=$("${CROSS_COMPILE:-}gcc" --version | head -n 1)"
    echo "ld=$("${CROSS_COMPILE:-}ld" --version | head -n 1)"
    echo "make=$(make --version | head -n 1)"
    echo "openssl=$(openssl version)"
    echo "pahole=$(pahole --version 2>/dev/null || echo none)"
    echo "kmod=$(depmod --version 2>/dev/null | head -n 1)"
  } > "$f"
}

write_sums() {
  # The patches go out with the kernel (GPL-2.0: they are part of its source).
  for p in ${APPLIED_PATCHES[@]+"${APPLIED_PATCHES[@]}"}; do
    cp "$p" "$OUT/"
  done
  (cd "$OUT" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%f\n' | sort \
    | xargs sha256sum > SHA256SUMS)
}

if [ "$CONFIG_ONLY" = 1 ]; then
  write_build_info
  write_sums
  log "Config only: outputs in $OUT"
  exit 0
fi

# ---------------------------------------------------------------- 3. build
# A key pair for this build only (the kernel generates it because
# CONFIG_MODULE_SIG_KEY is the default path and the file is missing).
rm -f "$SRC/certs/signing_key.pem" "$SRC/certs/signing_key.x509"
case "$ARCH" in
  arm64) TARGETS=(Image vmlinuz.efi modules) ;;
  x86_64) TARGETS=(bzImage modules) ;;
esac
log "Building ${TARGETS[*]} with $JOBS jobs"
make -C "$SRC" "${MAKE_ARGS[@]}" -j"$JOBS" "${TARGETS[@]}"

STAGE="$WORK/stage-$ARCH"
rm -rf "$STAGE"
mkdir -p "$STAGE"
log "Installing and signing modules"
make -C "$SRC" "${MAKE_ARGS[@]}" INSTALL_MOD_PATH="$STAGE" INSTALL_MOD_STRIP=1 modules_install

# Modules are signed now; keep the public certificate, delete the private key.
openssl x509 -inform DER -in "$SRC/certs/signing_key.x509" -out "$OUT/module-signing-cert-$ARCH.pem"
remove_private_key
[ ! -e "$SRC/certs/signing_key.pem" ] || die "private signing key still present"

MODDIR="$STAGE/lib/modules/$KREL"
[ -d "$MODDIR" ] || die "modules not installed at $MODDIR"
rm -f "$MODDIR/build" "$MODDIR/source"
[ -f "$MODDIR/modules.builtin" ] || die "modules.builtin missing"
[ -s "$MODDIR/modules.dep" ] || die "modules.dep missing or empty (depmod did not run or could not read the modules)"
nmods="$(find "$MODDIR" -name '*.ko*' | wc -l)"
ndep="$(wc -l < "$MODDIR/modules.dep")"
[ "$ndep" -eq "$nmods" ] || die "modules.dep lists $ndep modules, $nmods are installed"

# ---------------------------------------------------------------- 4. outputs
case "$ARCH" in
  arm64)
    cp "$SRC/arch/arm64/boot/Image" "$OUT/Image-airt"
    cp "$SRC/arch/arm64/boot/vmlinuz.efi" "$OUT/vmlinuz-airt"
    ;;
  x86_64)
    cp "$SRC/arch/x86/boot/bzImage" "$OUT/vmlinuz-airt"
    ;;
esac
cp "$MODDIR/modules.builtin" "$OUT/modules.builtin"
cp "$MODDIR/modules.builtin.modinfo" "$OUT/modules.builtin.modinfo"
log "Packing modules"
tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
  -C "$STAGE" -cf - lib | gzip -n -9 > "$OUT/modules-airt-$ARCH.tar.gz"

write_build_info
echo "modules=$(find "$MODDIR" -name '*.ko*' | wc -l)" >> "$OUT/build-info.txt"

# Nothing private may leave the build.
if grep -rlE 'PRIVATE KEY' "$OUT" >/dev/null 2>&1; then
  die "a private key ended up in $OUT"
fi
write_sums
rm -rf "$STAGE"
log "Done: $KREL ($ARCH) in $OUT"
ls -l "$OUT"
