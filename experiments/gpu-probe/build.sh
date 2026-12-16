#!/usr/bin/env bash
# Build gpu-probe and libblob16k.so for an arm64 AIRT-OS guest (GPU phase 0,
# experiment).
#
#   ./experiments/gpu-probe/build.sh SYSROOT OUTDIR
#
# SYSROOT: a directory with the guest's musl (lib/ld-musl-aarch64.so.1) and
# the libgcc_s.so.1 that goes into the guest next to it (usr/lib or lib);
# OUTDIR: where gpu-probe and libblob16k.so go.
#
# Unlike the image's other programs (static musl), both are dynamically
# linked against musl: Mesa's Vulkan driver is a shared library, and a static
# musl binary cannot dlopen. So they link against the guest's own libc
# (musl's libc.so and dynamic loader are one file) with rust-lld, and Rust's
# std, linked dynamically on musl, needs libgcc_s.so.1 for unwinding.
# Nothing is downloaded; the target is the one build-image.sh installs.
set -euo pipefail

[ "$#" -eq 2 ] || { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
SYSROOT="$(cd "$1" && pwd)"
OUT="$2"
mkdir -p "$OUT"
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET=aarch64-unknown-linux-musl

LIBC="$SYSROOT/lib/ld-musl-aarch64.so.1"
[ -f "$LIBC" ] || { echo "error: no $LIBC" >&2; exit 2; }
GCC_S=""
for d in usr/lib lib; do [ -f "$SYSROOT/$d/libgcc_s.so.1" ] && GCC_S="$SYSROOT/$d/libgcc_s.so.1" && break; done
[ -n "$GCC_S" ] || { echo "error: no libgcc_s.so.1 in $SYSROOT/usr/lib or $SYSROOT/lib" >&2; exit 2; }

# The names the linker looks for (-lc, -lgcc_s), first in the search path so
# the shared libraries win over the static libc.a in Rust's self-contained
# directory.
LINK="$(mktemp -d "${TMPDIR:-/tmp}/gpu-probe-link.XXXXXX")"
trap 'rm -rf "$LINK"' EXIT
ln -s "$LIBC" "$LINK/libc.so"
ln -s "$GCC_S" "$LINK/libgcc_s.so"

TDIR="${GPU_PROBE_TARGET_DIR:-$HERE/target}"
export RUSTFLAGS="-C target-feature=-crt-static -C linker=rust-lld -C link-self-contained=yes \
-L native=$LINK -C link-arg=--dynamic-linker=/lib/ld-musl-aarch64.so.1"
cargo build --release --target "$TARGET" --manifest-path "$HERE/Cargo.toml" --target-dir "$TDIR"
cargo build --release --target "$TARGET" --manifest-path "$HERE/blob16k/Cargo.toml" --target-dir "$TDIR"
cp "$TDIR/$TARGET/release/gpu-probe" "$TDIR/$TARGET/release/libblob16k.so" "$OUT/"
echo "built $OUT/gpu-probe $OUT/libblob16k.so"
