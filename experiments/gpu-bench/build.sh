#!/usr/bin/env bash
# Build gpu-bench for an arm64 AIRT-OS guest (GPU phase 1, experiment),
# dynamically linked against the guest's musl, as ../gpu-probe/build.sh
# explains (a static musl binary cannot dlopen the Vulkan driver).
#
#   ./experiments/gpu-bench/build.sh SYSROOT OUTDIR
#
# SYSROOT as for gpu-probe/build.sh (lib/ld-musl-aarch64.so.1 and
# libgcc_s.so.1); OUTDIR gets gpu-bench. On the Mac itself a plain
# `cargo build --release` gives a binary for MoltenVK
# (GPU_BENCH_VULKAN=/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib).
set -euo pipefail
[ "$#" -eq 2 ] || { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
SYSROOT="$(cd "$1" && pwd)"
OUT="$2"
mkdir -p "$OUT"
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET=aarch64-unknown-linux-musl
LIBC="$SYSROOT/lib/ld-musl-aarch64.so.1"
[ -f "$LIBC" ] || { echo "error: no $LIBC" >&2; exit 2; }
GCC_S=""
for d in usr/lib lib; do [ -f "$SYSROOT/$d/libgcc_s.so.1" ] && GCC_S="$SYSROOT/$d/libgcc_s.so.1" && break; done
[ -n "$GCC_S" ] || { echo "error: no libgcc_s.so.1 in $SYSROOT" >&2; exit 2; }
LINK="$(mktemp -d "${TMPDIR:-/tmp}/gpu-bench-link.XXXXXX")"
trap 'rm -rf "$LINK"' EXIT
ln -s "$LIBC" "$LINK/libc.so"
ln -s "$GCC_S" "$LINK/libgcc_s.so"
TDIR="${GPU_BENCH_TARGET_DIR:-$HERE/target}"
export RUSTFLAGS="-C target-feature=-crt-static -C linker=rust-lld -C link-self-contained=yes \
-L native=$LINK -C link-arg=--dynamic-linker=/lib/ld-musl-aarch64.so.1"
cargo build --offline --release --target "$TARGET" --manifest-path "$HERE/Cargo.toml" --target-dir "$TDIR"
cp "$TDIR/$TARGET/release/gpu-bench" "$OUT/"
echo "built $OUT/gpu-bench"
