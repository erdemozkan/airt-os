#!/usr/bin/env bash
# Compile shaders/*.wgsl to spv/ (not checked in) with shaderc (naga 24,
# offline). Run it before building gpu-bench, which embeds them.
#   ./experiments/gpu-bench/build-shaders.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TDIR="${GPU_BENCH_TARGET_DIR:-$HERE/target}"
cargo build --offline --release --quiet --manifest-path "$HERE/shaderc/Cargo.toml" --target-dir "$TDIR"
C="$TDIR/release/gpu-bench-shaderc"
S="$HERE/shaders"; O="$HERE/spv"
mkdir -p "$O"
for f in noop rms_rows mv_exact mv_fast ops quant exp_int exp_plain ew; do "$C" "$S/$f.wgsl" "$O"; done
"$C" "$S/recipe.wgsl" "$O" recipe_raw "const FAST = false; const RAW = true;"
"$C" "$S/recipe.wgsl" "$O" recipe_exact "const FAST = false; const RAW = false;"
"$C" "$S/recipe.wgsl" "$O" recipe_fast "const FAST = true; const RAW = false;"
for m in 0 1 2 3 4 5 6 7; do "$C" "$S/ceil.wgsl" "$O" "ceil_m$m" "const MODE = ${m}u;"; done
for f in mm rms attn_pv attn_scores gemm; do
  "$C" "$S/$f.wgsl" "$O" "${f}_exact" "const FAST = false;"
  "$C" "$S/$f.wgsl" "$O" "${f}_fast" "const FAST = true;"
done
