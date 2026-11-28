#!/usr/bin/env bash
# Run airt-engine compiled straight to WebAssembly in a browser tab: no
# emulator, no kernel, the GGUF model is fetched by the page and run on the
# tab's own thread (crates/airt-wasm, with the simd128 kernels).
#
#   ./os-image/run-direct.sh            # http://localhost:8790/
#   PORT=9000 ./os-image/run-direct.sh
#
# Page parameters: ?model=/models/Qwen3-0.6B-Q8_0.gguf (any file in
# dist/cache/models; default SmolLM2-135M-Instruct-Q8_0), ?kernel=scalar.
# Any browser with WebAssembly SIMD works (Chrome 91+, Firefox 89+, Safari 16.4+).
# Fetch models with ./os-image/fetch-model.sh first.
#
# Without a browser: node os-image/web-direct/bench.mjs (tokens per second).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
command -v node >/dev/null || { echo "error: node not found" >&2; exit 2; }
command -v cargo >/dev/null || { echo "error: cargo not found" >&2; exit 2; }

# 1. Build the module. simd128 is a compile-time choice in WebAssembly (an
# engine without it would reject the whole module, so there is no run-time
# fallback); every current browser has it.
echo "[direct] building crates/airt-wasm for wasm32-unknown-unknown (simd128) ..."
(cd "$ROOT_DIR" && RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128" \
  cargo build --release -p airt-wasm --target wasm32-unknown-unknown)
WASM="$ROOT_DIR/target/wasm32-unknown-unknown/release/airt_wasm.wasm"
[ -f "$WASM" ] || { echo "error: the build left no $WASM" >&2; exit 2; }

MODELS="$ROOT_DIR/dist/cache/models"
[ -f "$MODELS/SmolLM2-135M-Instruct-Q8_0.gguf" ] \
  || echo "[direct] note: no $MODELS/SmolLM2-135M-Instruct-Q8_0.gguf (the page's default model)" >&2

# 2. Serve the page, the module and the models.
export AIRT_WASM="$WASM" AIRT_MODELS="$MODELS" PORT="${PORT:-8790}"
exec node "$ROOT_DIR/os-image/web-direct/serve.mjs"
