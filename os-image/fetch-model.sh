#!/usr/bin/env bash
# Download a model into dist/cache/models/, checked against a pinned SHA-256.
#
#   ./os-image/fetch-model.sh            # smollm2: the small test model build-image.sh packs by default
#   ./os-image/fetch-model.sh qwen3      # Qwen3-0.6B, 8-bit
#   ./os-image/fetch-model.sh llama32    # Llama 3.2 1B Instruct, 4-bit (Q4_K_M)
#   ./os-image/fetch-model.sh all
#
# smollm2: SmolLM2-135M-Instruct Q8_0, 138 MiB, Apache-2.0
#   (https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct; GGUF by bartowski).
# qwen3: Qwen3-0.6B Q8_0, 610 MiB, Apache-2.0 (Qwen's own GGUF, Qwen/Qwen3-0.6B-GGUF).
# llama32: Llama-3.2-1B-Instruct Q4_K_M, 770 MiB, under Meta's Llama 3.2 Community
#   License (https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct; GGUF by bartowski).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT_DIR/dist/cache/models"
mkdir -p "$DIR"

fetch() { # fetch NAME URL SHA256 SIZE
  local name="$1" url="$2" sha="$3" size="$4" out="$DIR/$1"
  check() { [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$sha" ]; }
  if [ -f "$out" ] && check "$out"; then
    echo "already have $out"
    return 0
  fi
  echo "downloading $name ($size) ..."
  # HTTP/1.1 and resuming: Hugging Face's HTTP/2 streams sometimes drop mid-file.
  local i
  for i in 1 2 3 4 5 6; do
    curl -fL --http1.1 -C - --retry 3 -o "$out.part" "$url" && break
    echo "retrying ($i) ..."
    sleep 5
  done
  if ! check "$out.part"; then
    rm -f "$out.part"
    echo "error: $name does not match the pinned SHA-256" >&2
    return 1
  fi
  mv "$out.part" "$out"
  echo "saved $out"
}

smollm2() { fetch SmolLM2-135M-Instruct-Q8_0.gguf https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 "138 MiB"; }
qwen3() { fetch Qwen3-0.6B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 "610 MiB"; }
llama32() { fetch Llama-3.2-1B-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf 6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83 "770 MiB"; }

case "${1:-smollm2}" in
  smollm2) smollm2 ;;
  qwen3) qwen3 ;;
  llama32) llama32 ;;
  all) smollm2; qwen3; llama32 ;;
  *) echo "usage: fetch-model.sh [smollm2|qwen3|llama32|all]" >&2; exit 2 ;;
esac
