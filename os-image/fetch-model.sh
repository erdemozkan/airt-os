#!/usr/bin/env bash
# Download the small test model that build-image.sh packs into the image by
# default: SmolLM2-135M-Instruct, 8-bit weights, 138 MiB, Apache-2.0
# (https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct; this GGUF
# build is bartowski's). The download is checked against a pinned SHA-256.
set -euo pipefail

NAME="SmolLM2-135M-Instruct-Q8_0.gguf"
URL="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/$NAME"
SHA256="5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT_DIR/dist/cache/models"
OUT="$DIR/$NAME"
mkdir -p "$DIR"

check() { [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$SHA256" ]; }

if [ -f "$OUT" ] && check "$OUT"; then
  echo "already have $OUT"
  exit 0
fi
echo "downloading $NAME (138 MiB) ..."
curl -fL --retry 3 -o "$OUT.part" "$URL"
if ! check "$OUT.part"; then
  rm -f "$OUT.part"
  echo "error: the download does not match the pinned SHA-256" >&2
  exit 1
fi
mv "$OUT.part" "$OUT"
echo "saved $OUT"
