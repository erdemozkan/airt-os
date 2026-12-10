#!/usr/bin/env bash
# Where does inference time go? Profiles the CPU engine twice with the same
# model and prompt:
#
#   1. natively on this Mac (the `infer` example, phase timers on);
#   2. inside the AIRT-OS image on unkernel, on 2 CPUs so that unkernel can
#      take time samples: the guest's phase timers, unkernel's samples by
#      symbol and by block (with the kwemu tier that ran it: interpreted or
#      compiled), and the hottest blocks mapped to source lines.
#
#   ./os-image/profile-unkernel.sh                 # dist/airt-os-arm64.img, 24 tokens
#   ./os-image/profile-unkernel.sh path/to/x.img
#   AIRT_PROFILE_TOKENS=48 ./os-image/profile-unkernel.sh
#   AIRT_PROFILE_SKIP_NATIVE=1 ./os-image/profile-unkernel.sh
#   AIRT_KERNEL=float ./os-image/profile-unkernel.sh   # the old float path, for comparison
#   AIRT_PROFILE_MODEL=dist/cache/models/X.gguf ./os-image/profile-unkernel.sh
#   AIRT_PROFILE_CPUS=4 ./os-image/profile-unkernel.sh    # guest CPUs (default 2)
#
# Results go to dist/profile/<time>/: native.txt, console.log, host.log
# (unkernel's tables), profile.json (unkernel's full histogram), summary.txt.
#
# The image itself is not changed: the profiling tool is added to a copy of its
# initramfs as a second archive, with the model (AIRT_PROFILE_MODEL, default the
# Q8_0 test model) when the image does not hold that file already.
# Needs macOS (hdiutil), Node 24+, Rust with the aarch64-unknown-linux-musl
# target; llvm-symbolizer (Homebrew llvm) for source lines, if present.
set -euo pipefail

UNKERNEL_VERSION="${UNKERNEL_VERSION:-0.2.0-261127-3b71fa5}"
TOKENS="${AIRT_PROFILE_TOKENS:-24}"
# The matrix kernel for both runs (float, scalar, neon, dotprod, avx2); empty: each CPU's best.
KERNEL="${AIRT_KERNEL:-}"
# Guest CPUs (at least 2: unkernel takes time samples from a second CPU); the
# engine uses one thread per CPU.
CPUS="${AIRT_PROFILE_CPUS:-2}"
# Guest memory (MiB): the model is unpacked into the guest's RAM, so larger
# models need more (2048 for a 1B model).
MEM="${AIRT_PROFILE_MEM:-1024}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
IMG="${1:-$ROOT_DIR/dist/airt-os-arm64.img}"
MODEL="${AIRT_PROFILE_MODEL:-$ROOT_DIR/dist/cache/models/SmolLM2-135M-Instruct-Q8_0.gguf}"
OUT="$ROOT_DIR/dist/profile/$(date +%Y%m%d-%H%M%S)"
RUST_TARGET="aarch64-unknown-linux-musl"

[ -f "$IMG" ] || { echo "error: no image at $IMG (run ./os-image/build-image.sh arm64 first)" >&2; exit 2; }
for tool in node npm hdiutil cargo cpio gzip; do
  command -v "$tool" >/dev/null || { echo "error: $tool not found" >&2; exit 2; }
done
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
[ "$NODE_MAJOR" -ge 24 ] || { echo "error: unkernel needs Node 24 or newer (this is $(node --version))" >&2; exit 2; }
SYMBOLIZER="$(command -v llvm-symbolizer || true)"
[ -n "$SYMBOLIZER" ] || [ ! -x /opt/homebrew/opt/llvm/bin/llvm-symbolizer ] || SYMBOLIZER=/opt/homebrew/opt/llvm/bin/llvm-symbolizer
NM="$(command -v llvm-nm || true)"
[ -n "$NM" ] || [ ! -x /opt/homebrew/opt/llvm/bin/llvm-nm ] || NM=/opt/homebrew/opt/llvm/bin/llvm-nm

mkdir -p "$OUT"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-prof.XXXXXX")"
MNT="$WORK/mnt"
MOUNTED=0
cleanup() {
  [ "$MOUNTED" = 1 ] && hdiutil detach "$MNT" >/dev/null 2>&1 || true
  rm -rf "$WORK"
}
trap cleanup EXIT

# The prompt both runs use: a chat turn with the model's usual system prompt.
PROMPT=$'<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nWrite a short story about a lighthouse keeper.<|im_end|>\n<|im_start|>assistant\n'

# 1. Native.
if [ -z "${AIRT_PROFILE_SKIP_NATIVE:-}" ]; then
  [ -f "$MODEL" ] || { echo "error: no model at $MODEL (run ./os-image/fetch-model.sh, or set AIRT_PROFILE_MODEL)" >&2; exit 2; }
  echo "[profile] native: building and running ($TOKENS tokens) ..."
  (cd "$ROOT_DIR" && cargo build --quiet --release --no-default-features -p airt-engine --example infer)
  "$ROOT_DIR/target/release/examples/infer" "$MODEL" "$PROMPT" "$TOKENS" --profile >"$OUT/native.out" 2>"$OUT/native.txt"
fi

# 2. The tool for the guest, with line tables so that samples map to source lines.
echo "[profile] guest: cross-building the profiling tool ..."
(cd "$ROOT_DIR" && RUSTFLAGS="-C linker=rust-lld -C link-self-contained=yes" CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
  cargo build --quiet --release --target "$RUST_TARGET" --no-default-features -p airt-engine --example infer --target-dir target/prof)
BIN="$ROOT_DIR/target/prof/$RUST_TARGET/release/examples/infer"

mkdir -p "$MNT" "$WORK/extra/usr/bin" "$WORK/root/usr/bin"
hdiutil attach -readonly -nobrowse -imagekey diskimage-class=CRawDiskImage -mountpoint "$MNT" "$IMG" >/dev/null
MOUNTED=1
cp "$MNT/boot/initramfs.cpio.gz" "$WORK/base.cpio.gz"
hdiutil detach "$MNT" >/dev/null
MOUNTED=0
# The guest runs the same model file as the native run: added to its /models
# when the image does not already hold it.
if ! gzip -dc "$WORK/base.cpio.gz" | cpio -it 2>/dev/null | grep -qx "\(\./\)\{0,1\}models/$(basename "$MODEL")"; then
  [ -f "$MODEL" ] || { echo "error: no model at $MODEL to add to the guest" >&2; exit 2; }
  mkdir -p "$WORK/extra/models"
  cp "$MODEL" "$WORK/extra/models/"
fi

cp "$BIN" "$WORK/extra/usr/bin/airt-infer"
cp "$BIN" "$WORK/root/usr/bin/airt-infer"
cat >"$WORK/extra/usr/bin/airt-profile" <<'EOF'
#!/bin/sh
# Generate $1 tokens of the profiling prompt with the phase timers on. The
# prompt is built with printf; the X keeps $(...) from eating its last newline.
P="$(printf '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nWrite a short story about a lighthouse keeper.<|im_end|>\n<|im_start|>assistant\nX')"
P="${P%X}"
M="/models/$2"
[ -f "$M" ] || for M in /models/*.gguf; do break; done
echo "[airt-profile] model $M"
exec /usr/bin/airt-infer "$M" "$P" "$1" --profile
EOF
chmod +x "$WORK/extra/usr/bin/"*
# A second archive after the first: the kernel unpacks both into the same root.
(cd "$WORK/extra" && find . | cpio -o -H newc -R 0:0 --quiet) | gzip -1 >"$WORK/extra.cpio.gz"
cat "$WORK/base.cpio.gz" "$WORK/extra.cpio.gz" >"$WORK/profile.cpio.gz"

UNK_DIR="$ROOT_DIR/dist/cache/unkernel"
HAVE="$(node -p "try{require('$UNK_DIR/node_modules/unkernel/package.json').version}catch(e){''}" 2>/dev/null || true)"
if [ "$HAVE" != "$UNKERNEL_VERSION" ]; then
  echo "[profile] installing unkernel@$UNKERNEL_VERSION into dist/cache/unkernel ..."
  mkdir -p "$UNK_DIR"
  npm install --ignore-scripts --no-audit --no-fund --loglevel=error --prefix "$UNK_DIR" "unkernel@$UNKERNEL_VERSION" >/dev/null
fi

echo "[profile] guest: booting $(basename "$IMG") on unkernel, $CPUS CPUs, time sampling on ($TOKENS tokens; a minute or two) ..."
set +e
node "$UNK_DIR/node_modules/unkernel/dist/cli.mjs" --initrd "$WORK/profile.cpio.gz" --no-net --mem "$MEM" --cpus "$CPUS" \
  --profile "$OUT/profile.json" --profile-root "$WORK/root" --timeout 900 \
  --input "{14}${KERNEL:+AIRT_KERNEL=$KERNEL }airt-profile $TOKENS $(basename "$MODEL")\n{1}poweroff -f\n" >"$OUT/console.log" 2>"$OUT/host.log"
CODE=$?
set -e
[ "$CODE" -eq 0 ] || { echo "error: unkernel exited with $CODE; see $OUT/console.log and $OUT/host.log" >&2; exit 1; }

# 3. Hot blocks to source lines (symbol + offset -> address -> file:line, innermost inlined frame).
lines_for_hot_blocks() {
  [ -n "$SYMBOLIZER" ] && [ -n "$NM" ] || { echo "  (llvm-symbolizer and llvm-nm not found: brew install llvm)"; return; }
  grep -F '[profile]' "$OUT/host.log" | grep -F 'infer!' | grep -E ' (compiled|decoded|reference|entry|budget)$' | head -8 |
  while read -r _ pct _ where tier; do
    sym="${where#*!}"; off="${sym##*+}"; sym="${sym%+*}"
    base="$("$NM" "$BIN" 2>/dev/null | awk -v s="$sym" '$3 == s { print $1; exit }')"
    [ -n "$base" ] || continue
    addr="$(printf '0x%x' $((0x$base + off)))"
    src="$("$SYMBOLIZER" --obj="$BIN" --inlining=false --functions=none "$addr" | head -1 | sed "s|^$ROOT_DIR/||")"
    printf '  %6s  %-9s %s\n' "$pct" "$tier" "$src"
  done
}

{
  echo "AIRT-OS inference profile, $(date '+%Y-%m-%d %H:%M'), image $(basename "$IMG"), $TOKENS tokens"
  if [ -s "$OUT/native.txt" ]; then
    echo; echo "== Native (this Mac, single thread)"
    sed -n '/^prompt: [0-9]* tokens in/,$p' "$OUT/native.txt"
  fi
  echo; echo "== AIRT-OS on unkernel (guest phase timers)"
  sed -n '/^prompt: [0-9]* tokens in/,/arm64 counter/p;/^generation:/,/arm64 counter/p' "$OUT/console.log" | awk '!seen[$0]++'
  echo; echo "== unkernel: guest time by symbol"
  grep -F '[profile]' "$OUT/host.log" | sed -n '/time%  insn%  ratio  symbol/,/block that ran/p' | sed '$d' | head -9 | sed 's/^\[profile\]/ /'
  echo; echo "== unkernel: hottest blocks (kwemu tier) -> source lines"
  lines_for_hot_blocks
} >"$OUT/summary.txt"

cat "$OUT/summary.txt"
echo
echo "[profile] saved in ${OUT#"$ROOT_DIR"/}/ (summary.txt, native.txt, console.log, host.log, profile.json)"
