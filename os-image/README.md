# AIRT-OS Native Bootable Image Builder (Zero Docker)

Builds a self-contained, bootable UEFI disk image (`.img`) directly on macOS using only:
- `rustup` + Rust's bundled `rust-lld` (static musl cross-compilation)
- `curl` + macOS `bsdtar`, `cpio`, `gzip`, and `hdiutil`

## Build Commands

Run from `ai-runtime/`:

```bash
# 1. Native ARM64 UEFI image for UTM on your 2024 M3 MacBook Air
./os-image/build-image.sh arm64

# 2. x86_64 UEFI image for USB boot on your 2017 Intel MacBook Pro (or UTM x86_64)
./os-image/build-image.sh amd64
```

## Real inference

`airtd` runs GGUF models on the CPU with its own engine (`crates/airt-engine`: `model.rs`, `tokenizer.rs`,
`infer.rs`): llama-family models (SmolLM2, Qwen3, Llama 3.x) with F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K or Q6_K weights (so Q4_K_M and Q5_K_M files too) and a GPT-2 style tokenizer.
Each model gets its own chat format (ChatML, Qwen3 answering without a thinking block, Llama 3).
A session's attention cache lives in the shared cache blocks, so a second session with the same system prompt
reuses the first one's blocks and a fork continues without recomputing anything.

```bash
./os-image/fetch-model.sh              # once: the 138 MiB test model (SmolLM2-135M-Instruct, Q8_0), SHA-256 pinned
./os-image/build-image.sh arm64        # packs it into the image under /models; AIRT_MODELS=none builds without
./os-image/fetch-model.sh qwen3        # Qwen3-0.6B Q8_0 (610 MiB); llama32: Llama 3.2 1B Q4_K_M (770 MiB)
AIRT_MODELS=$PWD/dist/cache/models/Qwen3-0.6B-Q8_0.gguf ./os-image/build-image.sh arm64   # an image with it
```

SmolLM2-135M is small enough to get simple facts and arithmetic wrong; Qwen3-0.6B and Llama 3.2 1B answer
them. Speed when generating (4 threads or guest CPUs; on unkernel, after the first reply has warmed it up):

| model | M3, native | unkernel (Node or a browser tab) |
|---|---|---|
| SmolLM2-135M Q8_0 | 360 tok/s | 23-24 tok/s |
| Qwen3-0.6B Q8_0 | 94 tok/s | 6.5-6.9 tok/s (`?mem=2048`) |
| Llama 3.2 1B Q4_K_M | 76 tok/s | 3.4-3.5 tok/s (3072 MiB under Node) |

In the OS (the packed model is loaded at boot; give the machine 1 GiB or more):

```
airt-cli chat What is the capital of France?     # new session, streams the reply
airt-cli chat --session 1 And of Italy?          # continue it
airt-cli fork 1                                  # branch it; chat --session <new id> diverges from there
airt-cli chat --temp 0.7 --top-k 40 --seed 1 Tell me a story.   # sampled; the same seed gives the same text
airt-cli chat --stop Five Count to ten.          # the reply ends before "Five"
airt-cli chat --json '{"enum":["yes","no"]}' Is the sky blue?    # JSON that the JSON Schema accepts
airt-cli load other.gguf                         # another model from the models directory (close open sessions first)
airt-cli help
```

A simulated device: airtd can also report, after each chat, how long the same forward passes would take on
another device (`crates/airt-engine/COST-MODEL.md`, step 6), predicted from the model's shape, not run:

```
airt-cli device                  # the current device and the presets (m3, i7-7567u, pi5, orin-nano)
airt-cli device pi5              # then each chat prints one more line:
# [on pi5 (Raspberry Pi 5, 4 threads; estimate, not calibrated): prompt in 89 ms, 7 generated in 125 ms (56.0 tok/s)]
airt-cli device none             # stop
```

At boot it comes from `AIRT_DEVICE=NAME` in /init's environment (the browser terminal sets it that way), or
from `airt.device=NAME` on the kernel command line, which wins; `AIRT_DEVICE_THREADS=N` sets the device's
threads (default: all its cores). Only `m3` and `i7-7567u` are calibrated on the real machines; `pi5` and
`orin-nano` are estimates from their specifications.

`AIRT_MODELS="a.gguf"` packs other files instead. A packed model sits in RAM, so this suits small models;
a large one needs a model disk, which the image does not have yet. To check the engine against llama.cpp on
the Mac: `cargo run --release --no-default-features -p airt-engine --example infer -- MODEL.gguf "prompt"`.

## Boot test without a VM (arm64)

```bash
./os-image/test-unkernel.sh            # boots dist/airt-os-arm64.img, checks airtd and airt-cli, prints PASSED/FAILED
./os-image/test-unkernel.sh --shell    # the same boot as an interactive console (Ctrl-] quits)
```

Runs the image's own initramfs on [unkernel](https://unkernel.dev) (Linux compiled to WebAssembly) under Node 24+.
It covers `/init`, busybox, `airtd` and `airt-cli`; it does not cover GRUB, UEFI or Alpine's kernel, so a release
still needs one real boot in UTM. The first run installs the `unkernel` npm package into `dist/cache/unkernel`.

## Running in a browser tab (arm64)

```bash
./os-image/run-browser.sh              # then open http://localhost:8787/ (Chrome/Edge 137+, Firefox 153+, Safari 27+)
```

Serves `os-image/web/` (a console page and a small static server), which boots the same initramfs on unkernel
inside the tab. Page parameters: `?mem=2048` (guest MiB; default: enough to unpack the image, at least 1024), `?cpus=4` (guest CPUs, each in a Web
Worker; default half the device's threads, at most 4), `?verbose=1` (show the kernel log). The engine uses one
thread per guest CPU (`AIRT_THREADS` overrides it): SmolLM2-135M Q8_0 answers at about 8 tokens/s on one CPU and
22 on four, once warm (the first reply after boot is slower while each CPU compiles its hot code).
`PORT=9000 ./os-image/run-browser.sh` picks another port. Same coverage limits as the boot test above.

## Running the engine directly in a browser tab (no emulator)

```bash
./os-image/run-direct.sh               # then open http://localhost:8790/ (any browser with WebAssembly SIMD)
node os-image/web-direct/bench.mjs     # the same engine under Node: greedy text and tokens/s
```

Builds `crates/airt-wasm` (airt-engine compiled to `wasm32-unknown-unknown` with the `simd128` kernels) and
serves `os-image/web-direct/` (a chat page, the module wrapper `airt.mjs`, a static server) with
`dist/cache/models/` at `/models/`. The page fetches a GGUF file straight into WebAssembly memory (4 GiB at
most) and runs it on the tab's thread. Page parameters: `?model=/models/Qwen3-0.6B-Q8_0.gguf` (default
SmolLM2-135M-Instruct-Q8_0), `?kernel=scalar`. SmolLM2-135M Q8_0 writes about 140 tokens/s on one M-series core
(native: about 170 with the neon kernel, 225-260 with dotprod), Qwen3-0.6B Q8_0 about 33 (128-token replies, 2026-12-05). Greedy output is the
native scalar/neon kernels' token for token, except where the transcendental functions (exp, sin, cos) of
Rust's WebAssembly math library round differently from the host's.

## Booting in UTM (M3 Air)
1. Open **UTM** → **Create a New Virtual Machine** → **Virtualize** → **Other** (or **Linux** with UEFI boot).
2. Under **Drives**, click **Import** and select `dist/airt-os-arm64.img` (VirtIO or NVMe).
3. Click **Start** — GRUB boots straight into `airtd` and an interactive console.

## Booting in UTM on an Intel Mac (x86-64, checks the AVX2 kernels)
1. Build the image: `./os-image/build-image.sh amd64` gives `dist/airt-os-x86_64.img`.
2. In UTM on the Intel Mac: **Create a New Virtual Machine** → **Virtualize** (not Emulate: virtualized, the
   VM runs on the real CPU, so the AVX2 kernels are what runs) → **Other**, with no boot ISO.
3. Give it 1024 MiB or more of memory and 4 CPUs, and keep **UEFI Boot** on (System settings).
4. Under **Drives**, delete the empty drive, then **Import** `dist/airt-os-x86_64.img` (VirtIO or IDE).
5. **Start**. The screen shows the banner and `airtd: model ... (avx2 kernel, 4 threads, ...)`. Then:

```
grep -m1 -o -w avx2 /proc/cpuinfo                     # the CPU the VM sees has AVX2
airt-quality /models/SmolLM2-135M-Instruct-Q8_0.gguf  # every kernel against the float one: PASS / FAIL
airt-cli chat What is the capital of France?           # an answer, and its tokens/s
```

`airt-quality` is in every image: on any machine it checks the kernels that CPU runs (about a minute for
the test model on a PC; much longer on unkernel, which runs the float reference slowly).

The console shows on the VM's window through the firmware's framebuffer (Alpine's `simpledrm` module), and
USB, virtio and PS/2 keyboards work. The keyboard layout is US unless the image is built with another one:
`AIRT_KEYMAP=tr ./os-image/build-image.sh amd64` (Turkish Q; `tr-f`, `de`, `fr`, `gb`, ... are the names in
Alpine's `kbd-bkeymaps`, which the build downloads once, SHA-256 pinned). `airt.keymap=NAME` on the kernel
command line picks one at boot, and `zcat /usr/share/bkeymaps/de/de.bmap.gz | loadkmap` changes it in the shell.

Headless check: `AIRT_SELFTEST=1 ./os-image/build-image.sh amd64` gives `dist/airt-os-x86_64-selftest.img`,
which prints the CPU's features, runs `airt-quality` and one chat on the serial port, and powers off. On the
2017 MacBook Pro (i7-7567U, UTM with HVF, 4 vCPUs): scalar and avx2 both PASS, and the chat writes 27 tokens/s.

## Booting via USB (2017 Intel MacBook Pro)
1. Flash `dist/airt-os-x86_64.img` to a USB stick using **BalenaEtcher** or `sudo dd if=dist/airt-os-x86_64.img of=/dev/rdiskX bs=4m status=progress`.
2. Plug into the 2017 MacBook Pro, power on while holding **`Option (⌥)`**, and pick **EFI Boot**.
