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
`infer.rs`): llama-family models (SmolLM2, Qwen3) with F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K or Q6_K weights (so Q4_K_M and Q5_K_M files too) and a GPT-2 style tokenizer.
A session's attention cache lives in the shared cache blocks, so a second session with the same system prompt
reuses the first one's blocks and a fork continues without recomputing anything.

```bash
./os-image/fetch-model.sh              # once: the 138 MiB test model (SmolLM2-135M-Instruct, Q8_0), SHA-256 pinned
./os-image/build-image.sh arm64        # packs it into the image under /models; AIRT_MODELS=none builds without
```

In the OS (the packed model is loaded at boot; give the machine 1 GiB or more):

```
airt-cli chat What is the capital of France?     # new session, streams the reply
airt-cli chat --session 1 And of Italy?          # continue it
airt-cli fork 1                                  # branch it; chat --session <new id> diverges from there
airt-cli load /path/to/other.gguf                # another model (close open sessions first)
airt-cli help
```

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
inside the tab. Page parameters: `?mem=2048` (guest MiB, default 1024), `?cpus=4` (guest CPUs, each in a Web
Worker; default half the device's threads, at most 4), `?verbose=1` (show the kernel log). The engine uses one
thread per guest CPU (`AIRT_THREADS` overrides it): SmolLM2-135M Q8_0 answers at about 8 tokens/s on one CPU and
22 on four, once warm (the first reply after boot is slower while each CPU compiles its hot code).
`PORT=9000 ./os-image/run-browser.sh` picks another port. Same coverage limits as the boot test above.

## Booting in UTM (M3 Air)
1. Open **UTM** → **Create a New Virtual Machine** → **Virtualize** → **Other** (or **Linux** with UEFI boot).
2. Under **Drives**, click **Import** and select `dist/airt-os-arm64.img` (VirtIO or NVMe).
3. Click **Start** — GRUB boots straight into `airtd` and an interactive console.

## Booting via USB (2017 Intel MacBook Pro)
1. Flash `dist/airt-os-x86_64.img` to a USB stick using **BalenaEtcher** or `sudo dd if=dist/airt-os-x86_64.img of=/dev/rdiskX bs=4m status=progress`.
2. Plug into the 2017 MacBook Pro, power on while holding **`Option (⌥)`**, and pick **EFI Boot**.
