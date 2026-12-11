# AIRT-OS

A small bootable operating system built around a local AI runtime: a Rust daemon with its own CPU inference engine for GGUF language models, a shared attention cache, and a way to see how fast the same chat would run on other hardware.

![A terminal: airtd starts with Qwen3-0.6B, airt-cli selects a simulated Raspberry Pi 5, a chat lists the four largest planets, the session is forked and the fork answers a follow-up](docs/demo.gif)

<sub>Recorded on an M3 MacBook Air: `airtd` and `airt-cli` from `target/release`, run natively on macOS (not inside the OS image), Qwen3-0.6B Q8_0 on 4 threads. Output appears at the speed it arrived; only the typing and the pauses are staged. The Pi 5 line is the cost model's prediction, not a run on a Pi. Remade with [`docs/make-demo.py`](docs/make-demo.py).</sub>

## Highlights

- **Its own inference engine.** `airt-engine` runs llama-family GGUF models (SmolLM2, Qwen3, Llama 3.x) on the CPU, with F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K weights, each model in its own chat format. Integer kernels for NEON, NEON dotprod and AVX2 (picked from the CPU at start-up) and for WebAssembly SIMD.
- **A shared, paged attention cache.** Sessions keep their keys and values in 16-token blocks of `airt-kv`. A second session with the same prefix reuses the first one's blocks, and `airt-cli fork` branches a session without recomputing anything.
- **Bootable images, built on macOS without Docker.** `os-image/build-image.sh` makes a UEFI disk image for arm64 (UTM on Apple silicon) or x86_64 (USB boot or UTM on an Intel Mac), with a model packed in.
- **Runs in a browser tab, two ways.** The whole image boots on [unkernel](https://unkernel.dev) (Linux compiled to WebAssembly), or the engine alone runs as a WebAssembly module behind a chat page.
- **A simulated device.** Next to the measured speed, `airtd` can report how long the same forward passes would take on another device, predicted from the model's shape.
- **Controlled output.** Greedy or sampled decoding (temperature, top-k, top-p, min-p, seed), stop strings, and `--json SCHEMA` for replies that a JSON Schema accepts.

## Quick start

Requirements: macOS with `rustup` (the image build adds the musl target it needs), and Node for the browser pages.

Run the daemon and the client natively, as in the recording:

```bash
cargo build --release --no-default-features -p airtd -p airt-cli
./os-image/fetch-model.sh qwen3          # Qwen3-0.6B Q8_0 (610 MiB) into dist/cache/models/, SHA-256 pinned
AIRT_MODEL=dist/cache/models/Qwen3-0.6B-Q8_0.gguf AIRT_THREADS=4 ./target/release/airtd &
./target/release/airt-cli chat What is the capital of France?
```

Build a bootable image and boot it in a browser tab (arm64):

```bash
./os-image/fetch-model.sh                # the 138 MiB test model (SmolLM2-135M-Instruct, Q8_0)
./os-image/build-image.sh arm64          # dist/airt-os-arm64.img, with the model under /models
./os-image/run-browser.sh                # then open http://localhost:8787/ (Chrome/Edge 137+, Firefox 153+, Safari 27+)
./os-image/test-unkernel.sh              # or the same boot under Node, checked: PASSED/FAILED
```

The first unkernel run installs the `unkernel` npm package into `dist/cache/unkernel`.

`./os-image/build-image.sh amd64` builds the x86_64 image. `AIRT_MODELS=$PWD/dist/cache/models/Qwen3-0.6B-Q8_0.gguf ./os-image/build-image.sh arm64` packs another model. Give the machine 1 GiB of memory or more. Booting in UTM and from USB is described in [`os-image/README.md`](os-image/README.md).

Large models and lasting files go on two optional disks, both ext4 and found by label: `airt-models`
(mounted read-only at `/models`, made with `./os-image/make-models-disk.sh`) and `airt-data` (`/data`, for
airtd's swap file and audit log, a settings file and the gateway's keys, made with
`./os-image/make-data-disk.sh`). Networking is off unless `airt.net=dhcp|static:...` or the settings file asks
for it. `./os-image/run-qemu.sh` boots an image in QEMU with both disks and a network card, and
`./os-image/test-qemu.sh` checks it; see [`os-image/README.md`](os-image/README.md#disks-and-network).
Without the disks nothing changes.

The engine alone, compiled to WebAssembly, in any browser with WebAssembly SIMD:

```bash
./os-image/run-direct.sh                 # then open http://localhost:8790/  (?model=/models/Qwen3-0.6B-Q8_0.gguf)
```

In the OS (or against a native `airtd`):

```
airt-cli chat What is the capital of France?     # new session, streams the reply
airt-cli chat --session 1 And of Italy?          # continue it
airt-cli fork 1                                  # branch it; chat --session <new id> diverges from there
airt-cli chat --temp 0.7 --top-k 40 --seed 1 Tell me a story.
airt-cli chat --json '{"enum":["yes","no"]}' Is the sky blue?
airt-cli device pi5                              # report a simulated device's speed after each chat
airt-cli help
```

## Where the daemon keeps its files

`airtd` puts its socket, its swap file and its audit log in a directory only its user can open: `AIRT_RUNTIME_DIR`, else `$XDG_RUNTIME_DIR/airt`, else `/tmp/airt-<uid>`. `airt-cli` looks in the same place; `AIRT_SOCKET` and `AIRT_SWAP` still name other paths. The swap file is removed from the directory as soon as it is open, so no chat state stays on disk. A session belongs to the user who created it. `airt-cli load NAME` reads only from the models directory (`AIRT_MODELS_DIR`, else the directory of the model given at start-up). Limits, each with an environment variable: 256 sessions (`AIRT_MAX_SESSIONS`), 64 connections (`AIRT_MAX_CONNECTIONS`), 4 MiB per request (`AIRT_MAX_FRAME_BYTES`), 8 GiB of swap (`AIRT_MAX_SWAP_BYTES`).

## Simulated devices

`airt-cli device NAME` (or `AIRT_DEVICE=NAME` for `airtd`, or `airt.device=NAME` on the kernel command line) makes `airtd` print, after each chat, how long the forward passes it really ran would take on that device. Nothing is slowed down or run elsewhere: the time is predicted from the model's shape and a few numbers per device (cores, clock, instructions per cycle for these kernels, memory bandwidth, per-region costs). The model is described in [`crates/airt-engine/COST-MODEL.md`](crates/airt-engine/COST-MODEL.md) and [`crates/airt-engine/src/device.rs`](crates/airt-engine/src/device.rs).

| preset | device | status |
|---|---|---|
| `m3` | Apple M3 (MacBook Air) | fitted to measurements: generation within 5% for 57 of its 60 measured runs (mean error 2.4%, largest 9.9%) |
| `i7-7567u` | Intel Core i7-7567U (2017 MacBook Pro) | fitted to measurements: generation within 5% for 40 of its 43 measured runs (mean error 2.4%, largest 7.2%) |
| `pi5` | Raspberry Pi 5 | estimate from its specifications, not calibrated |
| `orin-nano` | Jetson Orin Nano 8 GB | estimate from its specifications, not calibrated |

The counts are what `cargo run --release --no-default-features -p airt-engine --example calibrate -- --device=NAME` prints for the measurements in the repository (the goal is ±5%). The prediction covers the forward passes only, not tokenizing, sampling or grammar masks.

## Speed

Tokens per second while generating, from [`os-image/README.md`](os-image/README.md):

| model | M3, native, 4 threads | engine as WebAssembly, one M-series core | unkernel (Node or a browser tab), 4 guest CPUs, once warm |
|---|---|---|---|
| SmolLM2-135M Q8_0 | 360 | about 140 | 23-24 |
| Qwen3-0.6B Q8_0 | 94 | about 33 | 6.5-6.9 |
| Llama 3.2 1B Q4_K_M | 76 | | 3.4-3.5 |

On the 2017 MacBook Pro (i7-7567U) in UTM with 4 virtual CPUs, the x86_64 image's self-test chat with SmolLM2-135M writes 27 tokens/s. SmolLM2-135M is small enough to get simple facts and arithmetic wrong; Qwen3-0.6B and Llama 3.2 1B answer them.

## Repository layout

| path | what it is |
|---|---|
| [`crates/airtd`](crates/airtd) | the runtime daemon: sessions, the model, the cache, the simulated device, a Unix socket |
| [`crates/airt-cli`](crates/airt-cli) | the command-line client |
| [`crates/airt-engine`](crates/airt-engine) | the CPU inference engine: GGUF reader, tokenizer, kernels, forward pass, sampling, JSON grammar, device cost model |
| [`crates/airt-kv`](crates/airt-kv) | the paged attention cache: fixed-size blocks, copy-on-write forks, shared prefixes, eviction from RAM to a swap file |
| [`crates/airt-protocol`](crates/airt-protocol) | the messages between `airtd` and its clients |
| [`crates/airt-wasm`](crates/airt-wasm) | `airt-engine` as a WebAssembly module for the browser chat page |
| [`crates/airt-sandbox`](crates/airt-sandbox) | per-session capabilities (a domain allowlist with SSRF checks), an audit log, and one-shot headless-Chromium fetches through a checking egress proxy (allowed names on port 443, public addresses only, redirects and sub-resources included); no OS confinement around the browser. `airtd` returns the launch plan only and does not launch it |
| [`crates/airt-compute`](crates/airt-compute) | a `wgpu` compute engine (Metal, Vulkan), used for `airt-cli gpu-check`; models run on the CPU engine |
| [`os-image`](os-image) | the image builder, model fetcher, boot test, and the two browser pages (`web`, `web-direct`) |

## Status

An early project (version 0.1.0). What is checked and what is not, as `os-image/README.md` states it:

- The boot test on unkernel covers `/init`, busybox, `airtd` and `airt-cli`; it does not cover GRUB, UEFI or the Linux kernel, so a release still needs one real boot in UTM.
- The x86_64 image has booted in UTM on a 2017 MacBook Pro, where `airt-quality` passed for the scalar and AVX2 kernels.
- A packed model sits in RAM, so images suit small models; larger ones go on a models disk. The disks and the network have been checked in QEMU (`os-image/test-qemu.sh`), not yet on real hardware or in UTM.
- The simulated `pi5` and `orin-nano` have not been checked against real devices.

## License

MIT, see [`LICENSE`](LICENSE). The models are not part of the repository; `os-image/fetch-model.sh` lists each one's license.
