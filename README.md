# AIRT-OS

A small bootable operating system built around a local AI runtime: a Rust daemon with its own CPU inference engine for GGUF language models, a shared attention cache, and a way to see how fast the same chat would run on other hardware.

![A terminal: airtd starts with Qwen3-0.6B, airt-cli selects a simulated Raspberry Pi 5, a chat lists the four largest planets, the session is forked and the fork answers a follow-up](docs/demo.gif)

<sub>Recorded on an M3 MacBook Air: `airtd` and `airt-cli` from `target/release`, run natively on macOS (not inside the OS image), Qwen3-0.6B Q8_0 on 4 threads. Output appears at the speed it arrived; only the typing and the pauses are staged. The Pi 5 line is the cost model's prediction, not a run on a Pi. Remade with [`docs/make-demo.py`](docs/make-demo.py).</sub>

## Highlights

- **Its own inference engine.** `airt-engine` runs llama-family GGUF models (SmolLM2, Qwen3, Llama 3.x) on the CPU, with F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K weights, each model in its own chat format. Integer kernels for NEON, NEON dotprod and AVX2 (picked from the CPU at start-up) and for WebAssembly SIMD.
- **A shared, paged attention cache.** Sessions keep their keys and values in 16-token blocks of `airt-kv`. A second session with the same prefix reuses the first one's blocks, and `airt-cli fork` branches a session without recomputing anything.
- **Bootable images, built on macOS without Docker.** `os-image/build-image.sh` makes a UEFI disk image for arm64 (UTM on Apple silicon) or x86_64 (USB boot or UTM on an Intel Mac), with a model packed in. The image boots our own Linux kernel ([`os-image/kernel`](os-image/kernel)), a pinned and checked build; Alpine's kernel is still an option.
- **Runs in a browser tab, two ways.** The whole image boots on [unkernel](https://unkernel.dev) (Linux compiled to WebAssembly), with a terminal and a prompt box that talks to airtd inside, and its model on a disk read as needed if you like; or the engine alone runs as a WebAssembly module behind a chat page.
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
./os-image/kernel/fetch-kernel.sh        # once: our kernel, the pinned build, from its GitHub release into dist/kernel/
./os-image/fetch-model.sh                # the 138 MiB test model (SmolLM2-135M-Instruct, Q8_0)
./os-image/build-image.sh arm64          # dist/airt-os-arm64.img, with the model under /models
./os-image/run-browser.sh                # then open http://localhost:8787/ (Chrome/Edge 137+, Firefox 153+, Safari 27+)
./os-image/test-unkernel.sh              # or the same boot under Node, checked: PASSED/FAILED
```

The first unkernel run installs the `unkernel` npm package into `dist/cache/unkernel`.

The image boots our kernel by default. `fetch-kernel.sh` downloads it from a GitHub release and checks it against the SHA-256 values pinned in `os-image/kernel/PINNED`, and the build checks them again. The kernel can also be built on Linux (`os-image/kernel/build-kernel.sh`). `AIRT_KERNEL=alpine ./os-image/build-image.sh arm64` builds with Alpine's kernel instead, as `dist/airt-os-arm64-alpinek.img`. See [`os-image/README.md`](os-image/README.md#the-kernel), and [`docs/kernel.md`](docs/kernel.md) for what we changed in the kernel and why.

`./os-image/build-image.sh amd64` builds the x86_64 image. `AIRT_MODELS=$PWD/dist/cache/models/Qwen3-0.6B-Q8_0.gguf ./os-image/build-image.sh arm64` packs another model. Give the machine 1 GiB of memory or more. Booting in UTM and from USB is described in [`os-image/README.md`](os-image/README.md).

Large models and lasting files go on two optional disks, both ext4 and found by label: `airt-models`
(mounted read-only at `/models`, made with `./os-image/make-models-disk.sh`) and `airt-data` (`/data`, for
airtd's swap file and audit log, a settings file and the gateway's keys, made with
`./os-image/make-data-disk.sh`). Networking is off unless `airt.net=dhcp|static:...` or the settings file asks
for it. `./os-image/run-qemu.sh` boots an image in QEMU with both disks and a network card, and
`./os-image/test-qemu.sh` checks it; see [`os-image/README.md`](os-image/README.md#disks-and-network).
`./os-image/run-browser.sh --models-disk models.img [--data-disk data.img] IMAGE` does the same in a browser tab
(the data disk's changes are kept in the browser). Without the disks nothing changes.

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

## An OpenAI-style HTTP API: `airt-gateway`

`airt-gateway` answers the OpenAI chat API over HTTP and passes each chat to `airtd` through its socket, as an ordinary client. It serves `POST /v1/chat/completions` (whole or streamed as server-sent events), `GET /v1/models` (the model `airtd` has loaded) and `GET /health` (`{"status":"ok"}` with 200 when `airtd` answers, else 503; no key needed; asks `airtd` at most once a second). Start it beside `airtd`, as the same user, so it finds the socket the way `airt-cli` does:

```bash
cargo build --release --no-default-features -p airtd -p airt-gateway
printf 'k-%s alice\n' "$(openssl rand -hex 16)" > ~/.airt-keys && chmod 600 ~/.airt-keys
AIRT_MODEL=dist/cache/models/Qwen3-0.6B-Q8_0.gguf ./target/release/airtd &
AIRT_GATEWAY_KEYS=~/.airt-keys ./target/release/airt-gateway &        # http://127.0.0.1:8080
KEY=$(cut -d' ' -f1 ~/.airt-keys)
curl http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":40}'
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"Name three fruits."}],"stream":true}'
```

With the official `openai` Python library:

```python
from openai import OpenAI
client = OpenAI(base_url="http://HOST:8080/v1", api_key="k-...")
r = client.chat.completions.create(model="qwen3", messages=[{"role": "user", "content": "Hi!"}])
print(r.choices[0].message.content)
```

What it takes: `messages` (roles `system` or `developer` first, then `user` and `assistant`, the last one the user's; content as a string or as text parts), `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream` with `stream_options.include_usage`, `response_format` (`json_object`, or `json_schema` with a schema `airt-engine`'s grammar supports), and llama.cpp's `top_k`, `min_p`, `repeat_penalty`. Without them a reply is greedy (temperature 0) and at most `AIRT_GATEWAY_MAX_TOKENS` tokens. A JSON reply cut short by its token limit (`finish_reason` `length`) is the start of a valid value, not a whole one. `model` must be a string but may be any name: the model `airtd` has loaded answers, and the reply names it. Other fields are ignored, except those it cannot honour (`n` other than 1, `tools`, `logprobs`, `logit_bias`, presence and frequency penalties, audio), which get a 400 in OpenAI's error format.

Each request carries the whole conversation (`chat_messages` in `airt-protocol`): `airtd` runs it in a new session and closes the session when the reply is done, so no conversation stays behind and no key can see another key's. What stays is cache blocks: full blocks of a finished request's tokens are kept (at most `AIRT_KEEP_BLOCKS`, by default a quarter of the RAM blocks; `0` keeps none), so the next turn of the same conversation reuses them instead of computing its history again. They are only ever used by a request whose tokens are the same, but a client could tell from the time a reply takes whether a prefix it guesses was used recently; set `AIRT_KEEP_BLOCKS=0` where that matters.

| variable | default | |
|---|---|---|
| `AIRT_GATEWAY_ADDR` | `127.0.0.1:8080` | address and port to listen on |
| `AIRT_GATEWAY_KEYS` | none | key file: one key per line (16 characters or more), an optional name after white space, `#` comments; a regular file owned by the gateway's user, mode 600, not a symlink |
| `AIRT_GATEWAY_NO_AUTH` | | `1`: no keys; refused unless the address is a loopback one |
| `AIRT_GATEWAY_KEY_CONCURRENCY` | 2 | requests one key may have in flight (then 429 with `Retry-After`) |
| `AIRT_GATEWAY_KEY_RPM` | 60 | requests per minute for one key, as a token bucket holding a minute's worth (0: no limit) |
| `AIRT_GATEWAY_MAX_GENERATIONS` | 4 | chats in flight over all keys (then 503); `airtd` runs up to `AIRT_BATCH` (8) of them in shared forward passes |
| `AIRT_GATEWAY_MAX_CONNECTIONS` | 32 | connections at once |
| `AIRT_GATEWAY_MAX_BODY` | 1 MiB | the largest request body (then 413) |
| `AIRT_GATEWAY_MAX_TOKENS` | 1024 | a reply's length when the request gives none, and the most it may ask for (more is clamped to it) |
| `AIRT_GATEWAY_MAX_CHAT_SECONDS` | 600 | the longest a chat may take, waiting included (then 504 `timeout`) |
| `AIRT_GATEWAY_TLS_CERT` | none | with `AIRT_GATEWAY_TLS_KEY`: HTTPS only, with this certificate (PEM, the chain if there is one) |
| `AIRT_GATEWAY_TLS_KEY` | none | the certificate's private key (PEM: PKCS#8, PKCS#1 or SEC1; EC or RSA), read once at start |

Every `/v1/` request needs `Authorization: Bearer KEY`; a missing or wrong key gets 401. Keys are compared in constant time and never written to the log, which has one line per request on stderr: time, key name, method, path, status, prompt, completion and reused tokens, why the reply stopped, milliseconds (no prompt or reply text). The gateway speaks HTTP/1.1 with keep-alive and request bodies with Content-Length only; a client that goes away mid-reply, or while `airtd` reads its prompt, ends its chat in `airtd`. A key without a name is logged as `line-N`, its line in the key file.

### HTTPS

Without a certificate the gateway speaks plain HTTP, and the key and the conversation cross the network readable: keep it on the loopback address or a trusted network. With `AIRT_GATEWAY_TLS_CERT` and `AIRT_GATEWAY_TLS_KEY` it speaks HTTPS only (TLS 1.2 and 1.3, through [rustls](https://github.com/rustls/rustls) with the *ring* crypto library); one without the other stops it at start. A plain-HTTP request to it gets a short 400 (`https_required`) and is closed. A handshake must finish within 10 seconds, and all the limits above hold as before.

`os-image/make-tls-cert.sh` makes a certificate with `openssl`: a small authority (`ca.pem`, for clients) that signs one EC P-256 certificate for `localhost`, `127.0.0.1` and the names you give, then forgets its own key.

```bash
./os-image/make-tls-cert.sh ~/.airt-tls 192.168.1.20 airt.lan     # cert.pem, key.pem (0600), ca.pem
AIRT_GATEWAY_ADDR=0.0.0.0:8443 AIRT_GATEWAY_KEYS=~/.airt-keys \
  AIRT_GATEWAY_TLS_CERT=~/.airt-tls/cert.pem AIRT_GATEWAY_TLS_KEY=~/.airt-tls/key.pem ./target/release/airt-gateway &
curl --cacert ~/.airt-tls/ca.pem https://127.0.0.1:8443/v1/models -H "Authorization: Bearer $KEY"
```

Clients trust `ca.pem` rather than the system's list. With `openai` in Python (httpx comes with it):

```python
import httpx
from openai import OpenAI
client = OpenAI(base_url="https://192.168.1.20:8443/v1", api_key="k-...",
                http_client=httpx.Client(verify="/path/to/ca.pem"))
```

A certificate from a public authority (for a name it can check) works too, and then clients need nothing.

## Simulated devices

`airt-cli device NAME` (or `AIRT_DEVICE=NAME` for `airtd`, or `airt.device=NAME` on the kernel command line) makes `airtd` print, after each chat, how long the forward passes it really ran would take on that device. Nothing is slowed down or run elsewhere: the time is predicted from the model's shape and a few numbers per device (cores, clock, instructions per cycle for these kernels, memory bandwidth, per-region costs). The model is described in [`crates/airt-engine/COST-MODEL.md`](crates/airt-engine/COST-MODEL.md) and [`crates/airt-engine/src/device.rs`](crates/airt-engine/src/device.rs).

| preset | device | status |
|---|---|---|
| `m3` | Apple M3 (MacBook Air) | fitted to measurements: generation within 5% for 57 of its 60 measured runs (mean error 2.4%, largest 9.9%) |
| `i7-7567u` | Intel Core i7-7567U (2017 MacBook Pro) | fitted to measurements: generation within 5% for 40 of its 43 measured runs (mean error 2.4%, largest 7.2%) |
| `pi5` | Raspberry Pi 5 | estimate from its specifications, not calibrated |
| `orin-nano` | Jetson Orin Nano 8 GB | estimate from its specifications, not calibrated |

With several requests at once (`AIRT_BATCH`), a pass that carries tokens of several requests is predicted as one pass (`device::multi_pass_seconds`: the weight work for all its tokens together, attention for each request over its own cache), and each request's `sim` counts the whole of every pass it was in, as its wall-clock times count passes shared with others.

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
| [`crates/airt-gateway`](crates/airt-gateway) | an OpenAI-style HTTP API in front of `airtd`, with access keys and limits per key (std threads; HTTPS with rustls) |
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
