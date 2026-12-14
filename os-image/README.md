# AIRT-OS Native Bootable Image Builder (Zero Docker)

Builds a self-contained, bootable UEFI disk image (`.img`) directly on macOS using only:
- `rustup` + Rust's bundled `rust-lld` (static musl cross-compilation)
- `curl` + macOS `bsdtar`, `cpio`, `gzip`, and `hdiutil`
- `python3` (standard library only) for `os-image/kernel/pick-modules.py` and `os-image/squashfs-extract.py`,
  which pick the kernel modules the image carries
- our own kernel (`os-image/kernel/`), fetched once with `gh` (below) or built on Linux

## Build Commands

Run from `ai-runtime/`:

```bash
# 0. Once: our kernel, the pinned build from its GitHub release, into dist/kernel/arm64 and dist/kernel/x86_64
./os-image/kernel/fetch-kernel.sh

# 1. Native ARM64 UEFI image for UTM on your 2024 M3 MacBook Air
./os-image/build-image.sh arm64

# 2. x86_64 UEFI image for USB boot on your 2017 Intel MacBook Pro (or UTM x86_64)
./os-image/build-image.sh amd64
```

Images boot our own kernel by default (see [The kernel](#the-kernel)). `AIRT_KERNEL=alpine` builds one with
Alpine's kernel instead.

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
a large one belongs on a models disk (next section). To check the engine against llama.cpp on
the Mac: `cargo run --release --no-default-features -p airt-engine --example infer -- MODEL.gguf "prompt"`.

`AIRT_OUT_DIR` (default `dist`) is where the image is written and `AIRT_CACHE_DIR` (default `dist/cache`) where
the Alpine ISO, the keyboard layouts and the default model are cached, so another checkout can build into a
directory of its own while reading an existing cache.

### The kernel

Images boot our own kernel (`os-image/kernel/`, Linux 6.12 long-term, release `6.12.121-airt`) by default
(`AIRT_KERNEL=airt`). The build reads it from `dist/kernel/<arch>` (`AIRT_KERNEL_DIR=DIR` names another
directory): `vmlinuz-airt`, `modules-airt-<arch>.tar.gz` and `SHA256SUMS`. Every file must match
`SHA256SUMS`, and `SHA256SUMS` itself must be the pinned build's (`os-image/kernel/PINNED`: its GitHub release,
the SHA-256 of each release tarball and of each architecture's `SHA256SUMS`). There are three ways to get it:

- Fetch the pinned build: `./os-image/kernel/fetch-kernel.sh` (`--arch arm64` or `x86_64` for one). It
  downloads the tarballs from the GitHub release `kernel-6.12.121-airt` with `curl` (no login), checks them
  against `PINNED`, and runs the same checks before it keeps anything. `--verify-only` checks
  `dist/kernel/` without downloading.
- Build it on Linux with `os-image/kernel/build-kernel.sh` (see `os-image/kernel/README.md`). A build of your
  own is not the pinned one: build the image with `AIRT_KERNEL_DIR=DIR AIRT_KERNEL_UNPINNED=1`.
- Use Alpine's kernel: `AIRT_KERNEL=alpine ./os-image/build-image.sh arm64`. That image is named
  `...-alpinek.img` (for example `dist/airt-os-arm64-alpinek.img`; with `AIRT_SELFTEST=1`,
  `...-alpinek-selftest.img`), so it never replaces one with our kernel.

The image with our kernel carries the same modules by name as Alpine's image, less the ones that kernel has
built in, plus `modules.builtin` so that busybox `modprobe` treats those as loaded
(`os-image/kernel/pick-modules.py`). On that kernel `/init` turns module loading off
(`kernel.modules_disabled=1`) once the disk, screen and network drivers are loaded.

What we changed in the kernel and why, how it is updated, and the GPL-2.0 duties for anyone who gives
out an image: [`docs/kernel.md`](../docs/kernel.md).

## Disks and network

The image still runs from RAM and needs no disk. Two optional disks, both ext4 and found by their label at
boot (any slot: virtio, SCSI, NVMe or SATA), add room for large models and a place for files that last:

| label | mounted at | options | holds |
|---|---|---|---|
| `airt-models` | `/models` | `ro,nodev,nosuid,noexec` | GGUF files; airtd loads the first `*.gguf` (by name) at boot, `airt-cli load NAME` the others |
| `airt-data` | `/data` | `rw,nodev,nosuid,noexec` | `/data/airt/settings`, `/data/airt/gateway-keys`, `/data/airt/tls/` (the gateway's certificate and key), and `/data/airt/run`: airtd's swap file and audit log |

```bash
./os-image/make-models-disk.sh models.img dist/cache/models/Qwen3-0.6B-Q8_0.gguf    # the files plus a small margin
./os-image/make-data-disk.sh data.img 2048 settings.txt gateway-keys.txt            # 2 GiB; both files optional
./os-image/make-data-disk.sh --tls tls/ data.img 2048 settings.txt gateway-keys.txt  # with tls/cert.pem and tls/key.pem
AIRT_MODELS=none ./os-image/build-image.sh arm64                                   # a small image: the model comes from the disk
```

Both scripts need e2fsprogs (`brew install e2fsprogs`; the keg is found without being on `PATH`), use no
mount and no root, and refuse to overwrite an existing file. Every file on the disks belongs to root; models
are mode 0444, the keys file and the TLS key 0600. The models disk has no journal, since it is only ever mounted read-only.

With a data disk, `/init` makes `/data/airt/run` (mode 0700, owned by the user airtd runs as) and points
`AIRT_RUNTIME_DIR` at it, so the swap file really frees memory and the audit log lasts; the socket stays in
`/run`. The boot screen says `Swap   : on the data disk (/data/airt/run, mode 0700)`. `/init` never formats
or repairs a disk: one that does not mount is reported and skipped. `poweroff -f` does not unmount `/data`;
ext4's journal covers that, but run `sync` first if the last writes matter.

### The settings file

`/data/airt/settings` holds `KEY=VALUE` lines (no spaces, no quotes; `#` starts a comment line). `/init`
reads only these keys, checks every value, and never runs the file (no `source`, no `eval`). An unknown key
or a bad value is reported by line number and ignored.

| key | values | default |
|---|---|---|
| `NET` | `dhcp`, `off`, `static` | `off` |
| `NET_ADDR` | `ADDR/PREFIX`, e.g. `192.168.1.50/24` (for `static`) | |
| `NET_GW` | an IPv4 address (for `static`) | none |
| `NET_DNS` | up to three IPv4 addresses, comma-separated (for `static`) | none |
| `GATEWAY` | `on`, `off` | `off` |
| `GATEWAY_PORT` | 1-65535 | `8080` |
| `GATEWAY_TLS` | `on`, `off` (HTTPS, see below) | `off` |

### Network

Off unless asked for. The kernel command line wins over the settings file:
`airt.net=dhcp`, `airt.net=off` or `airt.net=static:ADDR/PREFIX,GW[,DNS]`, `airt.gateway=on|off` and
`airt.gateway.tls=on|off`.
Loopback is always up. With the network on, `/init` loads `af_packet` and the drivers for virtio, Intel e1000 and e1000e network
cards (other cards need their module added to `build-image.sh`), then runs busybox
`udhcpc` with its own small hook (`os-image/udhcpc.script`), which sets the address, the default route and
`/etc/resolv.conf` and accepts only plain IPv4 values from the server. Without an answer within about 10 s
boot goes on and the screen says `Network: no address`; with one, udhcpc stays to renew the lease. The boot
screen shows the result, e.g. `Network: eth0 10.0.2.15/24, gateway 10.0.2.2, dns 10.0.2.3 (dhcp)`, or `off`.

### The HTTP gateway

When the image has `/usr/bin/airt-gateway` (`build-image.sh` copies `target/<target>/release/airt-gateway`
if it has been built, or the file `AIRT_GATEWAY_BIN` names), the gateway is on (`GATEWAY=on` or
`airt.gateway=on`), the network is up and `/data/airt/gateway-keys` exists, `/init` starts it once airtd
answers, listening on `0.0.0.0:GATEWAY_PORT` with `AIRT_GATEWAY_KEYS=/data/airt/gateway-keys`. It runs as the
unprivileged user `airt` (uid 1000, through busybox `su`), and so does airtd in that case: the daemon's socket
(`/run/airt/airtd.sock`, mode 0600 in a 0700 directory) is then the gateway's own, and nothing is opened to
other users. root's `airt-cli` on the console still reaches it. The keys file is handed to `airt` (mode 0600)
and the gateway's output goes to `/data/airt/run/gateway.log`. If any condition is missing, the boot screen
says which and the gateway is not started.

#### HTTPS

Without TLS the keys and the conversations cross the network readable. For HTTPS, make a certificate on the
Mac, put it on the data disk and turn it on:

```bash
./os-image/make-tls-cert.sh tls 192.168.1.50 airt.lan       # the guest's address or name; also localhost, 127.0.0.1
printf 'NET=dhcp\nGATEWAY=on\nGATEWAY_TLS=on\n' > settings.txt
./os-image/make-data-disk.sh --tls tls data.img 2048 settings.txt gateway-keys.txt
```

`make-tls-cert.sh` writes `cert.pem` (EC P-256), `key.pem` (mode 0600) and `ca.pem`, the small authority
that signed the certificate and then forgot its own key. With `GATEWAY_TLS=on` (or `airt.gateway.tls=on`),
`/init` checks that `/data/airt/tls/cert.pem` and `key.pem` exist, hands the key to `airt` (mode 0600) and
starts the gateway with `AIRT_GATEWAY_TLS_CERT` and `AIRT_GATEWAY_TLS_KEY`: it then speaks HTTPS only, and a
plain-HTTP request gets a 400 that says to use https. Without the files it is not started at all (never plain
HTTP instead), and the boot screen says so; a certificate or key it cannot use stops it at once, and the boot
screen shows why. Clients trust `ca.pem`:

```bash
curl --cacert tls/ca.pem https://192.168.1.50:8080/health
```
```python
OpenAI(base_url="https://192.168.1.50:8080/v1", api_key=KEY, http_client=httpx.Client(verify="tls/ca.pem"))
```

A machine just booted without a hardware random source (QEMU with UEFI, for one) may take some seconds before
the gateway can load its key; it listens from the start, so early clients wait rather than fail.

### What does not change

Without disks and without `airt.net`, the boot is as before: models packed into the image, the swap file on
`/tmp` (RAM), airtd as root on `/run/airtd.sock`; the boot screen only gains the line `Network: off`.
unkernel (the boot test and the browser tab) has no modules, so `/init` looks for disks once and moves on.
Its disks are `/dev/wda`, `/dev/wdb`, ... and its kernel has ext4, so the same labels work there.

## Booting in QEMU on the Mac

```bash
./os-image/run-qemu.sh dist/airt-os-arm64.img                                  # serial console here; Ctrl-A X quits
./os-image/run-qemu.sh --models models.img --data data.img --net dist/airt-os-arm64.img
./os-image/run-qemu.sh --append "airt.net=dhcp" dist/airt-os-arm64.img         # kernel and initramfs booted directly
```

arm64 runs on the Mac's CPU (`-accel hvf -cpu host -machine virt`, UEFI from QEMU's edk2), 2048 MiB and 4
CPUs unless `--mem`/`--cpus` say otherwise. x86_64 images are emulated (TCG): they boot, but far more slowly;
their shell is on the screen, so use `--direct` (or the selftest image) for a serial shell. `--models` attaches
read-only, `--data` read-write; `--net` gives QEMU's user network (the guest gets 10.0.2.15 by DHCP and
reaches the Mac at 10.0.2.2) and forwards `127.0.0.1:18080` (`--port`) on the Mac to the guest's port 8080.
`--direct`/`--append` boot the image's kernel without UEFI and GRUB, with extra kernel arguments.
`--headless --log FILE` writes the serial console to a file. No root needed; the image file is attached
read-only.

```bash
AIRT_SELFTEST=1 AIRT_MODELS=none ./os-image/build-image.sh arm64        # dist/airt-os-arm64-selftest.img
./os-image/test-qemu.sh dist/airt-os-arm64-selftest.img                  # PASSED / FAILED
```

`test-qemu.sh` boots a selftest image three times, headless: with both disks and DHCP (the models disk is
read-only and the model comes from it, the data disk holds the 0700 runtime directory, the settings are read
and a bad line is reported, the guest has a 10.0.2.x address and fetches a file from a `python3 -m http.server`
on the Mac's loopback, a chat answers, the data disk is clean afterwards); with no disk and no network (as
before; `--plain IMAGE` boots another image there, e.g. a selftest image with the model packed); and with
`airt.net=static:...` on the command line, which wins over the settings file. `--gateway` (for an image with
`airt-gateway`) also turns the gateway on and asks it for an HTTP answer through the forwarded port;
`--gateway --tls` does it over HTTPS with a new certificate on the data disk, and checks that plain HTTP is
refused and that the key is the gateway user's, mode 0600.
`--only-disks` runs the first boot only, for the slow x86_64 image.

## Booting under libkrun on the Mac (arm64)

```bash
brew install libkrun                                   # also brings libkrunfw
./os-image/run-libkrun.sh dist/airt-os-arm64.img      # serial console here; `poweroff -f` or Ctrl-C ends it
./os-image/run-libkrun.sh --models models.img --data data.img --port 18080 dist/airt-os-arm64.img
./os-image/run-libkrun.sh --kernel krunfw --models models.img --data data.img --port 18080 dist/airt-os-arm64.img
./os-image/run-libkrun.sh --kernel alpine --port 18080 dist/airt-os-arm64-alpinek.img
```

libkrun is a small VMM library on Hypervisor.framework, with no firmware and no emulated PC. The script
builds a launcher (`os-image/libkrun/run-libkrun.c`) into `dist/libkrun/` with Apple's clang, signs it ad hoc
with the hypervisor entitlement (`os-image/libkrun/entitlements.plist`) and boots the image's kernel and
initramfs taken out of its FAT partition (read-only). Options as `run-qemu.sh`: `--models` (read-only),
`--data`, `--mem`/`--cpus` (2048, 4), `--append`, `--log FILE`, `--pidfile FILE`.

- `--kernel airt` (default): our own kernel with the image's initramfs, for an image built with it (the
  default build). libkrun boots the raw `Image-airt` from `dist/kernel/arm64` when the image's `vmlinuz` is
  that build's `vmlinuz-airt`; `--airt-kernel FILE` (or `AIRT_KERNEL_IMAGE=FILE`) names another, after a
  check that its release matches the image's modules; without either, the image's own `vmlinuz`. The
  launcher gives each boot a fresh random KASLR seed (`airt.kaslr_seed=`, see `os-image/kernel/README.md`).
  Serial console. Without `--kernel`, an image with no airt kernel modules boots as with `alpine`.
- `--kernel alpine`: the image's own kernel (an EFI zboot file, which libkrun loads as is) and initramfs,
  for an image built with `AIRT_KERNEL=alpine`. Alpine's virtio-mmio is a module, which `/init` loads before
  it looks for disks; its console is the serial port (`ttyAMA0`).
- `--kernel krunfw`: libkrunfw's kernel (Linux 6.12, everything built in, no modules). It cannot load an
  initramfs, so the initramfs is unpacked (afresh for each boot) into a directory that becomes the root over
  virtio-fs, with `init=/init`; the console is the serial port too. Each file gets the xattr
  `user.containers.override_stat` (`os-image/libkrun/root-owners.py`), so the guest sees the archive's owners
  (root) and modes rather than the Mac user's uid and umask.
- `--port PORT`: a network card on QEMU's user network, the same one `run-qemu.sh --net` gives (DHCP,
  10.0.2.15), with `127.0.0.1:PORT` forwarded to the guest's 8080. It is served by a second QEMU process
  that runs nothing but that network. libkrun's own TSI networking is not used: Alpine's kernel lacks it,
  and with libkrunfw's kernel a gateway on the guest's `0.0.0.0` is published on all of the Mac's addresses.

```bash
./os-image/bench-vm.sh --rounds 3            # QEMU vs libkrun (both kernels), SmolLM2 and Qwen3-0.6B
```

`bench-vm.sh` boots the same image and disks under each VM, rotating the order each round, and measures
launch to `airtd ready`, the model's load time, chat speed through the gateway (temperature 0, fixed prompt and
max tokens) and the VM process's peak RSS. Each round is gated on `crates/airt-engine/calibration/quiet.py`
and marked unofficial when the machine is not quiet; the run's record (`record.py`) says whether it counts.
QEMU boots with `--direct` (no UEFI and GRUB), so all three boot a kernel directly. These three boot
`--image`, the Alpine-kernel image (default `dist/airt-os-arm64-alpinek.img`). `--vms` can add `qemu-airt`
and `krun-airt`, which boot `--airt-image`, the image with our kernel (default `dist/airt-os-arm64.img`), and,
for libkrun, `--airt-kernel FILE` (the raw `Image-airt`; by default as `run-libkrun.sh` picks it).

## Boot test without a VM (arm64)

```bash
./os-image/test-unkernel.sh            # boots dist/airt-os-arm64.img, checks airtd and airt-cli, prints PASSED/FAILED
./os-image/test-unkernel.sh --shell    # the same boot as an interactive console (Ctrl-] quits)
./os-image/test-unkernel.sh --models-disk models.img [--data-disk data.img] image.img   # the model from a disk
```

Runs the image's own initramfs on [unkernel](https://unkernel.dev) (Linux compiled to WebAssembly) under Node 24+.
It covers `/init`, busybox, `airtd` and `airt-cli`; it does not cover GRUB, UEFI or the image's kernel, so a release
still needs one real boot in UTM (or QEMU, below). The first run installs the `unkernel` npm package into
`dist/cache/unkernel` (`AIRT_CACHE_DIR` names another cache directory).

With `--models-disk` (for an image built with `AIRT_MODELS=none`) the disk is attached read-only, the same
chat checks run against the model on it, and the test then boots a second time the way the browser page does:
it talks to airtd over vsock (`os-image/web/vsock-check.mjs`) and checks a question, a follow-up in the same
conversation, a prompt full of shell syntax (passed as text), a refused request, a stopped reply, and that
`/models` refuses writes. `--data-disk` adds a data disk (the test writes to that file).

## Running in a browser tab (arm64)

```bash
./os-image/run-browser.sh              # then open http://localhost:8787/ (Chrome/Edge 137+, Firefox 153+, Safari 27+)
```

Serves `os-image/web/` (a console page and a small static server), which boots the same initramfs on unkernel
inside the tab. Page parameters: `?mem=2048` (guest MiB; default: enough to unpack the image, plus the models disk, at least 1024), `?cpus=4` (guest CPUs, each in a Web
Worker; default half the device's threads, at most 4), `?verbose=1` (show the kernel log). The engine uses one
thread per guest CPU (`AIRT_THREADS` overrides it): SmolLM2-135M Q8_0 answers at about 8 tokens/s on one CPU and
22 on four, once warm (the first reply after boot is slower while each CPU compiles its hot code).
`PORT=9000 ./os-image/run-browser.sh` picks another port. Same coverage limits as the boot test above.

**The model from a disk.** A model packed into the image is held in the tab's memory twice while it unpacks.
A models disk avoids that, and is read only as far as the model is used:

```bash
AIRT_MODELS=none ./os-image/build-image.sh arm64
./os-image/make-models-disk.sh models.img dist/cache/models/Qwen3-0.6B-Q8_0.gguf
./os-image/make-data-disk.sh data.img 256                     # optional
./os-image/run-browser.sh --models-disk models.img --data-disk data.img dist/airt-os-arm64.img
```

The server answers Range requests, and the page attaches `/models.img` read-only (`/dev/wda`, mounted at
`/models`). The data disk is attached with its changes kept in the browser (IndexedDB), so `/data` survives a
reload; the file on the Mac is never written. One tab at a time keeps them (a second tab gets a copy in
memory and says so). `?data=reset` forgets the saved changes, `?data=off` and `?models=off` leave a disk out.
A rebuilt disk file has a new ETag, and the browser then drops its saved changes to the old one.
`AIRT_WEB_INITRAMFS=FILE` puts the initramfs taken out of the image somewhere other than `dist/`.

**The prompt box.** Beside the terminal, a box sends questions to airtd and shows each answer as it streams,
with its speed. It keeps the conversation: every question goes with the turns before it (`chat_messages`;
airtd reuses their cache blocks), and New chat starts over; Stop ends an answer. `?max=N` sets the most tokens
per answer (default 256). The page and the guest talk over vsock, not through the terminal: the page sets
`airt.vsock=1010` on the kernel command line, `/init` then starts `airt-cli serve-vsock 1010`, and each
connection carries one JSON request to airtd. The prompt is a JSON string from the page to airtd and never
passes through a shell. Only `ping`, `stats` and `chat_messages` are served on that port. Without
`airt.vsock=` (UTM, QEMU, USB) nothing listens. An image built before this has no `serve-vsock`: the box
says so and the terminal works as before.

Measured in headless Chrome 159 on an M3 (4 guest CPUs unless noted):

| setup | airtd answers | first answer (prompt 37 tokens) | speed |
|---|---|---|---|
| SmolLM2-135M packed in the image | 1.9 s after page load | 1.2 s to the first token | 21 tok/s |
| SmolLM2-135M on a models disk, data disk | 1.4 s | 2.8 s (the model is read from the disk) | 20–22 tok/s |
| the same, 2 guest CPUs | 1.4 s | 2.6 s | 13 tok/s |
| Qwen3-0.6B on a models disk (643 MiB; 1536 MiB guest) | 1.1 s | 6.5 s (prompt 19 tokens) | 6.5 tok/s |

airtd maps the model file, so "loaded" (well under a second) only reads its header; the first prompt reads
the weights from the disk.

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

The console shows on the VM's window through the firmware's framebuffer (the `simpledrm` driver), and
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
