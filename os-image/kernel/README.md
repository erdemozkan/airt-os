# AIRT kernel

Our own build of Linux 6.12 (long-term), for AIRT-OS images. It starts from
Alpine's `linux-virt` config, so every machine that boots Alpine's kernel
today should boot this one, and changes only what `airt.config` lists: the
virtio drivers every AIRT boot needs are built in, virtio-fs can use DAX,
KASLR is on, and sound, KVM, debug info and some unused file systems are off.
The plan and the reasons are in `docs/kernel-plan.md`.

## Files

| File | What it is |
|---|---|
| `VERSION` | The pinned kernel.org tarball: version, release date, URL, SHA-256. |
| `base/config-alpine-6.12.13-virt-aarch64`, `base/config-alpine-6.12.13-virt-x86_64` | Alpine's configs, unchanged: `boot/config-6.12.13-0-virt` from `alpine-virt-3.21.3-aarch64.iso` and `alpine-virt-3.21.3-x86_64.iso` (the ISOs `build-image.sh` pins). |
| `airt.config` | Our changes, for both architectures. Each group is commented. |
| `airt-arm64.config`, `airt-x86_64.config` | Per-architecture lines (boot format options the outputs depend on). |
| `build-kernel.sh` | Fetches, checks, configures and builds. |

## Building

On Linux (the build needs about 5 GB and a case-sensitive file system):

```sh
sudo apt-get install build-essential bc bison flex libssl-dev libelf-dev \
  dwarves cpio kmod python3 rsync openssl perl xz-utils curl
os-image/kernel/build-kernel.sh --arch arm64 --out /tmp/airt-kernel-out --jobs "$(nproc)"
```

`--arch` must match the machine (or set `CROSS_COMPILE`). `--work DIR` sets
where the source is unpacked (default `$TMPDIR/airt-kernel-work`).
`--config-only` stops after the config step, which is quick and enough to
review a change to `airt.config`.

The script stops with an error if the tarball's SHA-256 is not the one in
`VERSION`, or if any line of the fragments did not end up in the final config
with the asked value (`config-check.txt` lists each line).

## Building on GitHub

`.github/workflows/kernel.yml` ("AIRT kernel") runs `build-kernel.sh` on
GitHub's runners: arm64 on `ubuntu-24.04-arm`, x86_64 on `ubuntu-24.04`. It
runs on a push to the branch `kernel-build` that changes this folder or the
workflow, or by hand (Actions > AIRT kernel > Run workflow). Each architecture's
outputs are an artifact, `airt-kernel-arm64` and `airt-kernel-x86_64`, kept
30 days (`gh run download` fetches them).

## Outputs

| File | |
|---|---|
| `vmlinuz-airt` | arm64: EFI zboot image. x86_64: bzImage. For QEMU, UTM, PCs and the image's UEFI boot. |
| `Image-airt` | arm64 only: the raw Image, for libkrun (`krun_set_kernel`). |
| `modules-airt-<arch>.tar.gz` | `lib/modules/<release>/`: the modules (stripped, signed, uncompressed), `modules.dep`, `modules.builtin` and the rest of depmod's files. |
| `modules.builtin`, `modules.builtin.modinfo` | What is built in. busybox `modprobe` treats these as already loaded. |
| `config-airt-<arch>` | The final `.config`. |
| `diffconfig-airt-<arch>.txt` | `scripts/diffconfig` from Alpine's config to ours. Keep the latest one in the repo next to the fragments. |
| `config-check.txt` | Each fragment line and whether it held. |
| `module-signing-cert-<arch>.pem` | The public certificate the modules are signed with. |
| `build-info.txt` | Versions, input checksums, toolchain. |
| `SHA256SUMS` | Checksums of all of the above. |

The release string is `<version>-airt` (for example `6.12.121-airt`).

## Module signing

Each build makes a new key pair (the kernel's own `certs/signing_key.pem`
mechanism), signs the modules at `modules_install`, and then deletes the
private key; only the public certificate is kept. No one, us included, can
sign another module for that kernel afterwards. (Init will also turn module
loading off after boot.)

Because the key is new each time, the kernel and modules are not
bit-for-bit identical between two builds. Everything else is fixed: pinned
source and checksum, `KBUILD_BUILD_TIMESTAMP` (the release date in `VERSION`),
`KBUILD_BUILD_USER=airt`, `KBUILD_BUILD_HOST=airt-build`, a sorted modules
tarball with fixed times and owners.

## Licence (GPL-2.0)

Linux is GPL-2.0. Every AIRT-OS image that ships this kernel must come with
its corresponding source: the final config (`config-airt-<arch>`), our
fragments and any patches (this folder), and the exact source tarball's URL
and SHA-256 (`VERSION`, also in `build-info.txt`). There are no patches yet.

## Moving to a newer 6.12.y

1. Read the newest 6.12 version and its date from
   <https://www.kernel.org/releases.json> (the `longterm` 6.12 line).
2. Take the SHA-256 of `linux-6.12.<y>.tar.xz` from
   <https://cdn.kernel.org/pub/linux/kernel/v6.x/sha256sums.asc>.
3. Change all five values in `VERSION`.
4. Push to `kernel-build` (or run the workflow by hand), check that the config
   check passed and that the diffconfig changed only as expected, then run the
   image tests with the new kernel.
