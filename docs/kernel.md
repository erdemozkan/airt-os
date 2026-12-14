# The AIRT kernel

AIRT-OS images boot our own Linux kernel by default. This page says what it is, what we changed and
why, how it is built and updated, and what anyone who gives out an image must do under GPL-2.0.

The files are in [`os-image/kernel/`](../os-image/kernel). Its
[README](../os-image/kernel/README.md) has the build commands and the list of outputs.

## What it is

- Linux 6.12, the long-term branch. Today: 6.12.121, released 2026-12-06. `uname -r` shows
  `6.12.121-airt`.
- The source is the kernel.org tarball, pinned by version and SHA-256 in
  [`os-image/kernel/VERSION`](../os-image/kernel/VERSION).
- The config starts from Alpine's `linux-virt` config (6.12.13, the kernel in the Alpine ISO that
  `build-image.sh` pins), unchanged, in `os-image/kernel/base/`. Our changes are one small file on top:
  [`airt.config`](../os-image/kernel/airt.config), plus a few lines per architecture
  (`airt-arm64.config`, `airt-x86_64.config`).
- One patch of our own, for arm64 (see [The patch](#the-patch-a-kaslr-seed-under-libkrun)).
- Built for arm64 and x86_64.

Starting from Alpine's config means that a machine that boots Alpine's kernel should boot this one too.
Real hardware drivers (storage, network cards, USB, GPUs) stay as modules, as in Alpine.

`AIRT_KERNEL=alpine ./os-image/build-image.sh ARCH` still builds an image with Alpine's kernel.

### Why we have it

- **Start-up and memory.** The drivers every AIRT boot needs are built in, so `/init` loads no module
  for them. See [Measured results](#measured-results).
- **Current security fixes.** Alpine's kernel in our ISO is 6.12.13. We pick the 6.12.y release
  ourselves and follow the newer ones.
- **KASLR everywhere.** Alpine has it off on arm64. Ours has it on, also under libkrun on a Mac,
  where the kernel finds no random seed by itself.
- **Module lock.** After boot, no module can be loaded, even by root.

## What we changed and why

Every line of `airt.config` is checked after the config step: `build-kernel.sh` stops if any line did
not end up in the final config with exactly that value (`config-check.txt` in each build lists them).
The full difference to Alpine's config is in each build's `diffconfig-airt-<arch>.txt`.

| Group | Options | Why |
|---|---|---|
| Name | `LOCALVERSION="-airt"` | `uname -r` says it is our kernel (`6.12.y-airt`). `/init` uses this to decide on the module lock. |
| Built-in virtio drivers | `VIRTIO_MMIO`, `VIRTIO_BLK`, `EXT4_FS`, `VIRTIO_NET`, `PACKET` | Disks, ext4 (models and data disks), the network card, and packet sockets (DHCP needs them). Built in, so nothing is loaded at boot. MMIO is the transport libkrun uses; virtio-pci was already built in. |
| VSOCK | `VSOCKETS`, `VIRTIO_VSOCKETS`, `VIRTIO_VSOCKETS_COMMON` | airtd's port to the host. Built in, so it works after the module lock. |
| Random numbers | `HW_RANDOM`, `HW_RANDOM_VIRTIO` | Random numbers from the host, early in boot. |
| virtio-fs and DAX | `FUSE_FS`, `VIRTIO_FS`, `ZONE_DEVICE`, `FS_DAX`, `FUSE_DAX` | A host folder in the guest. With DAX, a file can be mapped from host memory with no copy in guest RAM. |
| Screen | `DRM`, `DRM_VIRTIO_GPU` | The virtio GPU, built in. DRM must be built in for a built-in driver. |
| Size | `NR_CPUS=64` | Alpine has 4096 (arm64) and 256 (x86_64). 64 covers large PCs and saves per-CPU memory. |
| KASLR | `RANDOMIZE_BASE=y` | The kernel is loaded at a random address. Alpine has it off on arm64 (on for x86_64). |
| Yama | `SECURITY_YAMA=y` | Alpine names Yama in its LSM list but does not build it. Now the list means what it says: ptrace only of a process's own children. |
| Kept hardening | `STACKPROTECTOR_STRONG`, `INIT_ON_ALLOC_DEFAULT_ON`, `SECURITY_LANDLOCK`, `SECCOMP_FILTER`, `SECURITY_LOCKDOWN_LSM`, `HARDENED_USERCOPY`, `STRICT_KERNEL_RWX` | Alpine has them already. Listed so the check fails if one ever changes. |
| No KVM | `KVM` off | A guest runs no VMs of its own. |
| No debug info | `DEBUG_INFO_NONE=y` | A much smaller build. |
| No sound | `SOUND` off | Alpine builds ALSA and its drivers (virtio-snd too) as modules. AIRT plays no sound. |
| No radios | `WIRELESS`, `WLAN`, `BT` off | Already off in Alpine; kept off on purpose. |
| Old protocols | `IP_DCCP`, `LLC2` off | DCCP is deprecated upstream and has a long CVE history. |
| Unused file systems | NTFS (both drivers), ReiserFS, JFS, UFS, SysV, EFS, ROMFS, cramfs, GFS2, OCFS2, Ceph, F2FS, NILFS2, the NFS server and the SMB server off | AIRT never mounts them and serves no files. Kept: ext4, FAT (the EFI partition), exFAT, ISO 9660, UDF, squashfs, overlayfs, 9p, XFS, Btrfs, the NFS and CIFS clients. |
| Module signing | `MODULE_SIG`, `MODULE_SIG_ALL`, `MODULE_SIG_KEY="certs/signing_key.pem"` | Each build makes a new key pair, signs every module, then deletes the private key. Only the public certificate is kept (`module-signing-cert-<arch>.pem`). No one, us included, can sign another module for that kernel. |
| No module compression | `MODULE_COMPRESS` off | The build machine's `depmod` (Ubuntu's kmod) could not read `.ko.gz` files, which left `modules.dep` empty. The modules tarball and the image's initramfs are compressed as a whole anyway. |

Per architecture, these lines are Alpine's values already. They are listed so the check fails if they
change, because the outputs depend on them:

- arm64: `EFI_STUB`, `EFI_ZBOOT`, `KERNEL_GZIP` (`vmlinuz-airt` is an EFI zboot image; `Image-airt` is
  the raw Image for libkrun).
- x86_64: `EFI_STUB` (the bzImage boots straight from UEFI), `KVM_GUEST` (guest helpers under KVM).

Note on signing: `MODULE_SIG_FORCE` is off, as in Alpine. Signing alone does not stop an unsigned
module from loading. What stops every module after boot is the [module lock](#modules).

## The patch: a KASLR seed under libkrun

KASLR needs a random seed early in boot. On arm64 the kernel takes it from `/chosen/kaslr-seed` in the
device tree, or from the CPU's `RNDR` instruction. Under libkrun on macOS there is neither: libkrun's
device tree has no `kaslr-seed`, and Apple's CPUs (the M3 too) have no `RNDR`. So KASLR was off there
("KASLR disabled due to lack of seed").

[`patches/0001-arm64-kaslr-seed-from-cmdline.patch`](../os-image/kernel/patches/0001-arm64-kaslr-seed-from-cmdline.patch)
changes one file, `arch/arm64/kernel/pi/kaslr_early.c`:

- Only when neither the device tree nor `RNDR` gives a seed, the kernel looks in the command line
  (`bootargs` in `/chosen`) for `airt.kaslr_seed=` followed by exactly 16 hex digits.
- It then overwrites those 16 digits with `0` in place, before the kernel copies the command line. So
  `/proc/cmdline` and the boot log show only zeros.
- A malformed value, or a seed of 0, is no seed: KASLR stays off, as before. `nokaslr` still turns
  KASLR off.

`build-kernel.sh` applies it for arm64 only (it touches only `arch/arm64/`), with no fuzz: if it does
not apply exactly, the build stops.

How the seed gets there: `run-libkrun.sh --kernel airt` (its default) runs the launcher
(`os-image/libkrun/run-libkrun.c`) with `-K`. For each boot the launcher:

1. draws 8 random bytes with `arc4random_buf` (and draws again if they are all zero);
2. appends ` airt.kaslr_seed=<16 hex digits>` to the command line it gives libkrun;
3. clears the seed and wipes its copy of the command line (`memset_s`) once libkrun has its own.

The seed is never on the launcher's own command line and never printed.

QEMU and UEFI boots do not need this: they get a seed the normal way (the firmware or the EFI stub).
On x86_64 the patch is not applied; KASLR there works as in Alpine.

## Modules

`build-image.sh` takes the modules the image needs out of the build's modules tarball with
[`pick-modules.py`](../os-image/kernel/pick-modules.py):

- the same module names as an Alpine-kernel image carries: the drivers under `gpu`, `video`, `i2c`,
  `usb`, `hid`, `virtio` and `input` in Alpine's initramfs, plus disks (virtio, SCSI, NVMe, SATA),
  ext4, network cards (virtio, Intel e1000/e1000e), `af_packet` and virtio-rng;
- a name our kernel has built in is skipped, and so is a name it does not have;
- each kept module comes with everything it depends on, and a `modules.dep` for exactly those;
- `modules.builtin` goes in too, so busybox `modprobe` treats built-in drivers as already loaded.

The full build has 852 modules on arm64 and 845 on x86_64 (`build-info.txt`); the image carries only
the ones picked.

**The module lock.** On a kernel whose release ends in `-airt`, `/init` writes `1` to
`/proc/sys/kernel/modules_disabled` after it has loaded its drivers (disk, screen, network). The boot
log says `[init] Modules: loading locked (kernel.modules_disabled=1)`. From then on:

- no module can be loaded, not even by root;
- the lock cannot be undone until the next boot.

What is needed later (vsock, the gateway's TLS, the data disk) is built into our kernel. Alpine's kernel
builds vsock and more as modules, so on an Alpine-kernel image `/init` does not lock.

## Where it is built

On GitHub Actions: [`.github/workflows/kernel.yml`](../.github/workflows/kernel.yml) ("AIRT kernel").

- arm64 builds on `ubuntu-24.04-arm`, x86_64 on `ubuntu-24.04`. Each runs `build-kernel.sh` natively.
- It runs on a push to the `kernel-build` branch that changes `os-image/kernel/` or the workflow, or by
  hand (Actions > AIRT kernel > Run workflow).
- The actions it uses (`checkout`, `upload-artifact`) are pinned by commit, not by tag. The workflow
  can only read the repository (`contents: read`).
- Each architecture's outputs become an artifact, `airt-kernel-arm64` and `airt-kernel-x86_64`. GitHub
  keeps them 30 days. A pinned build is kept for good in a GitHub release (below).

The build fixes everything it can: the pinned source and its checksum, the build time (the release
date in `VERSION`), the build user and host, and a sorted modules tarball with fixed times and owners.
Only the signing key is new each time, so two builds are not bit-for-bit the same.

### How the image build gets it

- [`PINNED`](../os-image/kernel/PINNED) names the build images use: its GitHub release (today
  [`kernel-6.12.121-airt`](https://github.com/erdemozkan/airt-os/releases/tag/kernel-6.12.121-airt),
  release `6.12.121-airt`), the Actions run that built it (49153734040), and, per architecture, the
  SHA-256 of the release tarball and of the build's `SHA256SUMS`. `SHA256SUMS` lists the SHA-256 of
  every other file of the build. The release is the build's lasting home; the run's artifacts expire.
- `./os-image/kernel/fetch-kernel.sh` downloads the pinned tarballs from the release with `curl` (no
  GitHub login) into `dist/kernel/<arch>`. It checks each tarball's SHA-256 against `PINNED`, unpacks
  only plain files (no absolute paths, `..` or links), then checks the result (the pinned
  `SHA256SUMS`, then every file against it), and only then keeps it. `--verify-only` checks without
  downloading.
- `build-image.sh` runs the same check before each build. A build that is not the pinned one (for
  example one you built yourself, given with `AIRT_KERNEL_DIR=DIR`) is used only with
  `AIRT_KERNEL_UNPINNED=1`.
- `AIRT_KERNEL=alpine` uses Alpine's kernel from the checked ISO instead. That image is named
  `...-alpinek.img`.

## Measured results

Two 5-VM runs of `os-image/bench-vm.sh` on an Apple M3 MacBook Air on power, on 2026-12-14: each
3 rounds, both models, fresh images without a packed model (the models come on a disk), 2048 MiB
and 4 CPUs per VM. The quiet check passed before every round, but in each run a few measurements
had another program busy right after (Chrome, or a macOS background service), so the tool marks
both runs unofficial. The two runs agree. These are the second run's medians:

| VM | Start, SmolLM2 | Start, Qwen3 | Memory, SmolLM2 | Memory, Qwen3 | Chat speed, SmolLM2 / Qwen3 |
|---|---|---|---|---|---|
| QEMU + Alpine's kernel | 0.86 s | 0.85 s | 614 MiB | 1730 MiB | 340 / 97 tok/s |
| QEMU + our kernel | 0.70 s | 0.69 s | 557 MiB | 1677 MiB | 340 / 97 tok/s |
| libkrun + Alpine's kernel | 0.88 s | 0.98 s | 559 MiB | 1669 MiB | 347 / 96 tok/s |
| libkrun + libkrunfw's kernel | 0.69 s | 0.69 s | 468 MiB | 1460 MiB | 334 / 94 tok/s |
| libkrun + our kernel | 0.60 s | 0.71 s | 496 MiB | 1606 MiB | 339 / 97 tok/s |

"Start" is from the VM process's start to `airtd ready`; "Memory" is the VM's peak RSS.

In short: our kernel starts as fast as libkrunfw's, about 0.15-0.3 s sooner than Alpine's, on QEMU
as well as libkrun. It uses about 55-65 MiB less memory than Alpine's kernel with both models, on
both; libkrunfw's kernel stays the smallest.
Chat speed does not change, because the model runs on the CPU either way.

## How to update it

The aim: follow the 6.12.y security releases, about once a month. `os-image/kernel/bump-kernel.sh`
does the bookkeeping; building, testing and pinning are still started by hand.

1. `os-image/kernel/bump-kernel.sh --check` reads <https://www.kernel.org/releases.json> (the
   `longterm` 6.12 line) and prints the pinned and the newest 6.12.y and how many days behind the pin
   is. It exits 0 if the pin is current and 10 if there is a newer 6.12.y.
2. `os-image/kernel/bump-kernel.sh` (no option) takes the SHA-256 of `linux-6.12.<y>.tar.xz` from
   <https://cdn.kernel.org/pub/linux/kernel/v6.x/sha256sums.asc> and rewrites all five values in
   `os-image/kernel/VERSION` (version, release date, tarball name, URL, SHA-256) at once. It stays on
   6.12, refuses an older version, and needs exactly one well-formed line for the tarball. The
   signature of the sum list is checked only if `gpg` has kernel.org's checksum key already; otherwise
   it says so and the list is trusted on HTTPS alone.
3. Push to the `kernel-build` branch (or run the workflow by hand). Check that the patch still applied
   (the build stops if not), that the config check passed, and that the diffconfig changed only as
   expected.
4. Test with the new build: `os-image/test-qemu.sh --gateway --tls` on a selftest image, and a boot
   under libkrun (`run-libkrun.sh`).
5. Fetch both artifacts of the run into `DIR/arm64` and `DIR/x86_64` (`gh run download`), then
   `os-image/kernel/bump-kernel.sh --pin RUN --kernel-dir DIR`. It rewrites `os-image/kernel/PINNED`
   (run id, release, the SHA-256 of each architecture's `SHA256SUMS`) only if both builds match their
   `SHA256SUMS` and are the release in `VERSION`.
6. Make the GitHub release `kernel-<release>` with both tarballs, the patch and the source's URL and
   SHA-256, then `os-image/kernel/bump-kernel.sh --pin-release kernel-<release> --tarballs DIR`. It
   checks that each tarball holds the pinned build and records the tag and the tarballs' SHA-256 in
   `PINNED` (the steps: `os-image/kernel/README.md`).

`build-image.sh` reminds us: when the pinned kernel was released more than 30 days ago it prints a
note to run `bump-kernel.sh --check`, and it warns when `PINNED` and `VERSION` disagree. It works
offline and never stops the build.

## GPL-2.0

Linux is under GPL-2.0. This is a plain summary of what that means for AIRT-OS images, not legal
advice.

Anyone who gives out an image with this kernel (as a file, on a USB stick, preinstalled, ...) must also
offer its corresponding source. For this kernel that is:

- the exact source: the kernel.org tarball's URL and SHA-256 (in `VERSION`, and in each build's
  `build-info.txt`);
- our config: `airt.config`, the per-architecture fragments, Alpine's base configs, and the final
  config of that build (`config-airt-<arch>`);
- our patches: `os-image/kernel/patches/`;
- the build scripts (`build-kernel.sh`).

What the repo already does:

- All of the above is in `os-image/kernel/` in this public repository.
- Each build's outputs also carry the final config (`config-airt-<arch>`), every applied patch as it
  is, and `build-info.txt`, which lists the source URL and SHA-256, each fragment and patch with its
  SHA-256, and the repository commit.
- The pinned build's GitHub release carries the patch as its own file and links the kernel.org source
  tarball with its SHA-256. Each build tarball in it carries that build's config
  (`config-airt-<arch>`).

What a distributor must keep doing:

- The image itself does not carry these files today. Ship them next to each image (or a written offer
  for them), for the exact kernel build in that image.
- Keep them available for as long as the GPL asks. The GitHub release keeps them for the pinned build;
  do not delete a release while images with its kernel are given out.
- When the kernel changes, the files must match the new build.

## Known limits

- The x86_64 image with our kernel has not yet been booted on real hardware or in UTM.
- The GPU (virtio-gpu with Venus) is for later. It needs patches and work in the image that are not
  done.
- Between updates, fixes released after the pinned 6.12.y are missing.
