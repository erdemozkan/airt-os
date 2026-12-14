# AIRT kernel

Our own build of Linux 6.12 (long-term), the default kernel of AIRT-OS images
(`build-image.sh`; `AIRT_KERNEL=alpine` builds an image with Alpine's instead).
It starts from Alpine's `linux-virt` config, so every machine that boots
Alpine's kernel today should boot this one, and changes only what
`airt.config` lists: the
virtio drivers every AIRT boot needs are built in, virtio-fs can use DAX,
KASLR is on, and sound, KVM, debug info and some unused file systems are off.
On top of the source, a few small patches of our own (`patches/`).
What we changed and why, how to update it, the measured results and the GPL-2.0
duties are in [`docs/kernel.md`](../../docs/kernel.md).

## Files

| File | What it is |
|---|---|
| `VERSION` | The pinned kernel.org tarball: version, release date, URL, SHA-256. |
| `base/config-alpine-6.12.13-virt-aarch64`, `base/config-alpine-6.12.13-virt-x86_64` | Alpine's configs, unchanged: `boot/config-6.12.13-0-virt` from `alpine-virt-3.21.3-aarch64.iso` and `alpine-virt-3.21.3-x86_64.iso` (the ISOs `build-image.sh` pins). |
| `airt.config` | Our changes, for both architectures. Each group is commented. |
| `airt-arm64.config`, `airt-x86_64.config` | Per-architecture lines (boot format options the outputs depend on). |
| `patches/*.patch` | Our changes to the kernel source (see below). |
| `build-kernel.sh` | Fetches, checks, patches, configures and builds. |
| `PINNED` | The build images use by default: its GitHub release and the SHA-256 of each tarball, the GitHub Actions run that built it, and the SHA-256 of each architecture's `SHA256SUMS`. |
| `fetch-kernel.sh` | Downloads the pinned build from its GitHub release into `dist/kernel/<arch>` and checks it (`--verify-only`: checks only). |
| `bump-kernel.sh`, `bump-kernel.py` | Checks kernel.org for a newer 6.12.y (`--check`), moves `VERSION` to it, pins a new CI run in `PINNED` (`--pin`) and its release (`--pin-release`), and warns when the pin is old (`--age`). |

## Building

On Linux (the build needs about 5 GB and a case-sensitive file system):

```sh
sudo apt-get install build-essential bc bison flex libssl-dev libelf-dev \
  dwarves cpio kmod python3 rsync openssl perl xz-utils curl patch
os-image/kernel/build-kernel.sh --arch arm64 --out /tmp/airt-kernel-out --jobs "$(nproc)"
```

`--arch` must match the machine (or set `CROSS_COMPILE`). `--work DIR` sets
where the source is unpacked (default `$TMPDIR/airt-kernel-work`).
`--config-only` stops after the config step, which is quick and enough to
review a change to `airt.config`.

The script stops with an error if the tarball's SHA-256 is not the one in
`VERSION`, or if any line of the fragments did not end up in the final config
with the asked value (`config-check.txt` lists each line).

## Patches

`build-kernel.sh` applies every `patches/*.patch` in name order right after
unpacking, with `patch -p1 --forward --fuzz=0`: a hunk that does not apply
exactly stops the build. A patch whose files are all under `arch/arm64/` is
applied for arm64 only (all under `arch/x86/`: x86_64 only); any other patch
for both. `build-info.txt` lists each patch, its SHA-256 and whether it was
applied, and the applied patches are copied to the outputs as they are.
Patches are git-style diffs (`a/` and `b/` paths) against the exact version
in `VERSION`; moving to a newer 6.12.y means checking that each still applies.

| Patch | What it does |
|---|---|
| `0001-arm64-kaslr-seed-from-cmdline.patch` | arm64 only. libkrun on macOS gives the guest no `/chosen/kaslr-seed` and Apple's CPUs have no `RNDR`, so KASLR found no seed there ("KASLR disabled due to lack of seed"). When neither gives one, the kernel's early boot code reads `airt.kaslr_seed=` followed by exactly 16 hex digits from the command line, then overwrites those digits with `0` in the device tree before the kernel copies the command line, so `/proc/cmdline` and the boot log show only zeros. A malformed value or 0 is no seed; `nokaslr` still turns KASLR off. `run-libkrun.sh --kernel airt` (its default) passes a fresh random seed for each boot (made inside the launcher, never on its command line or in a log). Under QEMU and on PCs nothing changes: the EFI stub gives the seed. |

## Building on GitHub

`.github/workflows/kernel.yml` ("AIRT kernel") runs `build-kernel.sh` on
GitHub's runners: arm64 on `ubuntu-24.04-arm`, x86_64 on `ubuntu-24.04`. It
runs on a push to the branch `kernel-build` that changes this folder or the
workflow, or by hand (Actions > AIRT kernel > Run workflow). Each architecture's
outputs are an artifact, `airt-kernel-arm64` and `airt-kernel-x86_64`, kept
30 days (`gh run download` fetches them). A pinned build is then kept in a
GitHub release (below).

## The pinned build

`PINNED` names the build that images use by default: the GitHub release
[`kernel-6.12.121-airt`](https://github.com/erdemozkan/airt-os/releases/tag/kernel-6.12.121-airt)
(release `6.12.121-airt`), built by CI run 49153734040. For each architecture
it holds the SHA-256 of the release tarball and of the build's `SHA256SUMS`,
which lists the SHA-256 of every other file of the build. The release is the
build's lasting home. The run's artifacts expire after 30 days; the release
does not.

```sh
./os-image/kernel/fetch-kernel.sh                 # both architectures, into dist/kernel/<arch>
./os-image/kernel/fetch-kernel.sh --arch arm64    # one
./os-image/kernel/fetch-kernel.sh --verify-only   # check dist/kernel/ only, no download
./os-image/kernel/fetch-kernel.sh --from DIR      # the tarballs from DIR, no download
```

`fetch-kernel.sh` needs `curl` and `python3`, and no GitHub login. It
downloads `airt-kernel-<release>-<arch>.tar.gz` from the release over HTTPS
into a new directory, checks the tarball's SHA-256 against `PINNED`, and
unpacks it. Only plain files directly in `airt-kernel-<arch>/`, each listed
in its `SHA256SUMS`, are allowed: an absolute path, `..`, a link or a
subdirectory stops it. Then it checks the result (the pinned `SHA256SUMS`,
then every file against it), and only then moves it into place. It never
replaces a directory that holds something else. `--from-run` downloads the
CI run's artifacts with the `gh` CLI instead, while they last.
`build-image.sh` runs the same check before each build, and stops on a build
that is not the pinned one unless `AIRT_KERNEL_UNPINNED=1` (for a kernel you
built yourself, with `AIRT_KERNEL_DIR`).

To pin a new build: run the workflow, fetch both artifacts into one directory,
then let `bump-kernel.sh --pin` check them and rewrite `PINNED`:

```sh
gh run download RUN -R erdemozkan/airt-os -n airt-kernel-arm64 -D /tmp/k/arm64
gh run download RUN -R erdemozkan/airt-os -n airt-kernel-x86_64 -D /tmp/k/x86_64
./os-image/kernel/bump-kernel.sh --pin RUN --kernel-dir /tmp/k
```

It changes `PINNED` only if every file of both builds matches its own
`SHA256SUMS` and both modules tarballs are release `<KERNEL_VERSION>-airt` from
`VERSION`. Then it writes the run id, the release and the SHA-256 of each
`SHA256SUMS`. For a new build it also sets `tag` and `tarball-sha256-*` to
`none`, so `fetch-kernel.sh` cannot fetch it until its release is pinned.

Then make the release and pin it. Each tarball holds one directory,
`airt-kernel-<arch>`, with exactly the artifact's files:

```sh
R=6.12.122-airt                       # the new release
mkdir -p /tmp/rel
for a in arm64 x86_64; do
  rm -rf /tmp/rel/airt-kernel-$a && cp -R /tmp/k/$a /tmp/rel/airt-kernel-$a
  COPYFILE_DISABLE=1 tar -C /tmp/rel -czf /tmp/rel/airt-kernel-$R-$a.tar.gz airt-kernel-$a
done
./os-image/kernel/bump-kernel.sh --pin-release kernel-$R --tarballs /tmp/rel
```

(`COPYFILE_DISABLE=1` keeps macOS from adding `._` files, which the check
refuses.) `--pin-release` unpacks each tarball the same way `fetch-kernel.sh`
does, checks every file against its `SHA256SUMS` and that `SHA256SUMS`
against `PINNED`, and only then writes `tag` and both `tarball-sha256-<arch>`.
Upload both tarballs, `patches/*.patch` and a `SHA256SUMS` of them to the
release `kernel-<release>`, with the kernel.org source URL and SHA-256 from
`VERSION` in its notes. The run id and release named in this file and in
`docs/kernel.md` are updated by hand.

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
| `build-info.txt` | Versions, input checksums (patches included), toolchain. |
| `<patch>.patch` | Each patch applied to this build, as it is in `patches/`. |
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
fragments and our patches (this folder; the applied patches are also in each
build's outputs and listed with their SHA-256 in `build-info.txt`), and the
exact source tarball's URL and SHA-256 (`VERSION`, also in `build-info.txt`).
The pinned build's GitHub release carries the patches and names the source
tarball's URL and SHA-256; each build tarball carries its config.
The patches must go out with every image that carries the kernel, like the config.

## Moving to a newer 6.12.y

```sh
./os-image/kernel/bump-kernel.sh --check   # exit 0: current, 10: a newer 6.12.y exists
./os-image/kernel/bump-kernel.sh           # move VERSION to it
```

`--check` reads <https://www.kernel.org/releases.json> (the `longterm` 6.12
entry) and prints the pinned and the newest version, and how many days behind
the pin is. Without `--check` it also takes the SHA-256 of
`linux-6.12.<y>.tar.xz` from
<https://cdn.kernel.org/pub/linux/kernel/v6.x/sha256sums.asc> (exactly one
well-formed line, or it stops) and rewrites all five values in `VERSION` at
once. It never downloads the tarball, never leaves the 6.12 branch and never
goes back to an older version. If `gpg` is installed and kernel.org's checksum
key is already in the keyring, it checks the signature of the sum list (a bad
signature stops it); otherwise it says that the list came over HTTPS without a
signature check. It never imports keys. `--releases-json FILE`,
`--sha256sums FILE` and `--version-file FILE` use local files instead (for
tests).

Then:

1. Push to `kernel-build` (or run the workflow by hand), check that every
   patch applied (the build stops if one does not), that the config
   check passed and that the diffconfig changed only as expected.
2. Run the image tests with the new kernel (`os-image/test-qemu.sh --gateway
   --tls`, a libkrun boot).
3. Pin the run (`bump-kernel.sh --pin RUN`, above), then make its release
   and pin that (`bump-kernel.sh --pin-release`, above).

`build-image.sh` runs `bump-kernel.sh --age` (offline) on each build with our
kernel: a note when the release in `VERSION` is more than 30 days old, and a
warning when `PINNED` and `VERSION` name different releases. It never stops
the build.
