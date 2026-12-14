#!/usr/bin/env bash
# Compare the VMs AIRT-OS runs in on this Mac: the same arm64 image and disks
# under QEMU (run-qemu.sh --direct, HVF) and under libkrun (run-libkrun.sh,
# Alpine's kernel and libkrunfw's), N rounds, the order rotated each round.
# qemu-airt and krun-airt boot the image with our own kernel (os-image/kernel,
# the default build) the same ways.
#
#   ./os-image/bench-vm.sh [options]
#
#   --image IMG          the Alpine-kernel image for qemu, krun-alpine and
#                        krun-krunfw (default dist/airt-os-arm64-alpinek.img:
#                        AIRT_MODELS=none AIRT_KERNEL=alpine build-image.sh;
#                        the models come on a disk)
#   --rounds N           rounds (default 3; fewer makes the run unofficial)
#   --vms LIST           of qemu,krun-alpine,krun-krunfw,qemu-airt,krun-airt
#                        (default qemu,krun-alpine,krun-krunfw)
#   --airt-image IMG     the image for qemu-airt and krun-airt (default
#                        dist/airt-os-arm64.img: AIRT_MODELS=none
#                        build-image.sh, our kernel)
#   --airt-kernel FILE   for krun-airt: the raw Image-airt of that kernel build
#                        (default $AIRT_KERNEL_IMAGE; without it run-libkrun.sh
#                        takes dist/kernel/arm64/Image-airt when the image's
#                        vmlinuz is from that build, else the image's vmlinuz)
#   --model NAME=GGUF    a model (repeatable); default SmolLM2-135M Q8_0 and
#                        Qwen3-0.6B Q8_0 from dist/cache/models. Each gets a
#                        models disk of its own, and each VM boots once per
#                        model per round
#   --max-tokens N       tokens per chat (default 128); --chats N measured
#                        chats per boot after one warm-up (default 2)
#   --mem MiB --cpus N   guest size (default 2048, 4)
#   --port P             first host port (each boot takes the next one)
#   --work DIR           disks and logs (default dist/bench-vm)
#   --out FILE           raw results, one JSON line per boot
#   --wait-quiet S       wait up to S seconds for the quiet gate each round
#                        (default 0: check once)
#
# Per boot: launch -> "[init] airtd ready" on the console (also from the VM
# process's start, which leaves out the scripts' own work such as taking the
# kernel out of the image), the model's load time as airtd reports it, chat
# speed through the gateway from the Mac (streamed, temperature 0, a fixed
# prompt; first to last token, median of the measured chats) and the peak RSS
# of the VM process (libkrun's network helper, a second small QEMU process,
# is reported apart). Every round is gated on
# crates/airt-engine/calibration/quiet.py: a round whose gate fails still
# runs and is marked unofficial; with record.py there the run gets a record
# (OUT.records/) saying whether it is official and why not.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
case "${1:-}" in -h|--help) sed -n '2,46p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
exec python3 -I -B "$ROOT_DIR/os-image/libkrun/bench-vm.py" "$@"
