# Device cost model

Goal: show in the browser how fast a real device (Raspberry Pi 5, Jetson, a phone chip) would run a model,
within ±5%, without keeping the device. The plan:

1. **Measure the work per token** (this page): multiply-adds, bytes, and instructions, per phase.
2. Describe a device: cores, clock, instructions per cycle for our kernels, memory bandwidth.
3. Predict this Mac's (M3) own speed from 1 and 2 and compare with the real one.
4. Do the same for the 2017 Intel MacBook Pro (x86, AVX2).
5. Calibrate on a real small device.
6. Show the simulated device's speed in the browser.

## Step 1: work per token

Two kinds of numbers, both independent of the machine:

- **Work from the model's shape** (`src/work.rs`, `pass_work`): for each phase of a forward pass, the
  multiply-adds, the bytes of weights read, the bytes of attention cache read and written, and a rough
  count of the other float operations. Exact for the matrix products; the cache bytes count each token
  reading its key/value heads at every earlier position.
- **Instructions per phase**, counted by kwemu: there the arm64 counter (CNTVCT_EL0) counts retired guest
  instructions, and the profiler reads it at every phase boundary.

Run it with `--profile`:

```bash
# on the Mac (time per phase, the work, GB/s and GMAC/s achieved)
cargo run --release --no-default-features -p airt-engine --example infer -- MODEL.gguf "prompt" 64 --profile --threads=1
# under kwemu (adds instructions per phase and per multiply-add)
RUSTFLAGS="-C linker=rust-lld -C link-self-contained=yes" cargo build --release \
  --target aarch64-unknown-linux-musl --no-default-features -p airt-engine --example infer
kwemu-harness --mem 2048 --file /m.gguf=MODEL.gguf --env AIRT_KERNEL=neon \
  target/aarch64-unknown-linux-musl/release/examples/infer /m.gguf "prompt" 8 --profile --threads=1
```

### Work per generated token (short context, about 30 positions)

| model | multiply-adds | weights read | cache read | multiply-adds per byte |
|---|---|---|---|---|
| SmolLM2-135M Q8_0 | 136 M | 136 MiB | 1.5 MiB | 0.94 |
| Qwen3-0.6B Q8_0 | 599 M | 604 MiB | 5.4 MiB | 0.94 |
| Llama 3.2 1B Q4_K_M | 1237 M | 763 MiB | 1.6 MiB | 1.54 |

The feed-forward layers take 55-63% of it, the output projection over the vocabulary 20-26%, and
attention itself 1-3% at this context length (it grows with the context: about 45, 224 and 64 KiB of
cache per earlier position).

### Instructions per multiply-add (kwemu, one thread)

| kernel / format | one token at a time | prompt in batches of 16 |
|---|---|---|
| neon, Q8_0 | 0.97-1.02 | 0.63-0.66 |
| neon, Q4_K | 1.00 | |
| neon, Q6_K (Llama's ffn down part and output) | 1.10-1.28 | |
| "scalar" Q8_0 (the compiler vectorizes it) | 1.04-1.10 | |
| attention (float) | 2.5-3.1 | |

Per generated token: SmolLM2 142 M instructions, Qwen3 595 M, Llama 3.2 1B 1352 M (neon).
A batch decodes each block of weights once for several inputs, hence the lower count for prompts.
kwemu does not run `sdot`, so the dotprod kernel's count is not measured yet.

### This Mac, native (M3: 4 performance + 4 efficiency cores, 16 GiB)

Generation, tokens/s (and the bytes and multiply-adds achieved per second):

| model | neon, 1 thread | dotprod, 1 thread | neon, 4 threads | dotprod, 4 threads |
|---|---|---|---|---|
| SmolLM2-135M Q8_0 | 195 (28 GB/s) | 254 (37 GB/s) | 371 (54 GB/s) | 377 (55 GB/s) |
| Qwen3-0.6B Q8_0 | 47 (30 GB/s) | 61 (39 GB/s) | 92 (60 GB/s) | 93 (60 GB/s) |
| Llama 3.2 1B Q4_K_M | 16 (13 GB/s) | 23 (18 GB/s) | 57 (46 GB/s) | 75 (60 GB/s) |

What it shows, for step 2:

- **One thread is limited by computing:** dotprod is 30-43% faster than neon, and the neon kernel retires
  about 27 G instructions/s (1 instruction per multiply-add at 27 GMAC/s), about 6.6 per cycle at 4 GHz.
- **Four threads are limited by memory** for Q8_0: both kernels reach the same 55-60 GB/s, so the kernel
  no longer matters. Q4_K reads fewer bytes per multiply-add (1.54 per byte), so neon is still limited by
  computing there and dotprod reaches the memory limit.
- So a device needs at least two numbers per kernel: instructions per second per core (for our
  instruction mix), and memory bandwidth for the threads together. Time per phase is about the larger
  of the two times; step 3 checks that on this Mac.
