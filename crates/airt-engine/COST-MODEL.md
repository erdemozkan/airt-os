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

## Step 2: a device in a few numbers, and its predicted speed

`src/device.rs` describes a device with: cores the threads can use, clock, instructions per cycle in our
matrix kernels and in float code, memory bandwidth (all cores, and one core alone), and the cost of handing
work to the threads. For each phase of a pass:

- **compute time** = instructions / (instructions per cycle x clock x cores in use), with instructions =
  multiply-adds x the kernel's instructions per multiply-add for that weight format (step 1's table), plus
  attention (3 per multiply-add) and the element-wise steps;
- **memory time** = bytes / bandwidth of the cores in use;
- the phase takes the longer of the two, plus one hand-off per parallel region on more than one thread.
  Norms and rotary positions run on one thread, as the engine does.

```bash
cargo run --release --no-default-features -p airt-engine --example predict -- MODEL.gguf            # every preset
cargo run --release --no-default-features -p airt-engine --example predict -- MODEL.gguf --device=pi5 --detail
```

Presets: `m3` (two of its numbers come from step 1's measurements), and `i7-7567u`, `pi5`, `orin-nano`
(from their specifications, to be calibrated). First predictions, generation tokens/s (all cores):

| model | m3 predicted | m3 measured | i7-7567u | pi5 | orin-nano |
|---|---|---|---|---|---|
| SmolLM2-135M Q8_0 | 335 | 377 | 144 | 62 | 185 |
| Qwen3-0.6B Q8_0 | 84 | 93 | 36 | 15 | 50 |
| Llama 3.2 1B Q4_K_M | 71 | 75 | 29 | 12 | 33 |

The M3 is 5-11% low before any fitting, and prompts are off by up to 29%: step 3 fits and checks the
model on this Mac's twelve measured runs. Still estimates: the dotprod and AVX2 kernels' instructions per
multiply-add (kwemu cannot run `sdot`; AVX2 needs an x86 measurement), and every number of the other
presets. The 2017 MacBook Pro measured 27 tok/s for SmolLM2 inside UTM with 4 virtual CPUs on its 2 cores,
far below the 144 predicted for the bare machine; step 4 measures it properly.

## Steps 3 and 4: fitting and checking on the M3 and the 2017 MacBook Pro

`examples/calibrate` predicts every measured run of a device (`calibration/measurements.txt`: whole runs,
and phase times that separate costs whole runs cannot, such as Q4_K's from Q6_K's in a Q4_K_M model),
fits the numbers a specification does not give, and checks the fit on a model it has not seen:

```bash
cargo run --release -p airt-engine --example calibrate -- --device=m3 --fit --holdout
```

The device model got two refinements on the way: hardware threads per core with the extra computing a
second one adds (`smt`, `smt_gain`), and per-format costs of the device's own kernel (`mac_cost` for Q8_0,
the 4/5-bit formats and Q6_K, plus a factor for the four-input kernels), since one "instructions per cycle"
number does not carry across formats: with kwemu's neon instruction counts and the M3's speed, the Q8_0
runs come out within 11% but Llama's formats 24-29% too fast.

| device | generation, fitted | a model left out of the fit, checked on it |
|---|---|---|
| m3 (dotprod; 6 runs, 10 phase times) | within 4.7% | 3.0% on average, worst 6.6% |
| i7-7567u (avx2; 9 runs, 45 phase times) | within 5.7%, 2.6% on average | SmolLM2 and Qwen3 within 6% |

(The i7 was measured again after the subnormal-scale fix below, in one sitting: the fit gives about
21 GB/s for the threads together and for one thread, 12% of a core from a second hardware thread, and
Q6_K now about as costly as Q4_K, as the kernel benchmark showed. Its total memory bandwidth is held
under the specified peak, `peak_gbs`, which the data alone did not bound.)

Leaving Llama out is not a full test on either machine: only Llama has Q4_K and Q6_K weights, so their
costs cannot come from the other models. Short prompts (about 20 tokens) are predicted less well (up to
30% off) and also vary most between repeated runs.

The MacBook Pro (i7-7567U, 2 cores, 4 threads, AVX2, LPDDR3-2133; macOS 13.7.8 native, on AC power, no VM
running, no thermal limit) was measured in three sittings. Its owner's apps stayed open (load average
3-5), which moved the Q8_0 models by up to a third between sittings (Qwen3 on 2 threads: 21.7, 30.5 and
21.1 tok/s) while Llama stayed within 1%; the calibration uses the fastest sitting, since background load
only ever slows a run. Generation tokens/s there, with this change's AVX2 code:

| model | 1 thread | 2 threads | 4 threads (hyper-threads) |
|---|---|---|---|
| SmolLM2-135M Q8_0 | 68.7 | 128.0 | 131.9 |
| Qwen3-0.6B Q8_0 | 16.9 | 30.5 | 34.8 |
| Llama 3.2 1B Q4_K_M | 5.6 (was 4.8); 9.0 with the subnormal fix below | 10.6 (was 9.4); 17.5 with the fix | 14.7 (was 13.0); 19.7 with the fix |

What it showed about the machine and the engine:

- **Memory per thread, not instructions, limits the Q8_0 models:** one thread reads about 11 GB/s, the
  whole chip about 24 GB/s (of the 34 its memory could give), and a core's second hardware thread adds
  25% of a core. In generation the plain scalar code is about as fast as AVX2 on Q8_0, as it is when both
  wait on memory.
- **The k-quant AVX2 kernels summed each block of 32 products across the vector before scaling it.** They
  now apply the sub-block scale inside the vector and sum four blocks across together (`simd/mod.rs`,
  `avx2::k4_fast`, `avx2::q6_k_fast`): the same integers and the same float operations in the same order,
  so the same results to the bit (`avx2_fast_k_quants_match_the_shared_code_to_the_bit`), and Llama
  generates 13-17% faster, with the same tokens.
- **Q6_K was slow because of subnormal block scales, not the kernel:** in cache, Q6_K reached 11.5 G
  multiply-adds/s per thread (1.4 times Q8_0's cost, the M3's ratio), but in the model 3.9. Nearly
  every Q6_K block scale of Llama 3.2 1B (its output projection, `ffn_down`, `attn_v`) is a subnormal
  f16, and `quant::f16_scale` converted it by multiplying a subnormal f32 by 2^112, which on Intel
  takes a microcode assist of over a hundred cycles, once per 256 values (`examples/kbench
  --tiny-scales` shows it: 0.75 G multiply-adds/s for Q8_0 with such scales, 3.9 for Q6_K). It now
  computes a subnormal scale as its integer fraction times 2^-24, with the same results to the bit.
  Llama on the i7: 5.3 to 8.4 tok/s on one thread (+58%), 10.0 to 14.9 on two (+49%); the M3 is
  unchanged (its cores do not slow down on subnormals).
  That first fix (`fraction as f32 * 2^-24`) halved generation under kwemu (SmolLM2 Q8_0, airtd: 7.3-7.4
  to 3.4-3.5 tok/s): the compiler folds the multiplication into a fixed-point conversion, `ucvtf s, w,
  #24`, which kwemu's JIT does not translate (it compiles only the integer form), so the hot loop
  called the interpreter once per block. The conversion now has no float arithmetic at all: a normal
  f16's bits are moved and rebiased, a subnormal one is `(fraction as f32).to_bits() - (24 << 23)` (an
  exact integer-to-float conversion, then 24 off the exponent field), chosen with integer selects;
  kwemu is back to 7.5-7.7 tok/s, the M3's kbench and tokens are unchanged. A leading-zero count would
  also work as a scalar, but the compiler vectorizes the two scales of a Q4_K block and kwemu's JIT
  does not compile the vector `clz`. A software prefetch eight super-blocks ahead
  in the AVX2 Q6_K kernel adds about 19% for Q6_K weights streamed from memory.
- **A bug the AVX2 unit tests found (they had never run on an AVX2 machine before):** the Q8_0 kernel
  negated weights for its unsigned-by-signed products, and a weight of -128 has no negation in a byte.
  llama.cpp never writes -128 in Q8_0, so models were not affected; the kernel now negates the input
  instead (never -128), with the same results for every other value.

## Step 6: the simulated device's speed in the browser

airtd runs under kwemu at about 8 tokens/s, slower than any of the devices, so nothing is slowed down:
airtd **reports** what a chosen device would have needed for the forward passes that really ran. With a
device set, every pass of the daemon (`crates/airtd/src/llm.rs`, `forward_batch`: prompt batches up to each
cache block's end, reused blocks skipped, each generated token, the pass that stores the end-of-reply
token) adds `device::pass_seconds` for the same position, tokens and logits; `ChatDone` then carries `sim`,
the prompt and generation parts split as its measured `prefill_ms` and `generate_ms`. The prediction
depends only on the passes, so a chat with the same tokens gives the same numbers on any host.

Picking a device: `airt-cli device [NAME|none]` (the `device` request, at run time), `AIRT_DEVICE=NAME` for
airtd (or `airt.device=NAME` on the AIRT-OS kernel command line), `AIRT_DEVICE_THREADS=N` (default: all of
the device's cores, unrelated to airtd's own threads). The browser pages (unkernel `runner/`) have a
device select: the terminal passes it to the image as `AIRT_DEVICE` (`?device=pi5`; a change reboots),
the chat page sets it live and shows both speeds under each reply. airt-cli prints, after a chat:

```
[on pi5 (Raspberry Pi 5, 4 threads; estimate, not calibrated): prompt in 89 ms, 7 generated in 125 ms (56.0 tok/s)]
```

What it does not cover: only forward passes, not tokenizing, sampling, grammar masks or the cache
bookkeeping between passes; `m3` and `i7-7567u` are calibrated, `pi5` and `orin-nano` are estimates from
their specifications until step 5. The tokens/s divides the generated tokens by all generation passes,
including the one that stores the end-of-reply token, as the measured `tokens_per_second` does
(`examples/predict` counts one pass per token, all with logits).

Validation (SmolLM2-135M Q8_0, the "capital of France" chat, 37 prompt tokens, 7 generated, `pi5`): native
on the M3 (neon or dotprod, 4 threads) and under kwemu (1 thread) give the same `sim`, prompt 88.696 ms and
generation 124.896 ms; `examples/predict --prompt=37 --pos=37` gives the same prompt speed (417.2 tok/s).
On the M3 itself (`AIRT_DEVICE=m3`, 4 threads, dotprod, 96 generated tokens, three runs after a warm-up,
load average about 3):

| model | generation measured | simulated | difference | prompt measured | simulated | difference |
|---|---|---|---|---|---|---|
| SmolLM2-135M Q8_0 | 343-345 tok/s | 375.1 | +9% | 1379-1429 tok/s | 1640 | +15-19% |
| Qwen3-0.6B Q8_0 | 84.4-86.8 | 86.8 | 0 to +3% | 387-402 | 408 | +2-5% |
| Llama 3.2 1B Q4_K_M | 68.6-70.1 | 73.0 | +4-6% | 168-183 | 205 | +12-21% |

SmolLM2's 9% is this sitting, not airtd: `examples/infer` ran it at 332-335 tok/s at the same time,
against 383 in the calibration's sitting (`calibration/measurements.txt`).
