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
  attention (first 3 per multiply-add; now fitted per device, see the last section) and the element-wise steps;
- **memory time** = bytes / bandwidth of the cores in use;
- the phase takes the longer of the two, plus one hand-off per parallel region on more than one thread.
  Norms and rotary positions run on one thread, as the engine does.

```bash
cargo run --release --no-default-features -p airt-engine --example predict -- MODEL.gguf            # every preset
cargo run --release --no-default-features -p airt-engine --example predict -- MODEL.gguf --device=pi5 --detail
```

Presets (as first written; attention, the rotary positions and prompts were refitted later, see the last
section): `m3` (two of its numbers come from step 1's measurements), and `i7-7567u`, `pi5`, `orin-nano`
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
depends only on the passes, so a chat with the same tokens gives the same numbers on any host. A pass
shared by several requests (`Engine::forward_multi`) adds `device::multi_pass_seconds` (the weights for
all its tokens at once, attention per request, logits for the rows asked for) once to the daemon's total,
and the whole of it to each request in it, so with others running a request's `sim` depends on them.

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

That SmolLM2 gap was first put down to the sitting; measured, it was not (next section): airtd's own cache
reads made attention slower than the engine's, and the device model's attention had never been fitted.

## Attention, longer contexts and prompts (2026-12-01)

**airtd's cache reads.** In a chat, `infer` and airtd ran every phase equally fast except attention, which was
27-68% slower in airtd. Attention reads one cache slot per query head and position, for keys and again for
values, and airtd's store (`PoolKv`) looked each block up in the pool's map (`HashMap`, SipHash) on every
read: 8.7-9.4 ns a read against 0.95 ns in one contiguous buffer, 6.7-7.5 ns of it the map lookup. The store
now looks up each block's RAM slot once per pass (`PagedKvPool::ram_slot_of`; the blocks are pinned and the
store holds the pool for the whole pass, so none moves; a block that left RAM still panics). Attention, ms per
generated token (SmolLM2 / Qwen3 / Llama, 96-token chat, best of 6): airtd 0.669 / 2.085 / 1.397 before,
0.502 / 1.630 / 0.944 after, `infer` 0.444 / 1.615 / 0.830; the same replies. What is left (about 10% of
attention, 1-2% of a pass) is the cache being in 16-position blocks rather than one buffer: `infer` with such
blocks is as much slower.

**Measuring.** `calibration/sweep.py` runs `examples/infer --profile` at prompts of 16 to 601 tokens on 1, 2
and 4 threads (5 repetitions interleaved, the best kept) and writes the lines of `calibration/measurements.txt`;
`calibration/truth.py` runs airtd chats that simulate the machine they run on and compares `sim` with what was
measured. Both start a run only when the machine is quiet (`calibration/quiet.py`: 1-minute load at most 2.5, no
other process above 25% of a core). The M3 numbers below were measured that way on 2026-12-01 (10:48-12:07,
load 1.9-2.5 before each run); an hour earlier, with the owner's apps busy, four threads ran 8-20% slower and
those runs were discarded.

**Attention in the model.** On one thread attention costs more per multiply-add as the context grows (ns per
query head and position: SmolLM2 20 to 25, Llama 22 to 39, Qwen3 50 to 129 from 16 to 601 positions); a
constant, or a constant plus a per-position term, leaves 30-53% errors. On several threads it gains far less
than the threads: 1.6-2.6 times faster on 4 threads, 1.1-1.9 on 2. Measured as the keys and values each query
head reads, one thread streams 21-26 GB/s for all three models; four threads reach 59 GB/s for Llama (about the
memory's limit), 42 for SmolLM2 and 36 for Qwen3. The form that the 1-, 2- and 4-thread data support:

- `attn_mac_cost`: instructions per multiply-add (one thread, keys and values in the caches);
- `attn_cache_cost`: more per multiply-add of one token for each MB of cache the pass reads (the longer the
  context, the more of it comes from memory; a prompt batch reads each position once for all its tokens);
- the job split: one job per (token, query head), so the threads wait for the busiest (`jobs.div_ceil(T)`);
- `attn_thread_cost`: each thread's share takes this much longer per other thread working with it (they share
  the caches and the memory the keys and values come from).

The hand-off per parallel region fits to about 0.25 us, so `sync_us` stays 0. Fitted on the M3 with the matrix
costs and bandwidths of 2026-11-29 held (`calibrate --device=m3 --fit --only=attn_mac_cost,attn_cache_cost,
attn_thread_cost,rope_cost,batched Q8_0,batched Q4/Q5,batched Q6_K`): `attn_mac_cost` 2.351, `attn_cache_cost`
0.0524, `attn_thread_cost` 0.175, `attn_pos_cost` 0, `rope_cost` 6.51 (was 16), `batched` [0.616, 0.498,
0.634] for Q8_0, Q4/Q5 and Q6_K (was 0.530 for all: the k-quant kernels decode more per weight, so four inputs
save more). Error of whole runs, predicted against measured generation, by prompt length:

| model | threads | 16 | 46 | 106 | 226 | 406 | 601 |
|---|---|---|---|---|---|---|---|
| SmolLM2 | 1 | +10.9% | +11.6% | +8.8% | +7.0% | +2.5% | -4.3% |
| SmolLM2 | 2 | +5.2% | +6.3% | +6.3% | +7.9% | +5.8% | -0.6% |
| SmolLM2 | 4 | -0.7% | -0.1% | +1.4% | +0.9% | -0.9% | -6.2% |
| Qwen3 | 1 | +5.3% | +4.2% | +3.2% | -2.3% | -8.1% | -10.7% |
| Qwen3 | 2 | -2.3% | -1.8% | -1.3% | +3.2% | +12.4% | +5.3% |
| Qwen3 | 4 | -4.9% | -3.5% | -2.8% | -5.8% | -2.0% | -8.9% |
| Llama | 1 | +3.7% | +4.3% | +3.5% | +3.7% | +3.9% | +5.4% |
| Llama | 2 | +6.0% | +6.0% | +5.9% | +6.7% | +9.3% | +16.2% |
| Llama | 4 | -2.6% | -3.0% | -3.2% | -1.7% | +9.3% | +15.1% |

Prompts (same runs): within ±13% everywhere; Qwen3 and Llama on one thread 4-13% too slow, SmolLM2 on four
threads 6-13% too fast below 226 tokens. The attention phase alone is within about ±20% at up to 226 positions,
but off by up to -41% (Qwen3, 4 threads, short contexts) and -39% (Llama, 4 threads, 601 positions): which
model's attention scales how is not fully captured by these terms. The rotary phase (1-2% of a pass) is off
by -45% to +51%: it mixes the rotary positions and Qwen3's query/key norms. The 6 runs of 2026-11-29 fit
within 3.4% (generation).

**Checked against airtd** (`calibration/truth.py`, AIRT_DEVICE=m3, 4 threads, dotprod, rounds where the gate
held): the 96-token chat, 9 rounds, simulated against the best and the median measured generation: SmolLM2
+2.4% / +3.9%, Qwen3 -3.0% / -2.1%, Llama -2.7% / +2.4%. The 448-token chat, 4 rounds: SmolLM2 +3.2%, Qwen3
-4.7%, Llama +9.6% / +10.9% (Llama's attention at long contexts, as in the table). Prompts in those chats (about
40 tokens): SmolLM2 +18%, Qwen3 +2%, Llama +7%.

**The i7-7567U (2017 MacBook Pro), 2026-12-01.** `dist/share/truth-mac/truth.sh` ran the same sweep there (avx2,
1, 2 and 4 threads, 3 repetitions; AC power, no thermal limit, load 2-5 with no gate; the repetitions differ by
a median of 1.4% for prompts, 2.1% for generation, 3.8% for the attention phase) and the airtd chats and prompts
with the bundle's `sim`. Each `infer` run maps the model anew and its first pass page-faults the weights in (4
KiB pages), so its prompts of 16 and 46 tokens are 17-43% slower than the model; airtd, which keeps the model,
does not show this (its 22-token prompts fit like the longer ones). Attention there: one thread reads 10-12
GB/s of keys and values; two threads (two cores) are 1.4-2.7 times as fast, more than two at long contexts (each
core has its own L2); four threads (both cores' second hardware threads) add only 5-25%, which `smt_gain`
already says. Fitted with the matrices, memory and hand-off of 2026-11-29 held (a joint fit was better on the
new runs but worse on the old ones, and moved `core_gbs` from 20.5 to 9.2): `attn_mac_cost` 2.042,
`attn_pos_cost` 189.8, `attn_cache_cost` 0.0339, `attn_thread_cost` 0 (the data wants none), `rope_cost`
12.84, `batched` [0.454, 0.576, 0.642]. Generation within 5% for 57 of 63 runs, 9.3% at worst (SmolLM2, 2
threads, 601 positions); the 9 runs of 2026-11-29 within 5.0%. Checked on the airtd lines the fit has not
seen (simulated against the best measured): 96-token chats SmolLM2 +2.5%, Qwen3 +3.4%, Llama +1.3%; 448-token
chats SmolLM2 +13.2%, Qwen3 +8.8%, Llama +3.7%; prompts of 22-232 tokens on 4 threads SmolLM2 +1.5 to +6.0%,
Qwen3 -5.8 to -11.6%, Llama -5.2 to -11.8%.

**The two machines side by side**, in time (instructions over `ipc_float` x clock):

| term | M3 | i7-7567U |
|---|---|---|
| attention per multiply-add | 0.145 ns | 0.209 ns |
| per query head and position | 0 | 19.5 ns (4 KiB pages: likely a TLB miss per position read; not measured) |
| per multiply-add and MB of cache read | 3.2 ps | 3.5 ps |
| per other thread on attention | +17.5% (4 cores share one L2) | 0 (each core has its own L2) |
| rotary, per operation | 0.40 ns | 1.32 ns |

The cache term is about the same time on both, though their caches differ; the thread term appears where cores
share their L2. A per-thread term that grows linearly is not defensible beyond the 4 threads it was fitted on
(on 6 threads it gave orin-nano's Qwen3 at 400 positions 17.5 tok/s instead of 37.6): contention for a shared
resource should stop at that resource's limit, which is the form to try when a device with more cores is
measured.

**Presets.** `m3`: calibrated as above. `i7-7567u`: calibrated as above. `pi5`, `orin-nano`: estimates. They
take the M3's kernel costs, attention per multiply-add, rotary and batched factors; attention's cache term is
the same time as on the two measured machines (3.4 ps per multiply-add and MB), and they have no thread term
(private L2 per core, as on the i7) and no per-position term (unknown; a 4 KiB-page system such as the Jetson's
Linux may pay one, as the i7 does).

**Prompts and the one-thread phases (milestone 3, 2026-12-01 evening).** From the prompt phase times of both
machines (756 lines), without new measurements:

- The norms/residuals/SwiGLU phase was off by +19 to +33% on the M3 and -20 to -53% on the i7, the same at
  every length: one cost per element-wise operation does not fit RMS norms (a few multiply-adds per value)
  and SwiGLU (an exponential per value) together. Now `norm_cost` (norms, residuals, a model's query/key
  norms) and `silu_cost` (per SwiGLU value): `norm_cost` fits to 2.20 on the M3 and 2.01 on the i7
  (instructions at `ipc_float`), `silu_cost` to 26.3 and 50.3. The phase is now within -6 to +8% on the M3.
- Qwen3's rotary phase was +26 to +59% on both machines: it holds the query/key norms, which were priced as
  sine and cosine work; priced as norms they fit (M3 within -7 to +5%).
- On the i7 with 4 threads (both hardware threads of each core) the one-thread phases take a third longer
  (`smt_serial_cost` 0.335): the pool's waiting workers share the core with the thread doing that work. The
  engine could avoid it (workers that wait without spinning on the sibling thread); not changed.
- The M3's compute-bound prompt matrices run 3.35-3.51 times faster on 4 threads than on 1, not 4: the same
  share of every region, so not a fixed hand-off per region (rejected) but a slower core when others are busy
  (`core_cost` 0.073 per other core: the clock with several cores busy, shared caches); attention's thread
  term falls from 0.175 to 0.078 with it. The last partial batch shows no effect (rejected).
- M3 whole runs: prompt error mean 6.3% -> 4.5%, worst 14.1% -> 13.5%; generation mean 4.9% -> 4.6%, worst
  16.2% -> 13.8%. M3 airtd chats (prompt of about 40 tokens, 4 threads): SmolLM2 +17.8% -> +11.4%, Qwen3
  +2.0% -> -3.9%, Llama +7.6% -> -2.1% against the best measured.
- The i7's first sweep timed each prompt with the model's first page faults (matrix time per token falls
  with the prompt's length: SmolLM2 3.3 ms at 16 tokens, 2.2 at 601), so its batched factors are fitted on
  slower prompts than airtd sees; its airtd prompts are now predicted 5-15% too slow. Its batched factors
  and `core_cost` wait for the second Pro run (`infer --warm` and airtd, 1, 2 and 4 threads).

**The i7's prompts without page faults (2026-12-01, `truth2.sh`).** `infer --warm` (one untimed pass first) and
a running airtd, prompts of 19-232 tokens on 1, 2 and 4 threads, every round behind a quiet gate. Short prompts
are no longer slower per token (SmolLM2 on one thread: 185.5 tok/s at 22 tokens; the cold sweep had 125.8 at
16). The first sweep's prompt values are kept out of the fit (their column is "-"; the raw values are in
`dist/calibration-raw/pro-2026-12-01/sweep.txt`). Refitted on the warm prompts: `batched` [0.392, 0.517, 0.570]
(was [0.454, 0.576, 0.642]); `core_cost` fits to 0 (the i7-7567U's turbo drops from 4.0 GHz on one core to
3.9 on two; the M3 loses more with four cores busy, 0.073). Warm prompt lines: mean error 11.4% -> 3.9%, worst
19.2% -> 11.0%. airtd's prompts (not fitted; new `sim` from replaying the same requests): within 5% for 25 of
36 (model, threads, length) points against the best measured; the rest are Llama's 19-token prompts (-5 to
-9%) and SmolLM2 on 2 and 4 threads (+7 to +12%, as SmolLM2 on the M3's 4 threads: the smallest matrices on
several threads, still open).

**Tried and not taken: attention memory with a ceiling (2026-12-01).** Attention's reads of the cached keys
and values counted once per pass (a batch's tokens read the same positions) at a per-thread rate up to a
ceiling, instead of the linear thread term. Fitted on both machines' attention phase lines: per-thread
21.9 GB/s and ceiling 38.1 on the M3 (its memory: 61.8), 11.5 and 22.6 on the i7 (its memory: 21.0). On the
M3 it fits prompt attention better (rms 14.3% -> 9.5%) but generation attention worse (17.4% -> 21.3%, worst
42% -> 62%); on the i7 the two forms are within noise (20.2% / 9.4% against 19.7% / 9.0%). Not a clear gain
on both, so the model keeps `attn_thread_cost`; its linear growth is still not to be trusted beyond 4 threads.


**Long generations on the i7: the attention cache term per position read (2026-12-01).** With airtd within
1-2% of the engine (truth4), the model was +4.0% (SmolLM2), +3.8% (Qwen3) and +1.1% (Llama) too fast on the
warm 448-token engine generations (infer --profile --warm, 2 threads, now in measurements.txt). Per phase,
measured minus predicted per token: attention is the largest part on every model (SmolLM2 0.42 ms, more than
its whole gap; Llama 0.48 ms; Qwen3 1.2 ms). Within attention it is the cache read, not the multiply-adds or
the per-position softmax: the 64-wide-head models (SmolLM2, Llama) were too cheap at long contexts and the
128-wide one (Qwen3) too dear, which a cost per multiply-add per MB of cache cannot give and a cost per (query
head, position read) per MB can (a missed read waits per access, whatever the head's width). The i7 refit with
the per-position form (`attn_cache_pos_cost` 7.97, `attn_cache_cost` fits to 0, `attn_mac_cost` 2.30,
`attn_pos_cost` 130.8): generation within 5% for 61 of 66 runs (was 59), mean 2.5% (2.7%), worst 7.1% (8.9%);
the 448-token generations +2.9% / +4.4% / +0.4%. Qwen3's remainder is not attention: its memory-bound matrices
are 2-4% slower in the long runs than in the short-context phase lines, and the cache write +0.15 ms per token
(likely the first touch of new cache pages); the model has no term for either. On the M3 the same form does
not fit better (both terms: mean 4.5% -> 4.4%, worst 13.7% -> 15.2%, 38 of 60 within 5% instead of 39; its
long Llama runs improve, +13.7% -> +10.9% on 4 threads at 601 positions, but SmolLM2 at 601 positions goes
-5.5% -> -10.2%), so the M3 keeps the per multiply-add form (`attn_cache_pos_cost` 0) and its long Llama
miss stays open.

**Tried and not taken: a cost per input value moved to the other cores (2026-12-01).** The i7's multi-thread
matrix excess in the chats fitted a cost per input value per other core per parallel region (about 2.7 ns).
regionbench (truth4 on the MacBook Pro: one Q8_0 region, 576-6144 rows x 576-3072 columns, 1 and 16 inputs,
1-4 threads) measures it directly: case (a) rewrites the inputs on the calling thread before every call, as
the forward pass does, and case (b) reuses them; neither times the quantizing. Their difference is 0.01-0.1 ns
per input value per other core (median 0.05 on 2 threads, from the medians; 0.01 from the minimums), 30 to
300 times less than the chats' fit, and within noise of zero for the large shapes. At that size the term
would add about 0.1% to a SmolLM2 prompt on 2 threads, nothing next to its +7 to +12% misses or the
acceptance points. What the bench does show on 2 threads: every shape runs 2-6% slower than half the one-thread
time (larger shares for the narrower matrices), in proportion to the work rather than to the inputs (576 and
6144 rows at 3072 columns and 16 inputs: 28 and 216 us), plus well under 1 us per region; on 3 and 4 threads
(hyperthreads) the large shapes gain up to 15%. So the excess is a rate loss on the second core, not a
transfer of the inputs; the i7's prompt fit already sets `core_cost` to 0, and the SmolLM2 multi-thread prompt
misses stay open. Note the bench's cost per region (well under 1 us) is far below the fitted `sync_us` 5.8: in
the bench the workers spin between back-to-back regions, in the forward pass one-thread work separates them.

**Qwen3's long chat on the i7 (+7.5% at 448 tokens): where it goes (2026-12-01, open).** From truth4's airtd
profiles (one daemon per model, the 96-token chats then the 448-token chats in one sitting): the miss is +2.8%
already at 96 tokens; from 96 to 448 tokens the measured time per token grows 8.1 ms, the model's 6.4 ms.
Of the 1.7 ms more: attention about 1.0 ms; time outside the phases about 0.45 ms (airtd evicting older
sessions' cache blocks to the swap file once its 64 RAM blocks are full, from the 8th session on: 190
evictions, and the outside time goes from 0.1 to 0.5 ms per token at 96 tokens and to 1.0 at 448); the
matrices about 0.3 ms (+0.8%, inside the ±1% spread between rounds); the cache write +0.02 ms (airtd reuses its
slots, so first touch of new pages does not apply). Elapsed time is not supported: the matrices, which on the
i7 are compute-bound and would show a clock drop first, do not drift over ten back-to-back 96-token rounds,
are within 1% between the 96- and 448-token chats, and Llama's 30 s chats (right after Qwen3's) show +0.4%;
the sweep's sub-second runs show the same 1-2% matrix rise at 406-601 positions. But the engine's attention in
the long runs is above the short sweep runs at the same positions (+7.0% Qwen3, +3.5% SmolLM2, +1.5% Llama,
averaged over the same positions; the model matches the short runs), and the two come from different days,
so these files cannot say whether that is elapsed time, the cache being written token by token, or the day.
truth5.sh (dist/share/truth-mac5) times the same generation with the position fixed (`infer --fixed-pos`,
elapsed time only), at a fixed long position, and in 32-token runs, all in one sitting with per-window phase
lines (`infer --window=32`), plus airtd without evictions. No term is added until it is back.

**Attention against position and elapsed time on the i7 (truth5, 2026-12-01 night).** `infer --window=32`
gives attention per 32-token window in one sitting (dist/calibration-raw/pro-2026-12-01e). Elapsed time is
ruled out: with the position held (`--fixed-pos`, 15-27 s) attention and the matrices stay flat (Qwen3 at 44:
1.04-1.08 ms, Llama at 60: 0.91-0.92, SmolLM2 at 41: 0.36-0.38), and at a long position attention is the same
from the first window on (Qwen3 at 492: 19.1, Llama at 508: 8.8, SmolLM2 at 489: 5.2). It is position: the
time per position read grows with the context (summed over layers and heads: Qwen3 24 -> 42 us from 60 to 444
positions, SmolLM2 9.0 -> 10.5, Llama 15.6 -> 17.0). How the cache was built matters little: SmolLM2 and
Llama read the same per position in the 448-token run as with a prompt-built cache at the next position; for
Qwen3 the last window of the run is 5-10% above the prompt-built cache, within the spread of the windows.
The shape: the per-(query head) form over-prices Llama's growth (-6% at 60 to +12% at 444, fitted on these
lines alone), since Llama's four query heads per key/value head read the same slot and only the first misses.
Counting the term per (key/value head, position read) per MB gives every model's windows within about 5%
(fitted on these lines alone: rms 8.1%, the rest SmolLM2 below 100 positions, where the fixed `sync_us` of
5.8 us per region over-prices attention's short regions by up to 40%; regionbench measured well under 1 us).
The per multiply-add form fits as well on Qwen3 and Llama but leaves SmolLM2 6-8% under at long contexts;
the bytes-with-a-ceiling form was not re-tested (no code), as the per-kv-head form leaves no systematic
growth to explain. The i7 now uses the per-kv-head form (`attn_cache_pos_cost` 18.59, `attn_mac_cost` 1.984,
`attn_pos_cost` 208, `attn_cache_cost` 0), fitted to all lines: generation within 5% for 70 of 75 runs (69
before), mean 2.5%, worst 10.7% (7.1%: Qwen3 on 4 threads at 601 positions, the mixed-day sweep, -7.1% ->
-10.7%; Qwen3 on one thread at 601 goes -2.4% -> -6.4%). Acceptance chats, sim against the best measured:
448 tokens SmolLM2 +4.5% / +4.1%, Qwen3 +6.0% / +5.4%, Llama +1.9% / +1.6% (truth4's daemons, which evicted /
truth5's, which did not); 96 tokens -1.0%, +2.7%, +0.4% (truth4) and -0.8%, +3.3%, +0.4% (truth5).

**Evictions do not explain the acceptance miss.** truth5's daemons had room for every block (0 evictions)
and gave the same 448-token speeds as truth4's (SmolLM2 86.98 / 86.65, Qwen3 21.64 / 21.50, Llama 15.66 /
15.61 tok/s at best). The earlier estimate (0.45 ms per token for Qwen3) counted only the time outside the
phases: without evictions that time stays at 0.12 ms, but the cache write rises from 0.42 to 0.64 ms per
token (new blocks are fresh memory, first touched there, where truth4's recycled evicted ones). Net, evicting
cost about 0.3 ms per token (0.7%). What is left of Qwen3's +5.4% at 448 tokens is in the phases: airtd's
attention (9.6-9.7 ms per token) is about 7% above the engine's in the same chat, and the matrices 1% above.
For the M3 (Llama +7.6% to +13.7% too fast at 406-601 positions on 2 and 4 threads, the per multiply-add
form): `calibration/longrun.py` runs the same L/T/P/S set there (Llama on 2 and 4 threads, 2 rounds;
SmolLM2 and Qwen3 on 4 threads; about 15 minutes, quiet gate per run). Not run yet: the Mac was not quiet.

**M3 long contexts (calibration/longrun.py, 2026-12-02).** Elapsed time is ruled out here too: with the
position held, attention stays flat (Llama 4 threads at 61: 0.26-0.28 ms; SmolLM2 0.13-0.14; Qwen3
0.56-0.58). Against position the three models disagree. SmolLM2's time per position read stays flat (3.3-3.5
us from 58 to 442 positions); Qwen3's rises from 12 to 22 us, most of it between 200 and 360 positions; Llama's
doubles between about 110 and 200 positions (5 to 9-10 us, on 4 threads) and then stays there, so Llama's
attention is 35-48% above the preset beyond 150 positions while SmolLM2 and Qwen3 are within about -15% to +15%.
No form fits all three: refitting the per multiply-add term, the per key/value head and position term, or both
leaves Llama's windows 37-44% under, and the run lines get no better (within 5%: 46 of 71 with the preset, 44-45
refitted). The morning sweep (same machine, same program) matched the preset for Llama up to 226 positions and
put the jump between 226 and 406, and today the prompt-built cache (P, S-long at 509) read slower than the
generated one (L) at about the same position, so where the jump falls depends on where the cache lands in
memory, not only on its size. A likely cause: in the engine's cache layout (and within airtd's 16-token
blocks) one layer's positions lie 64 KiB apart for Llama (16 layers x 4 KiB), a power of two, so they compete
for the same cache sets and the query heads that share a key/value head stop finding its rows; SmolLM2 (45 KiB)
and Qwen3 (224 KiB) do not have that stride. Not a cost term: the M3 preset stays as it was, and the fix to try
is the layout (layer-major blocks, or a padded slot stride), checked with the same windows.
The layout A/B (`infer --kv-layout`, 2026-12-02, dist/calibration-raw/m3-layout-ab-2026-12-02, a loud Mac but
an effect far above it) confirms it: with each layer's positions contiguous, Llama's time per position read
stays at 3.5-3.7 us from 61 to 461 positions on 4 threads (4.3 -> 10.7 us in today's layout) and Qwen3's at
12.2-13.3 us (12.7 -> 22.5); at 509 positions Llama's attention drops from 13.6 to 4.1 us per position on 4
threads and from 18.0 to 6.0 on 2; SmolLM2 and the matrix phases do not move. Padding the position stride by
128 bytes removes most of the jump (Llama 4.7 -> 5.7 us, Qwen3 flat at about 15) but costs more than
layer-major. So the cost model should not get a term for it; the cache layout should change.

**The cache is layer-major now (2026-12-02).** The engine's `VecKv` (and airt-wasm's store) keep each layer's
positions together, and airtd's blocks hold each layer's 16 positions together, with each RAM slot's block
starting at a different multiple of 128 bytes in its buffer (`AIRT_KV_COLOUR=0` turns that off). Same tokens
out as before for all three models (engine and airtd). On the M3, 448-token chats on 4 threads: airtd's
attention per position read 4.3 us for Llama (9.3 before; the engine's layer-major windows 4.2-4.4, flat),
13.6 for Qwen3 (17.4), 3.6 for SmolLM2 (unchanged); whole chats +9% (Llama) and +7% (Qwen3). Every preset's
attention terms were fitted on the old layout and are to be refitted (the i7 first, from the Pro).

**Refit for the layer-major cache (2026-12-02).** The position-major measurements stay in measurements.txt as
"#pm" lines, out of the fit. i7 (truth7, quiet): the same form refitted (`attn_mac_cost` 1.797, `attn_pos_cost`
230.5, `attn_cache_pos_cost` 21.04 per key/value head and position per MB): generation within 5% for 38 of 41
runs (37 with the old values), mean 2.4% (2.6%), worst 7.2% (7.2%); the acceptance chats (not in the fit) stay
within 3.2% (448 tokens: +0.5%, -0.3%, +0.5% for SmolLM2, Qwen3, Llama). On the i7 attention still grows per MB
of cache with layer-major, and the 1-thread runs are under-predicted (Llama -30% at 450 positions), not fitted
yet. airtd's attention is now within -8% to +4% of the engine's in the same chat (Qwen3 faster than the engine:
airtd's blocks are coloured, the engine's per-layer buffers are not). M3: with layer-major the time per position
read is flat for all three models, and it follows the keys and values read once per key/value head (Qwen3's
per-position time is 3.1x Llama's, the key/value numbers per position 3.5x), not the multiply-adds per query
head; one new term, `attn_kv_cost` (9.28 instructions per number read), with the thread term (0.092) and no
cache term fits every window of all three models within 5% (SmolLM2 within 10%). Fitted on loud runs (the best of
2-4 rounds), so its level is good to about 10-15%; calibration/longrun.py now measures the layer-major default
(and one position-major run per model) for a quiet check. airtd's 448-token chats on the M3, sim against
measured: Qwen3 -2.8% / -0.7% (4 / 2 threads; was -9.9% / -10.8%), Llama +4.7% / +0.9%, SmolLM2 +1.7% / +11.0%
(SmolLM2 on 2 threads is not attention). The Pi 5 and Jetson estimates now take the M3's attention (no growth per
MB); a device with a small last-level cache may still need such a term, as the i7 does.

**M3 attention checked on quiet runs (2026-12-02).** longrun.py behind the quiet gate, layer-major (25 of 36
runs; skipped: Llama 4 threads P and S, Llama 2 threads L round 2, Llama 4 threads T and L token round 2,
SmolLM2 L; two marked disturbed, loud after the run). The preset fitted on loud runs (`attn_kv_cost` 9.282,
`attn_thread_cost` 0.092) was off in level by more than 3% for two of the four groups: attention per window,
median predicted against measured, Qwen3 4 threads +7.7%, Llama 2 threads -4.7%, Llama 4 threads -1.4%,
SmolLM2 4 threads +1.4%. Refitted on the quiet runs (the rest held): `attn_kv_cost` 10.286, `attn_thread_cost`
0.035 (attention rms 6.4% -> 4.4%; Qwen3 +3.6%, Llama 2 threads +0.2%, Llama 4 threads -5.3%, SmolLM2 -2.6%;
Qwen3's 493-position runs stay 11-15% over). The Pi 5 and Jetson estimates copy the new `attn_kv_cost`.
calibrate m3 on everything in the fit: 28 -> 32 of 37 runs within 5%, mean 3.4% -> 3.3%, worst 10.4% -> 9.9%;
the i7 is unchanged. airtd's 448-token chats on the M3 (measured in m3-layout-build): SmolLM2 +2.8% / +9.3%
(4 / 2 threads), Qwen3 -1.8% / -2.3%, Llama +5.0% / +0.6%. Still missing: Llama on 4 threads at a fixed long
position (P, S-long), a second quiet 2-thread L run, and any 2-thread run of SmolLM2 or Qwen3 (the thread term
rests on Llama alone); Qwen3's whole runs are 3-6% slow in the model at every position, so that part is not
attention.

**SmolLM2 on the M3's 2 threads: a start cost per region (2026-12-02).** The airtd chats were 7-10% faster in the
model on 2 threads (4 threads within 3%). Quiet fixed-position runs put the gap in SmolLM2's small per-layer
matrices (0.3-1.8 MiB per region), not in the memory bandwidth of 2 cores: on 2 threads Qwen3's 6.4 MiB matrices
and SmolLM2's 28.7 MiB logits run at 65-68 GB/s. regionbench on the M3 (`--shapes`, Q8_0, Q4_K and Q6_K, weights
streamed from 256 MiB of copies, 1, 2 and 4 threads, behind the quiet gate) separates the two readings. A Q8_0
region takes a fixed amount more than its bytes at full bandwidth, the same at 0.34, 0.56, 0.9 and 1.8 MiB
(about 2.0 us on 2 threads, 0.8-1.7 on 4), although compute and memory time are about equal at every one of
those sizes; so it is a cost per region shared by the threads, not compute and memory failing to overlap (that
excess would grow with the region). Large regions reach 70-72 GB/s on 2 threads and 73-75 on 4. The model takes
`split_us` / threads per parallel region on 2 threads and more (`split_us` 4.0 on the M3, from regionbench) and
`mem_gbs` 64.0 (was 61.8; 66.2 fits the runs best but pushes the airtd chats up). calibrate m3: 36 -> 39 of 41
runs within 5%, mean 3.0% -> 2.8%; worst still 9.9% (SmolLM2 on one thread, 2026-12-01: one thread is 6-10% slow in
the model on every matrix, a compute-rate level, not this). M3 airtd 448-token chats, sim against the best quiet
round: SmolLM2 2 threads +9.7% -> +3.4% (and the new chats +7.0% -> +0.9%), 4 threads +2.8% -> +0.7% (+2.3% ->
+0.2%), Qwen3 -1.8% -> -0.3% / -2.3% -> -1.9%, Llama +5.0% -> +5.7% (4 threads, still outside) / +1.9% -> +1.1%.
The i7 keeps `split_us` 0 (its regionbench shows a 2-6% rate loss on 2 threads, not a fixed cost per region, and it
has `sync_us`), and so do the Pi 5 and Jetson estimates (their `sync_us` guesses stand for the per-region costs).

**The M3 Air under sustained load (2026-12-03).** Llama on 4 threads looked 5.7% too fast in the model against an airtd
chat of 2026-12-02 (65.2 tok/s); that chat ran in a back-to-back sequence. `calibration/heat.py` (one quiet gate and 60 s
of rest, then 5 runs of the 448-token chat back to back, phase times per 32-token window) shows the machine slowing
under seconds of continuous load, and the slowdown falls on the compute-bound work only. Llama 4 threads, against the
rested first run: matrices (Q4_K/Q6_K, compute-bound) +4.7% after 8 s of load, +6.9% at 16 s, +8.7% at 23 s, +10.6% at
31 s, attention and the norms and rotary phases by about the same, the memory-bound logits by 1-3%; not levelling off
within 38 s. Qwen3 4 threads: its memory-bound matrices +0-2% in 33 s, its attention +3-16%. Llama 2 threads: flat for
38 s, then about +3%. That is the pattern of a clock that drops with accumulated load on the fanless M3 Air, which slows
everything compute-bound by one factor; pmset reports no thermal level here, so it stays an inference without frequency
data. The preset describes the rested machine: the rested runs are within 5% (engine, first run of each block: Llama 4
threads -2.8%, Qwen3 4 threads -5.0%, Llama 2 threads -0.5%; airtd Llama 4 threads with a rest before every chat, sim
68.9 against 70.4 best / 69.2 median: -2.1% / -0.4%), so no term was added; the 65.2 of 2026-12-02 was a hot number.
Truth checks on the M3 must rest between chats: `truth.py --rest` (default 60 s, the rest heat.py used before each
block, after which the first run was back at the rested speed); the later back-to-back runs are in measurements.txt as
"#hot" lines, out of the fit.

**Qwen3 on the M3, rested (2026-12-03).** Rested engine runs (60 s of rest and the quiet gate before each) and rested airtd
chats (truth.py --rest 60) of the same day. Two findings. (1) Level: Qwen3's matrices are memory-bound and ran 5-8%
faster than the model at every position on 2 and 4 threads (gate+up 65-67 GB/s, logits about 68, against the model's
64.0); the airtd chats' matrices are the same as the engine's. (2) Attention on 4 threads: in the engine, Qwen3's
attention is 8-17% below the model, growing with position (+14% to +17% at 493 positions in both rested P runs; on 2
threads within -7% to +8%; Llama within 0 to +6%); but airtd's attention on 4 threads is 16-21% above the engine's for
Qwen3 (3.61 ms against 2.98-3.10 per token over the 448-token chat) and 12-18% for Llama (1.15-1.19 against 1.01-1.03),
in proportion to the keys and values read, while on 2 threads airtd's is no higher (Qwen3 5.37 against 5.58-5.89). So on
4 threads the model's attention matches airtd, not the engine, and stays as it is; the cause of airtd's extra attention
time on 4 threads is not identified (same kernel; the store differs: 16-position blocks in separate buffers against
one buffer per layer). `mem_gbs` is now 65.0, chosen against the rested airtd chats, which the simulated speed is
compared with: sim against the best rested chat SmolLM2 +1.2% / +1.8% (4 / 2 threads), Qwen3 +0.7% / -0.4%, Llama -1.7%
/ -1.1% (64.0: within -2.1% to +0.9%; 65.9, the fit to all engine lines: up to +2.6%; 66.3: up to +2.9%). calibrate m3:
51 of 54 runs within 5%, mean 2.8% -> 2.5%. Prompts (not fitted): Qwen3 -8.2% / -8.8%, Llama -2.1% / +9.8%.

**airtd's pool: superblocks, no colouring (2026-12-04).** airtd's cache blocks (16 tokens, still the unit of sharing,
copy-on-write, eviction and the swap file) now sit in superblocks of 16 blocks, each layer's part of all 16 one after
another, so a session's positions are contiguous per layer for up to 256 tokens. With 16-token blocks in separate
buffers, attention on the M3 at 4 threads took 16-21% longer than the engine's; the engine with the same block layout
reproduced it, and placing each layer's runs contiguously removed it. Block colouring (each superblock starting 128 bytes
further into its buffer) is now off by default (`AIRT_KV_COLOUR=1` turns it on): with superblocks it cost Qwen3 on 4
threads 0.25 ms per token in every superblock but the first (3.35-3.39 against 3.06-3.13 ms of attention), which is why a
daemon's second chat looked slower than its first. airtd now matches the engine: Qwen3 4 threads 3.06-3.21 ms of attention
per token against 3.60-3.79 for the old pool. Re-measured on the M3 with the preset unchanged (3 rested chats of 448 tokens
per model and thread count, no eviction): generation within 2.8% everywhere (sim against the best chat: SmolLM2 +2.8% /
+2.2% on 4 / 2 threads, Qwen3 -2.6% / +1.4%, Llama -1.9% / -0.6%), so no M3 term was refitted; the attention terms had been
fitted to engine runs, which airtd now follows. Prompts, reported and not fitted: SmolLM2 +7.1% / +3.6%, Qwen3 -8.7% /
-10.5%, Llama -5.5% / +1.6%. Not yet re-measured: the i7 with the new pool (its colouring gain was measured with 16-token
blocks).

**The i7 and a power-of-two distance between positions (2026-12-04, truth8-9).** On the i7 the superblock pool made
attention slower, not faster (truth8, 2 threads, ms per token, truth7's blocks / superblocks: Qwen3 8.03 / 9.23, Llama
4.60 / 4.95, SmolLM2 2.61 / 2.68; no other phase moved). The cause is the distance between one layer's positions: a slot
(a position's keys and values for one layer) is 8192 bytes for Qwen3 and 4096 for Llama, so every position of a head
falls on the same 8 (Qwen3) or 4 (Llama) of the i7's 64 L1 sets, which repeat every 4 KiB; truth7's colouring of each
16-position block had spread them. truth9 (engine and a separate attention-only benchmark, 2 threads) changed one address
property at a time: 64 or 128 bytes more between positions took Qwen3's attention from 9.8-10.0 to 8.1-8.3 ms per token
(benchmark 9.1-9.2 to 7.8), better than truth7's coloured blocks (8.8); 128 bytes more after every 16 positions did nearly
as well (8.4-8.5). Not the cause: 4 KiB aliasing between the attention's output stores and the value loads (outputs
placed at the values' address mod 4 KiB or 2 KiB away: 9.00 / 8.92 ms, no difference), L2 sets (4 KiB more between
positions, same low 12 bits: no change), the prefetcher's 2 KiB stride limit (SmolLM2's 1536 bytes made 2048, 2560 and 4096:
+1%, +2.5%, +4.5%, a gradual rise with no step past 2 KiB) and separate buffers (truth7's uncoloured blocks =
superblocks). Llama gains only 2-4% from the pad in the engine and the benchmark, less than airtd's 7% between truth7's
blocks and superblocks; the rest is not explained. The
engine's test stores `padded` and `blocks` were 0.7-1.9 ms per token slower than `layer` at the same addresses: they
divided by a run-time number on every slot read (now gone from `padded`). airtd's pool now puts `AIRT_KV_PAD` bytes
after each position's slot (default 128 on x86_64 when a slot is a multiple of 4 KiB, else none); the swap file and every
block copy stay without the pad. The M3 gets none: there the pad costs (gated runs, 32 of 72 done so far, engine attention
in ms per token without / with 128 bytes: Qwen3 4 threads 3.05-3.29 / 3.67-3.68, Llama 4 threads 1.02 / 1.51, Llama 2
threads 1.68 / 2.27; Qwen3 2 threads 5.63 / 5.62, no cost). Memory: 128 bytes per position and layer, +1.6% of
Qwen3's cache, +3.1% of Llama's.

**The pad on the i7, confirmed (2026-12-04, truth10, dist/calibration-raw/pro-2026-12-04j).** airtd 448-token chats, 2
threads, medians of 3 rounds, O (truth7's 16-position blocks) / N (superblocks) / P (superblocks with the default pad):
Qwen3 22.25 / 21.77 / 22.49 tok/s, attention 8.07 / 9.28 / 7.63 ms per token (P's stride 8320 = 8192 + 128); Llama 15.59 /
15.49 / 15.65 tok/s, attention 4.53 / 4.86 / 4.58 (stride 4224); SmolLM2 87.79 / 84.39 / 86.02 tok/s, attention 2.65 / 2.74
/ 2.75 (no pad, as intended). Confirmed: P's attention is at or below O's for Qwen3 and Llama (Llama within 1%), and
SmolLM2's P is unchanged from N. Acceptance with P, sim against the measured median: SmolLM2 +1.7% (96 tokens) and +3.8%
(448), Qwen3 +5.3% (+2.9% against the best round) and -0.4%, Llama +1.9% and +3.5%. The engine check (Qwen3 attention):
layer 9.108, padded without a pad 9.098, padded with 128 bytes 7.411, so padded and layer are equal now that padded no
longer divides. Not explained: SmolLM2's attention in N and P is still 3-4% above O's, and the example's super16 store
(11.012) is slower than airtd's N (9.28) at the same addresses; its 2-3 run-time divisions per read are the likely part
of that, not measured apart.

**airtd's pool when it is full: a new chat in place of the least recently used one (2026-12-04, M3).** With the default
64 RAM blocks a 448-token chat takes 31 blocks, so a daemon's third chat must evict. It used to start in the one free slot
each earlier chat leaves at the end of its superblocks, then continue in evicted slots: 2-4 jumps between blocks against
1, and Qwen3's attention (4 threads, gated and rested runs, ms per token) 3.55-3.67 for chats 3-5 against 3.46-3.54 for
chats 1-2 and 3.45-3.51 with 1024 blocks and no eviction (dist/calibration-raw/m3-airtd-chat3-2026-12-04). The pool now
places a block in the slot of the least recently used block, evicting it, when that slot is where the block belongs
(right after the chain's previous block, or else a superblock's first slot) and the turn needs more new blocks than are
free (airtd's `Llm::plan`), so it would evict anyway; it still evicts one block at a time, only the one plain LRU would
take next, never a pinned one. After: chats 3-5 lie exactly where chats 1-2 lay (1 jump each) with attention 3.43-3.50
against 3.43-3.52 for chats 1-2 in the same daemons (3 runs); Llama 1.050-1.054 against 1.053 for chat 1 (before
1.068-1.087); SmolLM2 0.961-0.964 against 0.978. The cost is the stray slots no longer used: 31 evictions per chat instead
of 29. Three sessions taking turns (9 turns of 32 tokens, each reloading its session): the same replies, 340 evictions
against 342 and 312 reloads as before, 0.72-0.73 s per turn against 0.79.

**M3 prompts: attention in a batch, tiles of four (2026-12-05).** Prompts were never fitted, and the model put Qwen3's
prompts 8-37% too slow, SmolLM2's long ones 14% too slow, Llama's on 4 threads 8% too slow (warm prompt passes, `infer
--profile --warm`, quiet; dist/calibration-raw/m3-prompt-2026-12-05). Phase by phase (`predict --prompt-detail` against the
prompt's phase times) the gap was the attention: the model charged a prompt pass's attention, like a generated token's,
per key and value number each token reads (`attn_kv_cost`), which put Qwen3's attention at 2.4 times the measured one,
SmolLM2's at 1.5, Llama's at 1.1-1.2. A generated token waits for its keys and values (read-bound); in a batch of 16 the
batch's later tokens find the same rows in the caches, and the measured prompt attention is a cost per multiply-add, the
same for all three models: on one thread 0.55-0.61 cycles per multiply-add (Qwen3, head size 128, 2 query heads per
key/value head; Llama 64 and 4; SmolLM2 64 and 3), which per key or value number is 1.1-2.3 cycles against generation's
2.6, so generation stays read-bound. The model now takes the larger of the read cost, with the keys and values counted
once per pass, and `attn_mac_floor` (2.28 instructions per multiply-add at `ipc_float`) times the multiply-adds; when the
multiply-adds bind, the attention thread term does not apply (measured: on 4 threads the batch's attention is 3.1-3.2
times faster than on one thread, what `core_cost` alone gives). A pass of one token is unchanged. Three smaller terms for
the prompt's matrices: the engine's batched kernels take the inputs in tiles of four (a last tile of 2 or 3 costs a whole
one, a last single input goes to the one-input kernel), which the model now counts; the four-input kernels lose less to
the other cores than the one-input ones (`batched_core_cost` 0.035 against `core_cost` 0.073, which also holds the cores'
sharing of the memory bandwidth in generation); and packing a batch's quantized inputs into tiles runs on the calling
thread before each matrix call (`tile_pack_cost` 24 instructions per input value), which shows in SmolLM2's small
matrices; with these the Q8_0 and Q4/Q5 `batched` factors are 0.505 and 0.445 (were 0.576 and 0.458). Prompt speed,
predicted against the best of 2 rounds (1 / 2 / 4 threads, short 42-61 tokens / long 490-509): before SmolLM2 +2.6 /
-14.0, -0.3 / -14.7, +3.3 / -14.2%, Qwen3 -8.1 / -34.4, -11.6 / -35.9, -12.7 / -37.3%, Llama -2.9 / -4.9, +1.4 / -1.1,
-7.7 / -7.8%; after SmolLM2 +4.1 / +5.5, -2.1 / +2.7, -3.2 / +1.7%, Qwen3 +2.7 / +0.8, -1.7 / -1.3, -4.2 / -2.4%, Llama
-4.7 / -3.5, +1.1 / +2.1, -5.1 / -1.9% (Llama 4 threads short -4.2% against the median round). Generation: calibrate m3 still
57 of 60 within 5%, the i7 38 of 41 (its own numbers unchanged; the tile counting applies to every device, and moves 32
instead of 28 of the i7's 45 prompt values within 5%). airtd's prompts (quiet rounds of truth.py, 2026-12-05, client time to
the first token, against the model over the same passes): Qwen3 within 4% everywhere (was -8 to -31%), Llama 4 threads
within 4% (was -3 to -9%), SmolLM2 within 6% except its 19-token prompts (+13%: 16-24 ms, where time outside the forward
passes counts); Llama on 2 threads stays 4-7% fast in the model, with its Q6_K `ffn down` on 2 threads 20-30% slower than
the 1- and 4-thread runs imply (3.0-3.3 ms per prompt token against 4.8 on one thread and 1.5 on four), not explained. The
older m3 prompt values (2026-11-29, the 2026-12-01 sweep) were timed without --warm and hold the weights' first touch
(Llama's 46-token prompt on 2 threads: 96.5-102 tok/s cold, 109-110 warm); they stay in measurements.txt as they were.

**The i7 with airtd's padded cache (2026-12-05, truth11, dist/calibration-raw/pro-2026-12-05k).** Engine runs in the
layout airtd uses on x86_64 (Qwen3 and Llama padded by 128 bytes per position, SmolLM2 not): the 448-token chat's
attention per 32-token window on 1, 2 and 4 threads, warm prompts of 41-508 tokens, and one airtd chat per model. The
Mac was busy around the first runs; three runs whose gate saw another process at 30% or more of a core, the one LOUD run
and windows with background spikes are out of the fit (measurements.txt says which). Attention by layout: the padded
windows start higher at short contexts and grow more slowly with position than the layer cache's (the same Qwen3 chat on
one day, truth10's engine check, 2 threads: 2.09 against 1.82 ms per token in the window from position 44, 11.0 against
14.6 in the one from 364). The model now knows the layout: `Device::kv_row_pad` (airtd sets it from its pool, calibrate
from a line's `pad=N`, predict from `--kv-pad=N`; every preset has 0), and the attention's cost per (query head,
position) and its cache cost per (key/value head, position, MB) each come in two: for rows that fall at fewer than 16
places modulo 4 KiB (the L1's span of sets: a stride that is a multiple of 4 KiB, one place; SmolLM2's 1536 bytes, 8)
and for rows spread wider (a slot padded by 128 bytes, 32 places). Only the i7 has the second pair different
(`attn_pos_cost_unaliased` 288.7 against 230.5, `attn_cache_pos_cost_unaliased` 14.09 against 21.04, fitted with the
rest held; the M3 and the estimates have no position terms, so nothing changes there). truth7's unpadded windows count
again, for the layer cache, and truth10's two runs were added. Padded windows, mean |error| before -> after: Qwen3 2
threads 18.6% -> 9.7% (-22.5..+40.9% -> -22.7..+18.5%), 4 threads 17.2% -> 13.6%, truth10's 18.3% -> 9.2%, Llama 2
threads 4.6% -> 3.2%, 4 threads 14.8% -> 10.5%, 1 thread 8.4% -> 12.9% (now +0.7..+16.5%); the layer-cache windows and
SmolLM2's do not move. Still out: the first windows of padded Qwen3 (-18% to -27%) while Llama on one thread wants the
opposite, so the data do not support more terms. airtd's 448-token chats (2 threads): total within 3% (SmolLM2 -1.3%,
Qwen3 -2.9%, Llama -0.7%), attention share now close (Qwen3 model 7.84 against 7.48 ms per token, +5%, was +21%; Llama
-1%, SmolLM2 -8%). Prompts: the tile counting with the i7's own batched_core_cost (0.043: the batched AVX2 kernels on
both cores lose some clock, where the one-input kernels' core_cost fits to 0) and tile_pack_cost (19.9, near the M3's
24) and the batched factors refitted (Q8_0 0.392 -> 0.352, Q4/Q5 0.517 -> 0.496) put 16 of the 18 prompt values within
5% (was 13; the misses: Qwen3's short prompt on 2 and 4 threads, +10.4% and +14.9% too fast, where 4 threads, two of
them hyper-threads, are hardly faster than 2); attn_mac_floor stays 0 on the i7 (its attention already costs per
multiply-add, and a floor does not bind). Generation unchanged: 40 of 43 within 5% (38 of the old 41), mean 2.4%,
largest 7.2%; m3 still 57 of 60.
