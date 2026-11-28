// Measure the direct WebAssembly engine under Node, no browser needed: load
// the .wasm and a GGUF model, run a ChatML prompt, generate greedily, print
// the text, the token ids (to compare with the native engine's
// `cargo run --release -p airt-engine --example infer -- MODEL "PROMPT" N`)
// and tokens per second.
//
//   node os-image/web-direct/bench.mjs [--wasm=PATH] [--model=PATH] [--tokens=64]
//        [--prompt="raw text with markers"] [--user="question"] [--kernel=scalar|simd128]
import { openSync, readSync, closeSync, fstatSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Airt, chatFormat, userTurn } from "./airt.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const opt = Object.fromEntries(process.argv.slice(2).map((a) => {
	const m = /^--([^=]+)(?:=(.*))?$/s.exec(a);
	if (!m) throw new Error(`unknown argument ${a}`);
	return [m[1], m[2] ?? "1"];
}));
const wasmPath = resolve(opt.wasm ?? `${root}/target/wasm32-unknown-unknown/release/airt_wasm.wasm`);
const modelPath = resolve(opt.model ?? `${root}/dist/cache/models/SmolLM2-135M-Instruct-Q8_0.gguf`);
const maxTokens = Number(opt.tokens ?? 64);

const airt = await Airt.create(readFileSync(wasmPath));
const t0 = performance.now();
const fd = openSync(modelPath, "r");
const size = fstatSync(fd).size;
const info = await airt.loadWith(size, (view) => {
	// Straight from the file into module memory, in pieces.
	for (let off = 0; off < size;) {
		const n = readSync(fd, view(), off, Math.min(64 << 20, size - off), off);
		if (n <= 0) throw new Error(`short read at ${off}`);
		off += n;
	}
});
closeSync(fd);
if (opt.kernel) airt.setKernel(opt.kernel);
const loadMs = performance.now() - t0;
const mib = (b) => (b / 1048576).toFixed(0);
console.error(`wasm: ${wasmPath}`);
console.error(`model: ${info.name} (${info.arch}), kernel ${airt.info.kernel}, ${info.n_layer} layers, vocabulary ${info.n_vocab}, ${mib(info.file_bytes)} MiB, loaded in ${loadMs.toFixed(0)} ms, module memory ${mib(airt.x.memory.buffer.byteLength)} MiB`);

const prompt = opt.prompt ?? userTurn(chatFormat(airt), info.arch, opt.user ?? "What is the capital of France?");
airt.setSampler({ temperature: 0 });
const out = [];
let prefill, done;
for await (const ev of airt.generate(prompt, { maxTokens, yieldMs: Number(opt.yield ?? Infinity) })) {
	if (ev.kind === "prefill") prefill = ev;
	else if (ev.kind === "token" && ev.id >= 0) out.push(ev.id);
	else if (ev.kind === "done") done = ev;
}
console.log(`prompt_tokens: ${airt.tokenize(prompt).join(" ")}`);
console.log(`generated_tokens: ${out.join(" ")}`);
console.log(`text: ${done.text}`);
// Generation forward passes: one per generated token (the stop token's is not timed apart).
console.error(`prompt: ${prefill.tokens} tokens in ${(prefill.ms / 1000).toFixed(2)} s (${(prefill.tokens / prefill.ms * 1000).toFixed(1)} tok/s); generated: ${done.tokens} tokens in ${(done.ms / 1000).toFixed(2)} s (${(done.tokens / done.ms * 1000).toFixed(1)} tok/s), stopped by ${done.stopped}, memory ${mib(airt.x.memory.buffer.byteLength)} MiB`);
