// airt-engine compiled straight to WebAssembly (crates/airt-wasm): a thin
// wrapper over the module's C ABI, plus the chat formats and a token stream.
// Used by index.html in the browser and by bench.mjs under Node; it needs no
// browser APIs beyond WebAssembly, TextEncoder and MessageChannel.

const enc = new TextEncoder();
const dec = new TextDecoder();

/** Let the event loop run (paint, input) without setTimeout's 4 ms clamp. */
function yieldTask() {
	return new Promise((resolve) => {
		const ch = new MessageChannel();
		ch.port1.onmessage = () => { ch.port1.close(); resolve(); };
		ch.port2.postMessage(0);
	});
}

const now = () => (globalThis.performance ?? Date).now();

export class Airt {
	/**
	 * Instantiate the module from a URL (fetched, compiled while it streams),
	 * a Response, bytes, or a compiled WebAssembly.Module. It imports nothing.
	 */
	static async create(source) {
		if (typeof source === "string" || source instanceof URL) source = fetch(source);
		source = await source;
		let instance;
		if (source instanceof WebAssembly.Module) {
			instance = await WebAssembly.instantiate(source, {});
		} else if (typeof Response !== "undefined" && source instanceof Response) {
			if (!source.ok) throw new Error(`cannot fetch the engine: ${source.status} ${source.statusText}`);
			// instantiateStreaming needs the application/wasm type; fall back to bytes without it.
			instance = (source.headers.get("Content-Type") ?? "").startsWith("application/wasm") && WebAssembly.instantiateStreaming
				? (await WebAssembly.instantiateStreaming(source, {})).instance
				: (await WebAssembly.instantiate(await source.arrayBuffer(), {})).instance;
		} else {
			instance = (await WebAssembly.instantiate(source, {})).instance;
		}
		return new Airt(instance);
	}

	constructor(instance) {
		this.x = instance.exports;
		this.info = null;
		/** Set once the module has trapped: its state is lost, a new instance is needed. */
		this.dead = null;
	}

	/** The module's memory as bytes. Views go stale when memory grows, so take a fresh one after every call. */
	bytes() { return new Uint8Array(this.x.memory.buffer); }

	lastError() {
		const len = this.x.airt_error_len();
		return len ? dec.decode(this.bytes().subarray(this.x.airt_error_ptr(), this.x.airt_error_ptr() + len)) : "unknown error";
	}

	/** Call an export; -1 means failure (the message is in the module), a trap kills the instance. */
	call(name, ...args) {
		if (this.dead) throw new Error(`the engine stopped earlier: ${this.dead}`);
		let r;
		try {
			r = this.x[name](...args);
		} catch (e) {
			this.dead = e instanceof WebAssembly.RuntimeError ? `${this.lastError()} (${e.message})` : String(e);
			throw new Error(`the engine stopped: ${this.dead}`);
		}
		if (r === -1) throw new Error(this.lastError());
		return r;
	}

	/** Copy `text` into a temporary buffer for `fn(ptr, len)`. */
	withText(text, fn) {
		const b = enc.encode(text);
		const p = this.x.airt_alloc(b.length);
		if (!p) throw new Error(this.lastError());
		try {
			this.bytes().set(b, p);
			return fn(p, b.length);
		} finally {
			this.x.airt_free(p, b.length);
		}
	}

	text(len) {
		const p = this.x.airt_text_ptr();
		return dec.decode(this.bytes().slice(p, p + len));
	}

	/**
	 * Load a GGUF model whose `size` bytes `fill(view)` writes into module
	 * memory (`view` is a function returning a fresh Uint8Array over those
	 * bytes; `fill` may be async). The bytes land in place: no second copy.
	 */
	async loadWith(size, fill) {
		this.unload();
		const p = this.x.airt_alloc(size);
		if (!p) throw new Error(`${this.lastError()} for the model (WebAssembly memory is 4 GiB at most)`);
		try {
			await fill(() => this.bytes().subarray(p, p + size));
		} catch (e) {
			this.x.airt_free(p, size);
			throw e;
		}
		this.call("airt_load", p, size);   // takes the bytes over, also on failure
		this.info = JSON.parse(this.text(this.call("airt_info")));
		return this.info;
	}

	/** Load a model from bytes already in JavaScript (copied once into module memory). */
	loadBytes(u8) {
		return this.loadWith(u8.length, (view) => view().set(u8));
	}

	/** Load a model from a fetch Response, streaming it into module memory; `onProgress(done, total)`. */
	async loadResponse(res, onProgress) {
		if (!res.ok) throw new Error(`cannot fetch the model: ${res.status} ${res.statusText}`);
		const total = Number(res.headers.get("Content-Length")) || 0;
		if (!total || !res.body || res.headers.get("Content-Encoding")) {
			// Unknown size (or compressed on the way): take it whole, then copy.
			const u8 = new Uint8Array(await res.arrayBuffer());
			onProgress?.(u8.length, u8.length);
			return this.loadBytes(u8);
		}
		return this.loadWith(total, async (view) => {
			const reader = res.body.getReader();
			let off = 0;
			for (;;) {
				const { value, done } = await reader.read();
				if (done) break;
				if (off + value.length > total) throw new Error(`the model is longer than its Content-Length (${total} bytes)`);
				view().set(value, off);
				off += value.length;
				onProgress?.(off, total);
			}
			if (off !== total) throw new Error(`the model ended after ${off} of ${total} bytes`);
		});
	}

	unload() {
		if (!this.dead) this.x.airt_unload();
		this.info = null;
	}

	setKernel(name) {
		this.withText(name, (p, n) => this.call("airt_set_kernel", p, n));
		this.info = JSON.parse(this.text(this.call("airt_info")));
	}

	/** Token ids of `text`; markers such as `<|im_start|>` become their own tokens. */
	tokenize(text) {
		const n = this.withText(text, (p, len) => this.call("airt_tokenize", p, len));
		const p = this.x.airt_tokens_ptr();
		return Array.from(new Uint32Array(this.x.memory.buffer, p, n));
	}

	/** The id of the token with exactly this text, or -1. */
	tokenId(text) {
		return this.withText(text, (p, n) => this.x.airt_token_id(p, n));
	}

	isControl(id) { return this.call("airt_is_control", id) === 1; }
	reset() { this.call("airt_reset"); }
	get pos() { return this.call("airt_pos"); }
	forward(id, wantLogits) { return this.call("airt_forward", id, wantLogits ? 1 : 0); }
	sample() { return this.call("airt_sample"); }
	decode(id) { return this.text(this.call("airt_decode", id)); }
	flush() { return this.text(this.call("airt_decode_flush")); }

	/** Sampling settings; temperature 0 takes the best token. */
	setSampler({ temperature = 0, topK = 0, topP = 1, repeatPenalty = 1, seed = 0 } = {}) {
		this.call("airt_sampler", temperature, topK >>> 0, topP, repeatPenalty, seed >>> 0);
	}

	/** Whether `id` ends a reply: the end-of-text token or any other marker. */
	isStop(id) {
		return id === this.info?.eos || this.isControl(id);
	}

	/**
	 * Run `prompt` (text with markers) after what the cache already holds, then
	 * generate up to `maxTokens`, as an async stream of events:
	 *   { kind: "prefill", tokens, ms }       the prompt has been read
	 *   { kind: "token", id, text, n, ms }     a generated token and the text it completes
	 *   { kind: "done", tokens, ms, stopped, text }  stopped: "stop" (a marker), "length" or "abort"
	 * The stop token is run too (without logits), so the cache can take the
	 * next turn. `yieldMs` lets the event loop run that often; `signal` aborts.
	 */
	async *generate(prompt, { maxTokens = 256, yieldMs = 30, signal } = {}) {
		const ids = this.tokenize(prompt);
		const ctx = this.info.n_ctx;
		if (this.pos + ids.length >= ctx) throw new Error(`the conversation would pass the model's context of ${ctx} tokens; start a new chat`);
		let last = now();
		const breathe = async () => {
			if (now() - last >= yieldMs) { await yieldTask(); last = now(); }
		};
		const t0 = now();
		for (let i = 0; i < ids.length; i++) {
			this.forward(ids[i], i === ids.length - 1);
			await breathe();
			if (signal?.aborted) break;
		}
		const t1 = now();
		yield { kind: "prefill", tokens: ids.length, ms: t1 - t0 };
		let n = 0, stopped = "length", text = "";
		while (n < maxTokens && !signal?.aborted) {
			if (this.pos >= ctx) break;
			const id = this.sample();
			if (this.isStop(id)) {
				if (this.pos < ctx) this.forward(id, false);
				stopped = "stop";
				break;
			}
			const piece = this.decode(id);
			text += piece;
			n++;
			this.forward(id, true);
			yield { kind: "token", id, text: piece, n, ms: now() - t1 };
			await breathe();
		}
		if (signal?.aborted) stopped = "abort";
		const rest = this.flush();
		text += rest;
		if (rest) yield { kind: "token", id: -1, text: rest, n, ms: now() - t1 };
		yield { kind: "done", tokens: n, ms: now() - t1, stopped, text };
	}
}

/**
 * The chat format the vocabulary implies: "llama3" (header markers),
 * "chatml" (`<|im_start|>`, SmolLM2 and Qwen), or "plain".
 */
export function chatFormat(airt) {
	if (airt.tokenId("<|start_header_id|>") >= 0) return "llama3";
	if (airt.tokenId("<|im_start|>") >= 0) return "chatml";
	return "plain";
}

/**
 * The text of one user turn and the opening of the assistant's reply.
 * `first`: nothing is in the cache yet. `ended`: the previous reply ended
 * with its stop marker (already in the cache); otherwise it is closed here.
 * Qwen3 is asked not to think (an empty think block, as its template does
 * with enable_thinking=false).
 */
export function userTurn(format, arch, user, { first = true, ended = true } = {}) {
	if (format === "llama3") {
		const open = first ? "<|begin_of_text|>" : ended ? "" : "<|eot_id|>";
		return `${open}<|start_header_id|>user<|end_header_id|>\n\n${user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`;
	}
	if (format === "chatml") {
		const open = first ? "" : ended ? "\n" : "<|im_end|>\n";
		const think = arch === "qwen3" ? "<think>\n\n</think>\n\n" : "";
		return `${open}<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n${think}`;
	}
	return `${first ? "" : "\n\n"}User: ${user}\nAssistant:`;
}
