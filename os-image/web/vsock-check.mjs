// The browser page's path, checked under Node: boots an AIRT-OS initramfs on unkernel with
// disks attached, talks to airtd over vsock as the page does (os-image/web/airtd-vsock.mjs),
// and checks the answers. os-image/test-unkernel.sh runs it with --models-disk.
//
//   node vsock-check.mjs UNKERNEL_NODE_MJS INITRAMFS --models DISK [--data DISK] [--mem MiB] [--cpus N]
//
// Prints "ok"/"FAIL" lines and exits 0 when every check passed.
import { airtdRequest, waitForAirtd, AIRTD_VSOCK_PORT } from "./airtd-vsock.mjs";

const argv = process.argv.slice(2);
const [unkernelEntry, initrd] = argv;
const opt = (name, dflt) => {
	const i = argv.indexOf(name);
	return i >= 0 ? argv[i + 1] : dflt;
};
const models = opt("--models");
const data = opt("--data");
const memoryMiB = Number(opt("--mem", 1024));
const cpus = Number(opt("--cpus", 2));
const limitS = Number(opt("--timeout", 400));

const { createKernel } = await import(unkernelEntry);
let fails = 0;
const check = (what, ok, detail = "") => {
	console.log(`  ${ok ? "ok  " : "FAIL"}  ${what}${ok || !detail ? "" : `  (${detail})`}`);
	if (!ok) fails++;
};

let consoleText = "";
const disks = [];
if (models) disks.push({ kind: "file", path: models, readOnly: true });
if (data) disks.push({ kind: "file", path: data });
const t0 = Date.now();
const vm = await createKernel({
	initrd,
	cmdline: `console=hvc0 rdinit=/init quiet airt.vsock=${AIRTD_VSOCK_PORT}`,
	memoryMiB,
	cpus,
	disks,
	log: () => {},
});
const decoder = new TextDecoder();
vm.onOutput((b) => { consoleText += decoder.decode(b, { stream: true }); });
const watchdog = setTimeout(() => { console.log(`  FAIL  timed out after ${limitS} s`); vm.stop({ code: 124 }); }, limitS * 1000);

/** Wait for `re` on the console after `from`; the match, or null. */
async function waitFor(re, from = 0, ms = 60_000) {
	const end = Date.now() + ms;
	while (Date.now() < end) {
		const m = consoleText.slice(from).match(re);
		if (m) return m;
		await new Promise((r) => setTimeout(r, 100));
	}
	return null;
}

try {
	const pong = await waitForAirtd(vm, { limitMs: limitS * 1000 });
	const bootS = (Date.now() - t0) / 1000;
	check(`airtd answers a ping over vsock (${bootS.toFixed(1)} s after start)`, pong.status === "pong");
	check("the models disk is mounted read-only at /models", /Models : disk airt-models \(\/dev\/wd[a-z], read-only at \/models\)/.test(consoleText));
	check("airtd loaded the model from the models disk", /airtd: model .* loaded from \/models\/\S+\.gguf/.test(consoleText));
	const load = consoleText.match(/loaded from \S+ \((\d+) MiB, (\d+) ms/);
	if (load) console.log(`        model: ${load[1]} MiB, loaded in ${load[2]} ms`);
	if (data) {
		check("the data disk is mounted at /data", /Data   : disk airt-data \(\/dev\/wd[a-z] at \/data\)/.test(consoleText));
		check("the swap file is on the data disk", consoleText.includes("Swap   : on the data disk"));
	}

	// One question, streamed.
	let streamed = "";
	const first = await airtdRequest(vm, {
		op: "chat_messages",
		messages: [{ role: "user", content: "What is the capital of France?" }],
		max_tokens: 12,
	}, { onFrame: (f) => { streamed += f.text; } });
	check("a question over vsock is answered", first.status === "chat_done" && /Paris/.test(first.text), JSON.stringify(first).slice(0, 200));
	check("the answer arrived as streamed tokens", streamed.length > 0 && streamed === first.text, `streamed ${JSON.stringify(streamed)}`);
	if (first.status === "chat_done") console.log(`        "${first.text.trim()}" (${first.generated_tokens} tokens, ${first.tokens_per_second.toFixed(2)} tok/s)`);

	// The conversation so far and a follow-up (the page's multi-turn chat).
	const second = await airtdRequest(vm, {
		op: "chat_messages",
		messages: [
			{ role: "user", content: "What is the capital of France?" },
			{ role: "assistant", content: first.text ?? "" },
			{ role: "user", content: "And of Italy?" },
		],
		max_tokens: 12,
	});
	check("a follow-up in the same conversation is answered", second.status === "chat_done" && /Rome/.test(second.text), JSON.stringify(second).slice(0, 200));
	if (second.status === "chat_done") console.log(`        "${second.text.trim()}" (${second.reused_tokens} of ${second.prompt_tokens} prompt tokens reused)`);

	// Shell-looking text is only text: nothing in the guest runs it.
	const nasty = "$(poweroff -f); `poweroff -f` | poweroff -f && echo \"pwned\" 'x' \\ \n; exit";
	const third = await airtdRequest(vm, { op: "chat_messages", messages: [{ role: "user", content: nasty }], max_tokens: 4 });
	check("a prompt with shell syntax is passed as text", third.status === "chat_done");
	const alive = await airtdRequest(vm, { op: "ping" });
	check("the guest is still up after it", alive.status === "pong");

	// Only ping, stats and chat_messages pass the bridge.
	const refused = await airtdRequest(vm, { op: "load_model", path: "/models/x.gguf" });
	check("other requests are refused on vsock", refused.status === "error" && /only ping, stats and chat_messages/.test(refused.message));

	// A reply stopped halfway: the guest drops it, and the next request still works.
	const ac = new AbortController();
	let n = 0;
	await airtdRequest(vm, {
		op: "chat_messages",
		messages: [{ role: "user", content: "Count from one to fifty in words." }],
		max_tokens: 64,
	}, { signal: ac.signal, onFrame: () => { if (++n === 2) ac.abort(); } }).catch(() => {});
	const after = await airtdRequest(vm, { op: "stats" });
	check("a stopped reply leaves airtd serving", after.status === "stats", JSON.stringify(after).slice(0, 200));

	// The models disk refuses writes (console: the shell answers).
	const mark = consoleText.length;
	// (The shell echoes what is typed: the answers to look for are made by the shell.)
	vm.write("echo x > /models/written; echo rc=$?\n");
	const rc = await waitFor(/rc=(\d)/, mark, 20_000);
	check("/models is read-only", rc?.[1] === "1" && /Read-only file system/.test(consoleText.slice(mark)), consoleText.slice(mark, mark + 300));
	if (data) {
		const m2 = consoleText.length;
		vm.write("echo kept > /data/airt/vsock-check && sync && echo data-rc=$((40 + 2))\n");
		check("/data is writable", (await waitFor(/data-rc=42/, m2, 20_000)) !== null, consoleText.slice(m2, m2 + 300));
	}
} catch (e) {
	check("no error", false, String(e?.stack ?? e));
}

vm.write("sync; umount /data 2>/dev/null; poweroff -f\n");
const end = await Promise.race([vm.exited, new Promise((r) => setTimeout(() => r(null), 30_000))]);
clearTimeout(watchdog);
if (!end) await vm.stop({ code: 124 });
check("guest powered off cleanly", end && end.kind === "halt" && end.code === 0, JSON.stringify(end));
if (process.env.AIRT_TEST_KEEP_LOG) (await import("node:fs")).writeFileSync(process.env.AIRT_TEST_KEEP_LOG, consoleText);
if (fails) {
	console.log("\n---- last 25 console lines ----");
	console.log(consoleText.split("\n").slice(-25).join("\n"));
	console.log(`\nFAILED: ${fails} check(s)`);
}
process.exit(fails ? 1 : 0);
