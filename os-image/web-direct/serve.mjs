// Static server for the direct WebAssembly page (os-image/run-direct.sh starts
// it). Serves this folder at /, the engine module at /airt.wasm and the model
// cache at /models/. No dependencies.
//
// Only requests addressed to this server by name (Host localhost:PORT or
// 127.0.0.1:PORT) are answered, so a web page on another site cannot read
// these files by pointing its own name at 127.0.0.1 (DNS rebinding).
import { createServer } from "node:http";
import { createReadStream, statSync } from "node:fs";
import { dirname, extname, join, normalize, resolve, sep } from "node:path";
import { pipeline } from "node:stream";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..", "..");
const port = Number(process.env.PORT ?? 8790);
const wasm = resolve(process.env.AIRT_WASM ?? join(root, "target/wasm32-unknown-unknown/release/airt_wasm.wasm"));
const models = resolve(process.env.AIRT_MODELS ?? join(root, "dist/cache/models"));

const TYPES = {
	".html": "text/html; charset=utf-8",
	".mjs": "text/javascript; charset=utf-8",
	".js": "text/javascript; charset=utf-8",
	".css": "text/css; charset=utf-8",
	".wasm": "application/wasm",
	".json": "application/json",
	".gguf": "application/octet-stream",
};

/** The Host header values this server answers. */
const HOSTS = new Set([`localhost:${port}`, `127.0.0.1:${port}`]);

/** The file under `base` that `rel` names, or null if it would leave `base`. */
function under(base, rel) {
	const p = normalize(join(base, rel));
	return p === base || p.startsWith(base + sep) ? p : null;
}

function fileFor(pathname) {
	if (pathname === "/" || pathname === "/index.html") return join(here, "index.html");
	if (pathname === "/airt.mjs") return join(here, "airt.mjs");
	if (pathname === "/airt.wasm") return wasm;
	if (pathname.startsWith("/models/")) return under(models, pathname.slice("/models/".length));
	return null;
}

createServer((req, res) => {
	// The page is rebuilt often; models are large but local, so nothing is cached.
	const headers = { "Cache-Control": "no-store" };
	const reply = (status, text) => {
		res.writeHead(status, { ...headers, "Content-Type": "text/plain" });
		res.end(text);
	};
	if (!HOSTS.has(String(req.headers.host ?? "").toLowerCase())) return reply(421, "wrong host\n");
	if (req.method !== "GET" && req.method !== "HEAD") return reply(405, "method not allowed\n");
	let file = null;
	try {
		file = fileFor(decodeURIComponent(new URL(req.url ?? "/", "http://localhost").pathname));
	} catch { /* a malformed URL: 404 below */ }
	let size = -1;
	try {
		const st = file ? statSync(file) : null;
		if (st?.isFile()) size = st.size;
	} catch { /* missing: 404 below */ }
	if (!file || size < 0) return reply(404, "not found\n");
	// Content-Length lets the page stream the model straight into WebAssembly memory.
	res.writeHead(200, { ...headers, "Content-Type": TYPES[extname(file)] ?? "application/octet-stream", "Content-Length": size });
	if (req.method === "HEAD") return res.end();
	// A file that vanishes or fails mid-read ends this response only.
	pipeline(createReadStream(file), res, (err) => { if (err) res.destroy(); });
}).listen(port, "127.0.0.1", () => {
	console.log(`AIRT direct (airt-engine as WebAssembly): http://localhost:${port}/`);
	console.log(`  engine ${wasm}`);
	console.log(`  models ${models} (pick one with ?model=/models/NAME.gguf)`);
});
