// Static server for the AIRT-OS browser page (os-image/run-browser.sh starts it).
// Serves this folder at /, the unkernel package at /unkernel/ and the image's
// initramfs at /initramfs.cpio.gz. No dependencies.
//
// The cross-origin isolation headers are not needed to boot on the page's own
// thread; they are set so that SharedArrayBuffer (unkernel's worker and
// multi-CPU modes) is available if the page is later switched to use them.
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
const port = Number(process.env.PORT ?? 8787);
const unkernelDist = resolve(process.env.UNKERNEL_DIST ?? join(root, "dist/cache/unkernel/node_modules/unkernel/dist"));
const initramfs = resolve(process.env.AIRT_INITRAMFS ?? join(root, "dist/airt-os-arm64.initramfs.cpio.gz"));

const TYPES = {
	".html": "text/html; charset=utf-8",
	".mjs": "text/javascript; charset=utf-8",
	".js": "text/javascript; charset=utf-8",
	".css": "text/css; charset=utf-8",
	".wasm": "application/wasm",
	".json": "application/json",
	".gz": "application/octet-stream",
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
	if (pathname === "/initramfs.cpio.gz") return initramfs;
	if (pathname.startsWith("/unkernel/")) return under(unkernelDist, pathname.slice("/unkernel/".length));
	return null;
}

createServer((req, res) => {
	const headers = {
		"Cross-Origin-Opener-Policy": "same-origin",
		"Cross-Origin-Embedder-Policy": "require-corp",
		"Cross-Origin-Resource-Policy": "same-origin",
		"Cache-Control": "no-store",
	};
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
	res.writeHead(200, { ...headers, "Content-Type": TYPES[extname(file)] ?? "application/octet-stream", "Content-Length": size });
	if (req.method === "HEAD") return res.end();
	// A file that vanishes or fails mid-read ends this response only.
	pipeline(createReadStream(file), res, (err) => { if (err) res.destroy(); });
}).listen(port, "127.0.0.1", () => {
	console.log(`AIRT-OS in the browser: http://localhost:${port}/`);
	console.log(`  initramfs ${initramfs}`);
	console.log(`  unkernel  ${unkernelDist}`);
});
