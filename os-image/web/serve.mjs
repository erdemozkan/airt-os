// Static server for the AIRT-OS browser page (os-image/run-browser.sh starts it).
// Serves this folder's page and its module at /, the unkernel package at /unkernel/, the
// image's initramfs at /initramfs.cpio.gz, and, when given, a models disk at /models.img
// (AIRT_MODELS_DISK) and a data disk at /data.img (AIRT_DATA_DISK). No dependencies.
//
// Every file answers Range requests (unkernel reads the disks lazily, a few chunks at a
// time) with an ETag made of its size and modification time: a disk that is rebuilt gets a
// new ETag, so the browser drops a saved copy of the old one instead of mixing the two.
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
const modelsDisk = process.env.AIRT_MODELS_DISK ? resolve(process.env.AIRT_MODELS_DISK) : null;
const dataDisk = process.env.AIRT_DATA_DISK ? resolve(process.env.AIRT_DATA_DISK) : null;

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
	if (pathname === "/airtd-vsock.mjs") return join(here, "airtd-vsock.mjs");
	if (pathname === "/initramfs.cpio.gz") return initramfs;
	if (pathname === "/models.img") return modelsDisk;
	if (pathname === "/data.img") return dataDisk;
	if (pathname.startsWith("/unkernel/")) return under(unkernelDist, pathname.slice("/unkernel/".length));
	return null;
}

/** One "bytes=A-B", "bytes=A-" or "bytes=-N" range of a file of `size` bytes: [start, end] (inclusive), null when unsatisfiable, undefined when absent or not understood. */
function parseRange(header, size) {
	const m = /^bytes=(\d*)-(\d*)$/.exec(String(header ?? "").trim());
	if (!m || (m[1] === "" && m[2] === "")) return undefined;
	let start, end;
	if (m[1] === "") {
		const n = Number(m[2]);
		if (n === 0) return null;
		start = Math.max(0, size - n);
		end = size - 1;
	} else {
		start = Number(m[1]);
		end = m[2] === "" ? size - 1 : Math.min(Number(m[2]), size - 1);
	}
	return start <= end && start < size ? [start, end] : null;
}

createServer((req, res) => {
	const headers = {
		"Cross-Origin-Opener-Policy": "same-origin",
		"Cross-Origin-Embedder-Policy": "require-corp",
		"Cross-Origin-Resource-Policy": "same-origin",
		"Cache-Control": "no-store",
	};
	const reply = (status, text, extra = {}) => {
		res.writeHead(status, { ...headers, "Content-Type": "text/plain", ...extra });
		res.end(text);
	};
	if (!HOSTS.has(String(req.headers.host ?? "").toLowerCase())) return reply(421, "wrong host\n");
	if (req.method !== "GET" && req.method !== "HEAD") return reply(405, "method not allowed\n");
	let file = null;
	try {
		file = fileFor(decodeURIComponent(new URL(req.url ?? "/", "http://localhost").pathname));
	} catch { /* a malformed URL: 404 below */ }
	let size = -1, mtime = 0;
	try {
		const st = file ? statSync(file) : null;
		if (st?.isFile()) { size = st.size; mtime = Math.floor(st.mtimeMs); }
	} catch { /* missing: 404 below */ }
	if (!file || size < 0) return reply(404, "not found\n");
	const etag = `"${size.toString(16)}-${mtime.toString(16)}"`;
	const type = TYPES[extname(file)] ?? "application/octet-stream";
	// A Range request is answered with that range, unless If-Range names another version.
	const ifRange = req.headers["if-range"];
	const range = ifRange && ifRange !== etag ? undefined : parseRange(req.headers.range, size);
	if (range === null) return reply(416, "range not satisfiable\n", { "Content-Range": `bytes */${size}`, "Accept-Ranges": "bytes", ETag: etag });
	const [start, end] = range ?? [0, size - 1];
	const common = { ...headers, "Content-Type": type, "Accept-Ranges": "bytes", ETag: etag };
	if (range) res.writeHead(206, { ...common, "Content-Range": `bytes ${start}-${end}/${size}`, "Content-Length": end - start + 1 });
	else res.writeHead(200, { ...common, "Content-Length": size });
	if (req.method === "HEAD" || size === 0) return res.end();
	// A file that vanishes or fails mid-read ends this response only.
	pipeline(createReadStream(file, { start, end }), res, (err) => { if (err) res.destroy(); });
}).listen(port, "127.0.0.1", () => {
	console.log(`AIRT-OS in the browser: http://localhost:${port}/`);
	console.log(`  initramfs   ${initramfs}`);
	if (modelsDisk) console.log(`  models disk ${modelsDisk}`);
	if (dataDisk) console.log(`  data disk   ${dataDisk}`);
	console.log(`  unkernel    ${unkernelDist}`);
});
