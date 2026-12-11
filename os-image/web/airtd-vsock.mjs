// airtd's protocol over vsock, from the host side of unkernel (the browser page, and
// os-image/test-unkernel.sh under Node). In the guest, `airt-cli serve-vsock PORT` (started by
// /init when the kernel command line has airt.vsock=PORT) passes each connection's one request
// to airtd and sends back its frames: newline-delimited JSON, as on airtd's own socket.
//
// The prompt goes as a JSON string inside the request: it never passes through a shell, a
// terminal or a command line in the guest.

/** The vsock port the page and the test use (airt.vsock= on the kernel command line). */
export const AIRTD_VSOCK_PORT = 1010;

/**
 * Send one request; call onFrame(frame) for each streamed frame (a chat's {status: "token"})
 * and resolve with the final one ({status: "chat_done"}, "pong", "stats" or "error").
 * `signal` aborts: the connection is reset, which stops the reply in the guest.
 */
export async function airtdRequest(vm, request, { port = AIRTD_VSOCK_PORT, onFrame, signal, timeout = 5000 } = {}) {
	if (!vm.vsock) throw new Error("this kernel has no vsock");
	const conn = await vm.vsock.connect(port, { timeout });
	const abort = () => conn.reset();
	signal?.addEventListener("abort", abort, { once: true });
	try {
		const writer = conn.writable.getWriter();
		await writer.write(JSON.stringify(request) + "\n");
		writer.releaseLock();
		const reader = conn.readable.getReader();
		const decoder = new TextDecoder();
		let buf = "";
		for (;;) {
			const { value, done } = await reader.read();
			if (done) break;
			buf += decoder.decode(value, { stream: true });
			let nl;
			while ((nl = buf.indexOf("\n")) >= 0) {
				const line = buf.slice(0, nl);
				buf = buf.slice(nl + 1);
				if (!line.trim()) continue;
				const frame = JSON.parse(line);
				if (frame.status === "token") onFrame?.(frame);
				else return frame;
			}
		}
		if (signal?.aborted) throw new DOMException("stopped", "AbortError");
		throw new Error("the guest closed the connection before the reply ended");
	} finally {
		signal?.removeEventListener("abort", abort);
		conn.close();
	}
}

/**
 * Wait until airtd answers a ping over vsock (the guest is still booting, or airtd is
 * still loading its model, until then). Resolves with the pong; rejects after `limitMs`.
 */
export async function waitForAirtd(vm, { port = AIRTD_VSOCK_PORT, limitMs = 600_000, signal } = {}) {
	const start = Date.now();
	let last;
	while (Date.now() - start < limitMs) {
		if (signal?.aborted) throw new DOMException("stopped", "AbortError");
		try {
			const pong = await airtdRequest(vm, { op: "ping" }, { port, timeout: 2000 });
			if (pong.status === "pong") return pong;
			last = new Error(pong.message ?? JSON.stringify(pong));
		} catch (e) {
			last = e;
		}
		await new Promise((r) => setTimeout(r, 500));
	}
	throw new Error(`airtd did not answer on vsock port ${port}: ${last?.message ?? last}`);
}
