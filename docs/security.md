# Security: what can reach AIRT-OS

This page lists every way that something outside can reach AIRT-OS. For each one it says who can
send a request, which limits the code enforces (with the numbers and the place in the code), and
which setting changes them.

**The rule: anything that is not listed here is refused or ignored.** An unknown request op, an
unknown HTTP path, an unknown settings key or an unknown kernel argument does nothing.

Code references are `file` + function. Limits that come from an environment variable show the
default first.

| Surface | On by default? | Who can reach it |
|---|---|---|
| [airtd's Unix socket](#1-airtds-unix-socket) | yes | local processes running as the daemon's user, and root |
| [The OpenAI-style gateway](#2-the-openai-style-gateway) | no | anyone on the network with an access key |
| [The vsock bridge](#3-the-vsock-bridge) | no | the host side of the virtual machine (the browser page) |
| [Boot inputs](#4-the-images-boot-inputs) | always read | whoever sets the kernel command line, the disks and the DHCP server |
| [The browser sandbox](#5-the-browser-sandbox) | not launched | web pages fetched for an agent session |
| [The browser page](#6-the-browser-page) | only with `run-browser.sh` | the browser on the Mac |
| [Scripts on the Mac](#7-scripts-on-the-mac) | only when run | the Mac's own loopback |

---

## 1. airtd's Unix socket

airtd has no network port. It listens only on a Unix socket and speaks newline-delimited JSON
(`crates/airt-protocol/src/lib.rs`, `Request` and `Response`).

### Who can connect

| Check | Value | Code |
|---|---|---|
| Socket path | `AIRT_SOCKET`, else `airtd.sock` in the runtime directory | `airt_protocol::socket_path` |
| Runtime directory | `AIRT_RUNTIME_DIR`, else `$XDG_RUNTIME_DIR/airt`, else `/tmp/airt-<uid>` | `airt_protocol::runtime_dir` |
| Runtime directory must be private | a real directory (not a symlink), owned by the daemon's user, mode 0700; created 0700 if missing, else airtd refuses to start | `check_private_dir`, `ensure_private_dir`; airtd `main` |
| Socket file mode | created under umask 0177, then set to 0600 | airtd `bind_private` |
| An old socket at the path | a live daemon: airtd stops; a stale socket file: removed; anything else: airtd stops | airtd `claim_socket_path` |
| Who the client is | the peer's user id from the kernel (`SO_PEERCRED` on Linux, `getpeereid` elsewhere); a connection without it is dropped | airtd `peer_uid`, `handle_client` |

In the image (`os-image/init`):

| Case | airtd runs as | Socket |
|---|---|---|
| No gateway | root | `/run/airtd.sock`, mode 0600 (`/run` is a tmpfs) |
| Gateway on | user `airt` (uid 1000), started with busybox `su` | `/run/airt/airtd.sock`, mode 0600, in `/run/airt` (owner `airt`, mode 0700) |

So only the daemon's user and root can open the socket. The console shell is root (see
[What AIRT-OS trusts](#8-what-airt-os-trusts)).

### Connection limits

| Limit | Default | Setting | Code |
|---|---|---|---|
| Connections at once (the next one gets an error and is closed) | 64 | `AIRT_MAX_CONNECTIONS` | airtd `serve` |
| Idle time before a connection is closed | 600 s (at least 1) | `AIRT_IDLE_TIMEOUT_SECS` | `ServerConfig::from_env`, `handle_client` |
| Longest request frame (newline included); a longer one gets an error and the connection is closed | 4 MiB | `AIRT_MAX_FRAME_BYTES` | `airt_protocol::read_message_limited` |
| Bad JSON | answered with an error, then the connection is closed | | `handle_client` |
| One write to the client | 60 s, then the connection is dropped | fixed (`WRITE_TIMEOUT`) | `handle_client` |
| Streamed frames waiting for a slow client | 128 frames; if the queue stays full for 1 s the request is cancelled. The scheduler never waits for a client: frames that do not fit wait in the request's backlog, which the connection's own thread sends before the reply | fixed (`FRAME_QUEUE`, `STALL_GRACE`) | `queue_frame`, `flush_backlog` |
| A client that goes away during a reply | the reply stops (`stop: "cancelled"`) | | `queue_frame`, `handle_client` |
| A client that goes away during the prompt of a new session (`chat` without `session_id`, every `chat_messages`) | the prompt pass stops at its next batch (at most 16 tokens later), the session and its blocks are let go. A client counts as gone when its socket reads end-of-file (it closed the connection or its sending side) or fails; checked without taking a byte. An existing session's prompt runs to the end, so a session never holds half a turn | | `peer_left`, `handle_client`, `RuntimeState::advance`, `Extend` |

Connection threads only read requests and write answers; one scheduler thread runs the requests
(`schedule`). Up to `AIRT_BATCH` requests that need forward passes (chats, `create_session`,
`append_tokens`, `generate`) run at once: each pass carries the next tokens of several of them,
each against its own cache, and every request's reply is exactly the one it gets alone
(`RuntimeState::round`, `Engine::forward_multi`): its text, streamed pieces, stop reason, prompt
and generated token counts, and the cache bytes it leaves. What can depend on the requests running
beside it: `reused_tokens` and `prefix_cache_hits` (which shared prefix blocks exist when it
starts), the simulated device's `sim` (it counts whole shared passes), and the measured times
(`prefill_ms`, `generate_ms`, the `AIRT_PROFILE` lines). Other requests are answered between passes.
Requests on the same session, `load_model` and `device` wait until they can run alone (`admit`).
When RAM is short for a request's next blocks while other running requests hold theirs pinned, it
waits until one of them finishes (`ram_waits` counts these); with nobody else to wait for it fails as
it would alone. A request that panics (or a pass that fails) is undone and answered with
`internal error`; the daemon goes on (`recover_begin`, `recover_jobs`). A panic in the scheduler
outside any request's work ends every request it holds or has queued with `internal error`, and it
goes on (`schedule`). `ping` is answered by the
connection thread, so a health check is not held up by a long chat (`handle_client`).

### Requests

Sessions belong to the user id that made them. Only that user and root can use a session; for
anyone else the answer is "session N not found" (`visible`, `not_found`).

| Op | Who can send it | Limits (code: `RuntimeState::handle` unless named) |
|---|---|---|
| `ping` | any client | none; no lock |
| `stats` | any client | none; shows global counts and the model name |
| `create_session` | any client | sessions < `AIRT_MAX_SESSIONS`; `system_tokens` ≤ `AIRT_MAX_REQUEST_TOKENS` (`Limits::check_session_room`, `check_tokens`) |
| `fork_session` | the session's owner, root | session count as above |
| `append_tokens` | owner, root | tokens ≤ `AIRT_MAX_REQUEST_TOKENS` |
| `evict_session` | owner, root | swap file ≤ `AIRT_MAX_SWAP_BYTES` |
| `close_session` | owner, root | |
| `generate_stream` | owner, root | `max_tokens` ≤ `AIRT_MAX_REQUEST_TOKENS` |
| `chat` | any client (new session); owner or root (existing session) | `max_tokens` and prompt tokens ≤ `AIRT_MAX_REQUEST_TOKENS`; at most 16 stop strings of at most 256 bytes (`MAX_STOPS`, `MAX_STOP_BYTES`); sampling values checked (`Sampling::check`: temperature ≥ 0, 0 < top_p ≤ 1, 0 ≤ min_p < 1, repeat_penalty > 0); JSON schema limits (below); `raw: true` lets marker text such as `<\|im_end\|>` become control tokens (`chat_turn`) |
| `chat_messages` | any client | the same limits as `chat`; at most one system message, and only first; roles `system`, `user`, `assistant` only; the last message must be the user's (`llm::conversation`). Message text never becomes control tokens (`Llm::encode_turns`). The session is closed at the end; only its cache blocks may be kept for reuse (`keep_prefix`) |
| `tokenize` | any client | result ≤ `AIRT_MAX_REQUEST_TOKENS`; marker text becomes control tokens (a debugging call) |
| `load_model` | the daemon's operator only (its own user or root; others: "an operator action"), and only while no session is open | the path must resolve inside `AIRT_MODELS_DIR`; opened with `O_NOFOLLOW` and `O_NONBLOCK` (a FIFO cannot block), must be a regular file, then loaded by its descriptor; every refusal has the same text, so it does not show whether a path exists (`open_client_model`) |
| `device` | reading: any client; setting: the operator only (the daemon's user or root) | the name must be a known preset, `none` or `off` (`sim_device`); the setting is global |
| `grant_browser_domains` | the session's owner, **and** only the daemon's own user or root | 1 to 64 domains of 1 to 253 bytes (`MAX_DOMAINS`, `MAX_DOMAIN_BYTES`); written to the audit log (the list cut to 256 bytes there, see below) |
| `browser_navigate` | owner, root | the URL check of [section 5](#5-the-browser-sandbox); written to the audit log, accepted or refused, the URL cut to 256 bytes. Returns a launch plan only; nothing is started |
| `gpu_check` | any client | runs two fixed tiny test kernels |

Limits on a JSON schema (`json_schema` in a chat, `response_format` in the gateway), in
`crates/airt-engine/src/grammar.rs`:

| Limit | Value |
|---|---|
| Nesting depth of a schema or pattern | 128 (`MAX_NESTING`) |
| `minItems`, `maxItems`, `minLength`, `maxLength`, a pattern's `{n,m}` | 4096 (`MAX_REPEAT`) |
| Properties in one object, keys in `required` | 4096 (`MAX_PROPERTIES`) |
| A pattern with every repeat multiplied out | 65536 (`MAX_PATTERN_SIZE`) |
| Symbols and rules of the compiled grammar | 524288 and 262144 (`MAX_SYMBOLS`, `MAX_RULES`) |

### Settings for airtd

| Variable | Default | What it limits | Code |
|---|---|---|---|
| `AIRT_MAX_SESSIONS` | 256 | sessions open at once | `Limits` |
| `AIRT_MAX_REQUEST_TOKENS` | 131072 | tokens in one request, prompt tokens, `max_tokens` | `Limits::check_tokens` |
| `AIRT_MAX_SWAP_BYTES` | 8 GiB | size of the swap file | `Limits`, `PagedKvPool::set_swap_limit` |
| `AIRT_KEEP_BLOCKS` | a quarter of the RAM blocks; 0 keeps none | cache blocks kept from finished `chat_messages` requests | `keep_limit`, `keep_prefix` |
| `AIRT_RAM_BLOCKS` | 64 (the image sets 128) | cache blocks in RAM before a model sets the size | airtd `main` |
| `AIRT_KV_RAM_MIB` | unset | cache RAM in MiB; with a model, the block count comes from it (at least 4 blocks) | `load_model` |
| `AIRT_MAX_CONNECTIONS`, `AIRT_IDLE_TIMEOUT_SECS`, `AIRT_MAX_FRAME_BYTES` | 64, 600, 4 MiB | see above | `ServerConfig` |
| `AIRT_BATCH` | 8 (at least 1; 1 runs requests one at a time) | requests that share forward passes at once | `ServerConfig`, `schedule` |
| `AIRT_BATCH_TOKENS` | 128 (at least 1) | tokens in one shared pass; decode steps first, then prompt chunks (a request alone may go past it) | `ServerConfig`, `RuntimeState::round` |
| `AIRT_MODELS_DIR` | the directory of `AIRT_MODEL`, else `/models` | where `load_model` may load from | airtd `main` |
| `AIRT_MODEL` | unset | a model loaded at start; the operator's choice, from any path | airtd `main` |
| `AIRT_SOCKET`, `AIRT_SWAP`, `AIRT_AUDIT_LOG`, `AIRT_RUNTIME_DIR` | in the private runtime directory | file places | airtd `main` |
| `AIRT_AUDIT_MAX_BYTES` | 16 MiB (at least 4096) | the audit log's size; past it the file becomes `<log>.1` (replacing an older one) and a new one starts, so at most about twice this on disk | `AuditLog::with_max_bytes` |

A setting that is not a number is reported and its default is used (`env_number`).

Files airtd writes:

| File | Protection | Code |
|---|---|---|
| Swap file | created new (`create_new`), mode 0600, `O_NOFOLLOW`, then unlinked at once: it lives only as an open handle. A block's place in it is overwritten with zeros when the block is let go while swapped out, and when it is paged back into RAM; when the pool goes (a model load replaces it, or it is dropped at a normal end) every block still swapped out is overwritten too | `crates/airt-kv/src/lib.rs`, `open_swap`, `wipe_swap`, `Drop for PagedKvPool` |
| Audit log (JSON lines) | created mode 0600, `O_NOFOLLOW`, append only. Each entry's `target` and `detail` keep at most 256 bytes (`MAX_AUDIT_FIELD`, cut at a character boundary, with `... [cut: N bytes in all]`), so one entry is a few hundred bytes to about 2 KiB; rotated at `AIRT_AUDIT_MAX_BYTES` | `crates/airt-sandbox/src/lib.rs`, `AuditLog::record`, `audit_field` |

What the swap wipe guarantees: chat state that airtd has let go is not left in the swap file's
blocks on the file system. It does not cover a daemon that is killed or a machine that loses
power (the unlinked file's blocks are then freed as they are), and on an SSD the drive may keep
old copies in cells it remaps; overwriting cannot reach those.

---

## 2. The OpenAI-style gateway

`airt-gateway` (`crates/airt-gateway`) is an HTTP front for airtd. It is off unless started. Each
chat is stateless: the gateway sends the whole conversation as one `chat_messages` request.

### Endpoints

| Method and path | Who can send it | What it does |
|---|---|---|
| `GET /health` | anyone, no key | `{"status":"ok"}` (200) or `{"status":"unavailable"}` (503), nothing else: no version, no error text. The answer comes from a `ping` to airtd kept for 1 s (`HEALTH_FOR`), so any number of checks open at most one airtd connection a second |
| `GET /v1/models` | key holders | the loaded model's name (from `stats`, kept for 60 s) |
| `GET /v1/models/{id}` | key holders | the model if `id` is its name, else 404 |
| `POST /v1/chat/completions` | key holders | one chat, whole or streamed (server-sent events) |

Any other path gets 404; another method on a known path gets 405 with `Allow`
(`server.rs`, `Gateway::route`).

What `/v1/chat/completions` accepts (`api.rs`, `parse_chat`): `model` must be a string (any name);
`messages` with roles `system`/`developer`, `user`, `assistant` and text content only;
`max_tokens` or `max_completion_tokens` (≥ 1); `temperature` 0-2; `top_p` 0-1; `top_k`; `min_p`
0-1; `repeat_penalty`; `seed`; `stop`; `stream`; `stream_options.include_usage`;
`response_format` (`text`, `json_object`, `json_schema`). Fields it cannot honour get a 400: `n`
other than 1, `tools`, `functions`, `tool_choice`, `function_call`, tool messages, `logprobs`,
`top_logprobs`, `logit_bias`, non-zero presence or frequency penalty, `audio`, non-text
`modalities`, `prediction` (`refuse_unsupported`). Other fields are ignored. airtd then applies
all the limits of `chat_messages` from [section 1](#requests).

### Access keys

| Rule | Value | Code |
|---|---|---|
| Keys file | `AIRT_GATEWAY_KEYS`; without it the gateway does not start | `main.rs`, `auth` |
| Format | one key per line, an optional name after white space; `#` lines and blank lines skipped | `keys.rs`, `parse_keys` |
| Key | printable ASCII, at least 16 characters (`MIN_KEY_LEN`); no duplicates | `parse_keys` |
| Name | no control characters; without a name, `line-N` (its line in the file): no part of a key is in any name, log line or error | `parse_keys` |
| File | a regular file (not a symlink, opened with `O_NOFOLLOW`), owned by the gateway's user, no rights for group or others, at most 1 MiB (`MAX_FILE_BYTES`) | `load_keys` |
| Errors | give the line number, never the key | `parse_keys` |
| How a request is checked | exactly one `Authorization: Bearer KEY` header; every key is compared whole, in a time that depends only on the key's length | `Gateway::authenticate`, `keys::find` |
| Wrong or missing key | 401 with `WWW-Authenticate: Bearer` | `Answer::error` |
| No keys at all | only with `AIRT_GATEWAY_NO_AUTH=1` **and** a loopback `AIRT_GATEWAY_ADDR`; any other address with it: the gateway does not start. All clients then share one set of limits. If a keys file is also set, `NO_AUTH` is ignored | `main.rs`, `auth` |

The key is checked before the body is read and before the body size is checked.

### Limits

| Limit | Default | Setting | Code |
|---|---|---|---|
| Listen address | `127.0.0.1:8080` (the image uses `0.0.0.0:GATEWAY_PORT`) | `AIRT_GATEWAY_ADDR` | `main.rs` |
| Connections at once (more get 503 and are closed; over HTTPS only closed) | 32 (at least 1) | `AIRT_GATEWAY_MAX_CONNECTIONS` | `server.rs`, `serve` |
| Request body | 1 MiB; larger: 413 and the connection is closed | `AIRT_GATEWAY_MAX_BODY` | `Gateway::route` |
| Requests in flight per key | 2 (at least 1); more: 429 with `Retry-After: 1` | `AIRT_GATEWAY_KEY_CONCURRENCY` | `keys.rs`, `Limiter::admit` |
| Requests per minute per key (a bucket that holds one minute's worth); 0: no limit | 60; more: 429 with `Retry-After` | `AIRT_GATEWAY_KEY_RPM` | `Limiter::admit` |
| Chats running over all keys | 4 (at least 1); more: 503 with `Retry-After: 1` | `AIRT_GATEWAY_MAX_GENERATIONS` | `Limiter::generation` |
| Reply length: the default when the request gives none, and the cap. A request asking for more (`max_tokens` or `max_completion_tokens`) is clamped to it without an error, as OpenAI-style clients expect; its `finish_reason` is then `length` if the reply reaches it | 1024 tokens (at least 1) | `AIRT_GATEWAY_MAX_TOKENS` | `parse_chat` |
| A whole chat, from sending it to airtd to its last frame; then 504 `timeout` (or an error event in a stream that has started) and the airtd connection closed, which cancels it | 600 s (at least 1) | `AIRT_GATEWAY_MAX_CHAT_SECONDS` | `Gateway::chat`, `await_frame` |
| Time to the first byte of the next request | 15 s | fixed | `main.rs`, `Conn::read_head` |
| Whole request head, from its first byte | 10 s, then 408 | fixed | `Conn::read_head` |
| Whole body | 30 s, then 408 | fixed | `Conn::read_body` |
| Each write to a client | 30 s | fixed | `connection` |
| Each frame from airtd during a chat | 600 s, then 504 | fixed | `Gateway::chat`, `await_frame` |
| `ping` and `stats` to airtd | 3 s | fixed (`DAEMON_QUICK`) | `Gateway::ask` |

Both per-key limits apply to `/v1/models` too. `/health` needs no key (for load balancers) and has
no rate limit of its own: it costs airtd at most one connection a second, and connections to the
gateway are bounded by `AIRT_GATEWAY_MAX_CONNECTIONS`. A rate limit there would let a flood of
checks make the gateway look down to the real load balancer.

### HTTP rules

The gateway has its own small HTTP/1.1 parser (`http.rs`). Anything unclear in a request head is
refused:

| Rule | Answer | Code |
|---|---|---|
| Head larger than 16 KiB (`MAX_HEAD`) | 431 | `Conn::read_head` |
| More than 100 header lines (`MAX_HEADERS`) | 431 | `parse_head` |
| A bare LF, a bare CR or a NUL in the head | 400 | `head_end` |
| Request line not `METHOD TARGET VERSION`, method not a token, target not a path of printable ASCII | 400 | `parse_head` |
| HTTP version other than 1.0 or 1.1 | 505 | `parse_head` |
| Folded header lines, header names that are not tokens, control characters in values | 400 | `parse_head` |
| `Transfer-Encoding` on a request (chunked: 411, other: 501); with `Content-Length` too: 400 | 400/411/501 | `parse_head` |
| More than one `Content-Length`, or one that is not a number of at most 18 digits | 400 | `parse_head` |
| No `Host` in HTTP/1.1, or more than one | 400 | `parse_head` |
| `Expect` other than `100-continue` | 417 | `parse_head` |

An answer sent before the body has been read closes the connection, so the unread body is never
taken as the next request (`Gateway::route`).

### What is logged

One line per request on standard error (in the image: `/data/airt/run/gateway.log`, mode 0600,
owner `airt`): time, key name, method, path (first 200 characters), status, prompt, reply and
reused token counts, stop reason, airtd's time and the total time (`server.rs`, `log`). The
prompt, the reply and the key are never logged. A failed TLS handshake logs the peer's IP address.

### When the client goes away

After each streamed piece, and every 250 ms while it waits for airtd's next frame (during the
prompt, or while the chat waits behind others), the gateway checks whether the client closed its
side or reset the connection (`Conn::client_gone`, `Gateway::await_frame`). If so, or if a write
fails, it closes its connection to airtd, which cancels the generation, or the prompt pass
([section 1](#connection-limits)); the log line shows status 499 and `stop=client_gone`
(`Gateway::chat`).

### HTTPS

With `AIRT_GATEWAY_TLS_CERT` and `AIRT_GATEWAY_TLS_KEY` the gateway speaks HTTPS only; without
both it speaks plain HTTP, and access keys and chats cross the network readable.

| Item | Value | Code |
|---|---|---|
| Library | rustls 0.23 with the *ring* crypto provider (no aws-lc-rs, no OpenSSL); `rustls-pki-types` reads the PEM files | `tls.rs`, `load_config` |
| Versions and ciphers | TLS 1.3 and 1.2, rustls's defaults for *ring* (AEAD suites with ECDHE only); ALPN `http/1.1` | `load_config` |
| Settings | both variables or neither; one alone: the gateway does not start | `main.rs`, `tls_files` |
| Certificate and key | PEM files read once at start; the key PKCS#8, PKCS#1 or SEC1 (EC or RSA) and it must match the first certificate, else the gateway does not start. Error messages name the file and the problem, never its contents | `load_config`, `pem_error` |
| Client certificates | none asked for; access keys authenticate | `with_no_client_auth` |
| Handshake | all of it within 10 s of the connection's start (reads and writes), then the usual limits; it runs on the connection's thread, so it holds one of `AIRT_GATEWAY_MAX_CONNECTIONS` until it ends | `tls::accept`, `Config::handshake_timeout` |
| Plain HTTP on the port | noticed by the first byte (an uppercase letter, where TLS starts with 0x16): a 400 `https_required` in plain HTTP, the request is not read, the connection closed | `server.rs`, `open_stream` |
| Connections over the limit | closed without an answer (a TLS client could not read a plain 503) | `serve` |
| Reads after the handshake | each read of a request head or body within its time limit in all, however the client splits its records | `TlsStream::read_within` |
| A client that leaves mid-reply | a reset, the end of the stream, a `close_notify` or broken TLS cancels the generation, as over HTTP | `TlsStream::client_gone` |
| Closing | `close_notify` when it can go within 200 ms, then the socket closed | `TlsStream::close` |

Loading an EC key and every handshake take random numbers from the kernel (`getrandom`). A machine
just booted without a hardware source may make the gateway wait for them; it listens before it
loads the key, so clients wait in the queue rather than being refused. The image loads
`virtio_rng` (`os-image/init`), and `run-qemu.sh` gives the guest a `virtio-rng-pci` device fed
from the Mac's `/dev/urandom`; libkrun attaches a virtio-rng device of its own. With it the pool
is ready early in boot.

`os-image/make-tls-cert.sh` makes the certificate with `openssl`: a small authority signs one EC
P-256 server certificate (`CA:FALSE`, `serverAuth`, the names given plus `localhost`, `127.0.0.1`,
`::1`; 825 days), and the authority's key is deleted once it has signed, so `ca.pem` can vouch for
nothing else. The server key is written with mode 0600. In the image, see
[Gateway keys file](#gateway-keys-file) for how `/init` handles the files.

---

## 3. The vsock bridge

`airt-cli serve-vsock PORT` (`crates/airt-cli/src/vsock.rs`) passes requests from a vsock port to
airtd's socket. It is for a host that has no network into the machine: the browser page.

| Item | Value | Code |
|---|---|---|
| When it runs | only with `airt.vsock=PORT` on the kernel command line, a valid port (1-65535), and airtd listening | `os-image/init` |
| Runs as | root (so airtd sees uid 0) | `os-image/init` |
| Listens on | `VMADDR_CID_ANY`, the given port, backlog 8 | `vsock::serve` |
| Allowed ops | `ping`, `stats`, `chat_messages`; anything else gets an error | `allowed` |
| Requests per connection | one; the connection closes after the final frame | `relay` |
| Connections at once | 4 (`MAX_CONNECTIONS`); more get an error and are closed | `serve` |
| Time to send the request | 30 s | `relay` |
| Each write to the host | 60 s | `relay` |
| Request size | 4 MiB, as on airtd's socket | `read_message` |
| Host closes early | the next write fails, the airtd connection is dropped, airtd cancels the reply | `relay` |

Who can reach it: only the host side of the virtual machine. In the browser, that is the page that
booted the guest on unkernel (`os-image/web/airtd-vsock.mjs`, `vm.vsock.connect`); the page sets
`airt.vsock=1010` (`os-image/web/index.html`). `run-qemu.sh` adds no vsock device, and without
`airt.vsock=` nothing listens (`os-image/README.md`, "The prompt box"). The prompt travels as a JSON
string and never passes through a shell in the guest.

---

## 4. The image's boot inputs

### Kernel command line

Read by `os-image/init`. Other arguments are ignored by `/init`.

| Key | Accepted values | Effect |
|---|---|---|
| `airt.net=` | `dhcp`, `off`, `static:ADDR/PREFIX,GW[,DNS]` (each an IPv4 dotted quad, prefix 0-32); anything else: network off | wins over the settings file |
| `airt.gateway=` | `on` starts the gateway; anything else leaves it off | wins over the settings file |
| `airt.gateway.tls=` | `on`, `off`; anything else: the gateway is not started (see [HTTPS](#https)) | wins over the settings file |
| `airt.vsock=` | a port 1-65535 (`is_port`); otherwise not served | starts the vsock bridge |
| `airt.device=` | passed to airtd as `AIRT_DEVICE`; airtd accepts only a known preset | sets the simulated device |
| `airt.keymap=` | a name; the keymap file is loaded only if it exists in `/usr/share/bkeymaps` | keyboard layout |
| `airt.selftest` | present or not | test runs only: checks, reads `/data/airt/selftest`, powers off |

One more key is read by our arm64 kernel itself, not by `/init`: `airt.kaslr_seed=` followed by exactly
16 hex digits. It is used only when the device tree and the CPU give no KASLR seed (libkrun on a Mac),
and the kernel overwrites the digits with zeros before it saves the command line. A malformed value
is no seed. See [docs/kernel.md](kernel.md#the-patch-a-kaslr-seed-under-libkrun).

### Settings file `/data/airt/settings`

Read by `os-image/init` only when the data disk is mounted and the file is a regular file and not
a symlink. The parser reads `KEY=VALUE` lines; nothing in the file is run (no `eval`, no `source`).

| Rule | Value |
|---|---|
| Lines read | at most 200; the rest is ignored |
| Comments, blank lines | skipped |
| Unknown key, or a line without `=` | reported, ignored |
| Bad value | reported, ignored |

| Key | Accepted value |
|---|---|
| `NET` | `dhcp`, `off`, `static` |
| `NET_ADDR` | IPv4 address with prefix (`is_cidr`) |
| `NET_GW` | IPv4 address (`is_ipv4`) |
| `NET_DNS` | one to three IPv4 addresses, comma-separated (`is_dns_list`) |
| `GATEWAY` | `on`, `off` |
| `GATEWAY_PORT` | 1-65535 (`is_port`) |
| `GATEWAY_TLS` | `on`, `off` |

### DHCP answers

busybox `udhcpc` runs with its own hook (`os-image/udhcpc.script`). Only plain IPv4 dotted quads are
used: an address that is not one ends the hook; routers and DNS servers that are not one are
skipped; a mask that is not a number 0-32 becomes 24. Nothing else from the DHCP server is used.
DHCP waits about 10 s at most (4 tries, 2 s apart), then boot goes on.

### Disks

Found by label with `findfs`; nothing is formatted or repaired (`os-image/init`).

| Label | Mounted at | Options |
|---|---|---|
| `airt-models` | `/models` | `ext4`, `ro,nodev,nosuid,noexec` |
| `airt-data` | `/data` | `ext4`, `rw,nodev,nosuid,noexec` |

The first `/models/*.gguf` is loaded at start (`AIRT_MODEL`).

On the data disk, `/data/airt/run` becomes airtd's runtime directory (swap file, audit log, gateway
log): it is not used if `/data/airt` or it is a symlink; it is given to the daemon's user and set
to mode 0700.

### Gateway keys file

The gateway starts only if the image has `/usr/bin/airt-gateway`, the gateway is on, the network is
up, the data disk is mounted and `/data/airt/gateway-keys` is a regular file and not a symlink
(`os-image/init`). `/init` then gives the file to user `airt` with mode 0600, and the gateway
checks it again when it reads it ([section 2](#access-keys)).

---

## 5. The browser sandbox

`crates/airt-sandbox` holds the checks for an agent's web browsing. **airtd does not start a
browser.** `browser_navigate` checks the URL, writes the audit log and returns a launch plan
(`sandbox_mode` and the Chromium flags); nothing is run (`crates/airtd/src/main.rs`,
`Request::BrowserNavigate`). The fetch path (`HardenedBrowserSpec::fetch_page`) is used only by the
crate's example and tests.

### URL check

`SessionPolicy::check_browser_url`, `parse_https_host`, `parse_authority`, `check_host`:

| Rule | Value |
|---|---|
| Default | deny: a session has no domains until `grant_browser_domains` |
| Scheme | `https://` only |
| Port | 443 only (none given means 443) |
| URL length | at most 8192 bytes (`MAX_URL_LEN`) |
| Refused characters | white space, control characters, backslash; `%` in the host; non-ASCII hosts (punycode `xn--` is allowed) |
| User info | refused (`user@host`) |
| Host form | letters, digits, `-`, `.`; no empty labels, no label starting or ending with `-`; length limits of DNS |
| IP addresses | refused in every notation (dotted, short, decimal, hex, IPv6) |
| Local names | refused even when granted: `localhost`, `localdomain`, `local`, `internal`, `intranet`, `lan`, `home`, `corp`, `private`, `arpa` and all their subdomains (`LOCAL_NAMES`) |
| Allowlist | the host must be a granted name or a subdomain of one |

### Egress proxy

`EgressProxy` (`crates/airt-sandbox/src/egress.rs`), one per fetch, on `127.0.0.1` with a random
port:

| Rule | Value | Code |
|---|---|---|
| Methods | `CONNECT` only (others: 405); HTTP/1.0 or 1.1 only | `handle` |
| Target | the same host rules and allowlist as the URL check; port 443 only | `check_target` |
| Name lookup | done by the proxy itself; refused if **any** address is not public (private, loopback, link-local, CGNAT, multicast, documentation, NAT64, 6to4, Teredo, IPv4-mapped ...) | `check_target`, `is_non_public_ip` |
| Connect | only to the checked addresses (no second lookup) | `handle` |
| Request head | 8 KiB (431), 5 s (408) | `ProxyLimits`, `read_head` |
| Connections at once | 32 (more: 503) | `accept_loop` |
| Idle tunnel | closed after 30 s | `tunnel`, `pump` |
| Lookup, connect | 5 s each | `ProxyLimits` |
| Decisions kept | 1024; later ones are only counted | `MAX_DECISIONS` |

Redirects and sub-resources on other hosts need their own `CONNECT`, so they pass the same checks.

### Chromium flags that matter

From `HardenedBrowserSpec::chromium_args`:

| Flag | Why |
|---|---|
| `--headless=new`, `--remote-debugging-pipe` | no TCP debug port |
| `--user-data-dir=<session dir>`, `--incognito` | a fresh profile per fetch (made 0700, removed afterwards, `dump_dom`) |
| `--proxy-server=<egress proxy>` (or `http://no-egress.invalid:1` without one) | all traffic goes to the proxy, or nowhere |
| `--host-resolver-rules=MAP * ~NOTFOUND` (proxy address excluded) | the browser itself resolves no name |
| `--proxy-bypass-list=<-loopback>` | loopback goes to the proxy too |
| `--disable-quic`, `--force-webrtc-ip-handling-policy=disable_non_proxied_udp` | no UDP around the proxy |
| extensions, sync, background networking, component update, pings and others disabled | less traffic of its own |

No flag turns any Chromium sandbox off. Memory (`max_memory_mb`, 512 in airtd's plan): on Linux,
every process the fetch starts gets `RLIMIT_DATA` of that size (private writable memory, a limit
per process, not for the browser in all; `RLIMIT_AS` is not used, as Chromium reserves far more
address space than it uses), set between fork and exec (`run_limited`). On macOS it is not
enforced: neither limit holds for `mmap` there. `sandbox_mode` says which applies. The Linux
limit was not tried with a real Chromium (there is none in the image; the real-browser tests run
on macOS). A fetch is killed after 30 s (`DEFAULT_FETCH_TIMEOUT`);
it keeps at most the asked number of bytes of the page and the last 64 KiB of error output
(`run_limited`). `sandbox_mode` says honestly that no OS confinement profile is applied.

---

## 6. The browser page

`os-image/web/serve.mjs` serves the page that boots the image on unkernel in a browser tab.

| Rule | Value |
|---|---|
| Listens on | `127.0.0.1` only, port `PORT` (8787) |
| Host header | must be `localhost:PORT` or `127.0.0.1:PORT`, else 421 (against DNS rebinding) |
| Methods | `GET`, `HEAD` only (else 405) |
| Paths served | `/` and `/index.html`, `/airtd-vsock.mjs`, `/initramfs.cpio.gz`, `/models.img` and `/data.img` (only when given), files under `/unkernel/` (a path that leaves that folder is refused); anything else: 404 |
| Range | one `bytes=` range per request; unsatisfiable: 416; `If-Range` with another ETag: the whole file |
| Headers | `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, `Cross-Origin-Resource-Policy: same-origin`, `Cache-Control: no-store` |
| Writes | none: the server never writes a file |

In the page (`os-image/web/index.html`):

- The models disk is attached read-only.
- The data disk's changes are kept in the browser's IndexedDB under the name `airt-data`, not in the
  file. One tab at a time keeps them (a Web Lock named `airt-data-disk`); another tab gets a copy in
  memory. `?data=reset` forgets the saved changes. **Not encrypted:** the settings, the keys file,
  the logs and the swap file's blocks in it can be read by anyone with access to the browser
  profile.
- Model output and terminal text are written as text, not HTML.
- The chat box talks to airtd over vsock ([section 3](#3-the-vsock-bridge)); `?max=N` is clamped to
  1-4096 tokens.

---

## 7. Scripts on the Mac

| Script | What it opens |
|---|---|
| `os-image/run-qemu.sh --net` | QEMU's user network; the forward `127.0.0.1:PORT` (default 18080, 1024-65535) to the guest's port 8080 binds the Mac's loopback only. The models disk and the boot image are attached read-only |
| `os-image/run-browser.sh` | `serve.mjs` on `127.0.0.1` ([section 6](#6-the-browser-page)); installs the pinned `unkernel` npm version with `--ignore-scripts` |
| `os-image/test-qemu.sh` | a `python3 -m http.server` on `127.0.0.1` for the test, and the same loopback forward |

---

## 8. What AIRT-OS trusts

These are trusted by design. Nothing above protects against them.

- **The host.** Whoever runs the virtual machine or the machine: the kernel command line, the
  memory, the disks, the vsock peer. On unkernel, the browser tab is the host.
- **The console.** It is a root shell with no login. Whoever has the console has the whole system.
- **Root and the daemon's user.** They can use every session and every op on airtd's socket.
- **The data disk.** Its settings file, keys file and selftest file are read by `/init` (with the
  checks of section 4). Its ext4 file system is read by the kernel.
- **The models disk and the model file.** The file is parsed defensively, but its weights decide
  what the model says. The GGUF reader (`crates/airt-engine/src/gguf.rs`) checks: the magic and
  version; every count against the bytes left (`checked_mul`); string lengths; arrays nested at
  most 2 deep (`MAX_ARRAY_DEPTH`); at most 4 dimensions per tensor (`MAX_DIMS`); the alignment is a
  power of two; offsets with checked arithmetic; tensor data inside the file. `model.rs` refuses a
  `block_count` of 0 or one larger than the tensors could hold.
- **The DHCP server, for the address.** Its values are checked for form, not for intent: it decides
  the address, the route and the DNS servers.
- **The build inputs.** The Alpine ISO is checked against a fixed SHA-256 (`build-image.sh`,
  `verify_sha256`); models and keymaps are pinned by SHA-256. The kernel is our own build by default
  (`os-image/kernel`): `os-image/kernel/PINNED` holds the SHA-256 of each architecture's release
  tarball and of its `SHA256SUMS`. `fetch-kernel.sh` downloads the tarball from the GitHub release,
  checks its SHA-256, unpacks only plain files, and checks `SHA256SUMS` against the pin and every kernel
  file against `SHA256SUMS`; `build-image.sh` checks the last two again. A kernel built elsewhere is used
  only with `AIRT_KERNEL_UNPINNED=1`. The pinned build was made by a GitHub Actions run, so GitHub's
  runners and the pinned actions are trusted too.
  `AIRT_KERNEL=alpine` uses Alpine's kernel from the checked ISO instead.
- **The kernel.** It is trusted, but our build adds a few limits of its own
  ([docs/kernel.md](kernel.md)):
  - KASLR is on. Under QEMU and UEFI the seed comes the normal way. Under libkrun on a Mac there is
    none, so `run-libkrun.sh` gives each boot a fresh random seed on the command line
    (`airt.kaslr_seed=`, made with `arc4random_buf`, never printed); our patch reads it and zeroes it.
  - Module loading is locked after boot: on a `*-airt` kernel `/init` sets `kernel.modules_disabled=1`
    once its drivers are loaded (`os-image/init`). No module can be loaded after that, even by root,
    until the next boot. Alpine-kernel images are not locked.
  - Modules are signed with a key made for each build; the private key is deleted after signing
    (`build-kernel.sh`). The kernel does not refuse unsigned modules by itself (`MODULE_SIG_FORCE` is
    off); the lock above is what stops them.
  - It follows the 6.12.y releases by hand, about once a month: a new `VERSION`, a CI build, the tests,
    then a new `PINNED`.

---

## 9. Known gaps

What the code does not do today:

1. **HTTPS is optional.** Without a certificate (`GATEWAY_TLS=off`, the default) access keys and
   chats cross the network in plain text. The certificate is not reloaded while the gateway runs,
   and nothing tracks its expiry (825 days from `make-tls-cert.sh`).
2. **airtd runs one request at a time.** One long chat holds the lock, and other chats (from any
   key) wait behind it. The gateway's limits bound how many wait; `AIRT_GATEWAY_MAX_CHAT_SECONDS`
   bounds how long each gateway chat, its wait included, may take.
3. **Some prompts are still computed after their client left.** The prompt of an existing session
   (`chat` with `session_id`) runs to the end. The vsock bridge does not watch the host while
   airtd computes the prompt, so a host that leaves then is noticed at the first reply token.
4. **`stats` is open to every socket client.** It shows global counts and the model's name. In the
   image only root and `airt` can reach the socket.
5. **The browser is not launched by the daemon.** `browser_navigate` returns a plan only. The full
   fetch path exists in `airt-sandbox` but is not wired into airtd.
6. **No OS confinement for the browser.** On macOS, `sandbox-exec` around Chromium breaks
   Chromium's own sandbox, so none is applied. The Linux `bwrap` prefix is generated but not used
   and not tested.
7. **The browser's memory limit holds on Linux only, per process, and is untried with Chromium.**
   On macOS `max_memory_mb` is not enforced (see [section 5](#chromium-flags-that-matter)).
8. **Any local process can use the egress proxy port during a fetch.** It gets only what the
   session is allowed: tunnels to port 443 of the granted names.
9. **One Chromium UDP connect to a public DNS address** (its IPv6 route probe) shows in Chromium's
   network log. It should send no packet; this was not confirmed with a packet capture.
10. **The swap wipe has limits.** A killed daemon or a power loss leaves swapped-out blocks on the
    disk's free space; an SSD may keep remapped copies (see [Files airtd writes](#settings-for-airtd)).
    Blocks in RAM are never written to the disk.
11. **Data in the browser is not encrypted.** The data disk's changes in IndexedDB (settings, keys
    file, logs, swap blocks) can be read by anyone with access to the browser profile.
12. **The guest can reach the Mac's loopback** under `run-qemu.sh --net`: QEMU's user network maps
    `10.0.2.2` to the Mac. Anything listening on the Mac's loopback is reachable from the guest.
13. **The `unkernel` npm package is pinned by version, not by hash.**
14. **The gateway listens on `0.0.0.0` in the image.** Anything that can reach the machine's network
    can try keys; failed keys are not rate limited per address (the per-key limits need a valid key).
15. **Accepted URLs are written to the audit log with their query strings** (cut to 256 bytes).
16. **Kernel updates are started by hand.** Fixes released after the pinned 6.12.y are missing until
    the next update. `os-image/kernel/bump-kernel.sh --check` says when a newer 6.12.y exists, and
    `build-image.sh` prints a note when the pinned one is more than 30 days old, but nothing runs the
    check on a schedule.
