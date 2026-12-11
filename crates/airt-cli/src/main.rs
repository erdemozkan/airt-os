use airt_protocol::{read_message, write_message, ChatMessage, DeviceInfo, Request, Response};
use std::io::{BufReader, Write};
use std::os::unix::net::UnixStream;

mod vsock;

const USAGE: &str = "usage: airt-cli <command>
  ping | stats | gpu-check
  load <model.gguf>                     load a model for CPU inference (from the daemon's
                                        models directory, AIRT_MODELS_DIR)
  chat [options] <message...>           send a message, stream the reply
       --session N    continue session N (default: a new session)
       --system TEXT  system prompt for a new session
       --max N        most tokens to generate (default 128)
       --temp T       sampling temperature (default 0: always the most likely token)
       --top-p P      keep the likeliest tokens adding up to P (default 0.95; with --temp)
       --top-k K      keep the K likeliest tokens (default 0: all; with --temp)
       --min-p P      keep tokens at least P times as likely as the best (with --temp)
       --repeat-penalty R  above 1: repeat the last 64 tokens less (default 1)
       --stop TEXT    end the reply before TEXT (may be given more than once)
       --json SCHEMA  reply with JSON that this JSON Schema accepts (text, or @FILE)
       --seed N       random seed when --temp is above 0
       --raw          send the text as written, without chat markers
       --messages FILE  a whole conversation instead of <message...>: a JSON array of
                      objects with role (system, user, assistant) and content, the last
                      one the user's; the daemon keeps no session after it
  device [NAME|none]                    the simulated device: after each chat, the time the
                                        same passes would take on it (no NAME: list them)
  tokenize <text...>                    show the token ids of a text
  create [model] [tokens...]            new session from token ids
  fork <id> | evict <id> | close <id>
  generate <id> [max]                   continue a session, print the tokens
  grant-browser <id> <domains...> | browse <id> <url>
  serve-vsock <port>                    serve ping, stats and chat_messages requests to the
                                        daemon on a vsock port (for a host with no network
                                        into the machine, such as a browser page)";

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2);
}

/// Send one request. Streamed text goes to stdout as it arrives; returns the final frame.
fn send(socket_path: &str, req: Request) -> Response {
    let mut stream = UnixStream::connect(socket_path).unwrap_or_else(|e| {
        eprintln!("failed to connect to {socket_path}: {e}\nHint: start `cargo run -p airtd` first.");
        std::process::exit(1);
    });
    write_message(&mut stream, &req).expect("failed to write request");
    let mut reader = BufReader::new(stream);
    let mut out = std::io::stdout();
    loop {
        match read_message(&mut reader).expect("failed to read response") {
            Response::Token { text } => {
                let _ = out.write_all(text.as_bytes());
                let _ = out.flush();
            }
            last => return last,
        }
    }
}

fn id_arg(args: &[String], what: &str) -> u64 {
    args.get(1).and_then(|s| s.parse().ok()).unwrap_or_else(|| fail(&format!("usage: airt-cli {what}")))
}

fn chat_request(args: &[String]) -> Request {
    let (mut session_id, mut system, mut max_tokens, mut temperature, mut seed, mut raw) = (None, None, 128u32, 0f32, 0u64, false);
    let (mut top_p, mut top_k, mut min_p, mut repeat_penalty, mut stop) = (0.95f32, 0u32, 0f32, 1f32, Vec::new());
    let (mut json_schema, mut messages) = (None, None);
    let mut words = Vec::new();
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().unwrap_or_else(|| fail(&format!("{name} needs a value")));
        let num = |name: &str, v: String| -> f32 { v.parse().unwrap_or_else(|_| fail(&format!("{name} takes a number"))) };
        match a.as_str() {
            "--session" => session_id = Some(value("--session").parse().unwrap_or_else(|_| fail("--session takes a number"))),
            "--system" => system = Some(value("--system")),
            "--max" => max_tokens = value("--max").parse().unwrap_or_else(|_| fail("--max takes a number")),
            "--temp" => temperature = num("--temp", value("--temp")),
            "--top-p" => top_p = num("--top-p", value("--top-p")),
            "--top-k" => top_k = value("--top-k").parse().unwrap_or_else(|_| fail("--top-k takes a whole number")),
            "--min-p" => min_p = num("--min-p", value("--min-p")),
            "--repeat-penalty" => repeat_penalty = num("--repeat-penalty", value("--repeat-penalty")),
            "--stop" => stop.push(value("--stop")),
            "--json" => {
                // A schema as text, or @FILE.
                let v = value("--json");
                json_schema = Some(match v.strip_prefix('@') {
                    Some(path) => std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}"))),
                    None => v,
                });
            }
            "--seed" => seed = value("--seed").parse().unwrap_or_else(|_| fail("--seed takes a number")),
            "--raw" => raw = true,
            "--messages" => messages = Some(value("--messages")),
            _ => words.push(a.clone()),
        }
    }
    if let Some(path) = messages {
        if !words.is_empty() || session_id.is_some() || system.is_some() || raw {
            fail("--messages takes the whole conversation: no <message...>, --session, --system or --raw beside it");
        }
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
        let messages: Vec<ChatMessage> = serde_json::from_str(&text).unwrap_or_else(|e| fail(&format!("{path}: not a JSON array of {{\"role\", \"content\"}}: {e}")));
        return Request::ChatMessages { messages, max_tokens, temperature, top_p, seed, top_k, min_p, repeat_penalty, stop, json_schema };
    }
    if words.is_empty() {
        fail("usage: airt-cli chat [--session N] [--system TEXT] [--max N] [--temp T] [--top-p P] [--top-k K] [--min-p P] [--repeat-penalty R] [--stop TEXT] [--json SCHEMA|@FILE] [--seed N] [--raw] <message...> | --messages FILE");
    }
    Request::Chat { session_id, prompt: words.join(" "), system, max_tokens, temperature, top_p, seed, raw, top_k, min_p, repeat_penalty, stop, json_schema }
}

/// "calibrated", or "estimate, not calibrated".
fn how_known(calibrated: bool) -> &'static str {
    if calibrated {
        "calibrated"
    } else {
        "estimate, not calibrated"
    }
}

fn print_devices(current: Option<DeviceInfo>, presets: &[DeviceInfo]) {
    match current {
        Some(d) => println!("simulating {} ({}, {} threads; {})", d.name, d.about, d.threads, how_known(d.calibrated)),
        None => println!("simulating no device"),
    }
    println!("devices (airt-cli device NAME; none to stop):");
    for d in presets {
        println!("  {:<10} {} ({} threads; {})", d.name, d.about, d.threads, how_known(d.calibrated));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.first().map(String::as_str) == Some("serve-vsock") {
        let port = args.get(1).and_then(|s| s.parse().ok()).unwrap_or_else(|| fail("usage: airt-cli serve-vsock <port>"));
        let socket = airt_protocol::socket_path().unwrap_or_else(|e| fail(&e));
        vsock::serve(port, &socket.to_string_lossy());
    }

    let req = match args.first().map(String::as_str) {
        Some("ping") | None => Request::Ping,
        Some("stats") => Request::Stats,
        Some("gpu-check") => Request::GpuCheck,
        Some("load") => {
            let path = args.get(1).cloned().unwrap_or_else(|| fail("usage: airt-cli load <model.gguf>"));
            // An existing file goes as an absolute path (the daemon's directory is not ours);
            // anything else as given (relative to the daemon's models directory).
            let path = std::fs::canonicalize(&path).map(|p| p.to_string_lossy().into_owned()).unwrap_or(path);
            Request::LoadModel { path }
        }
        Some("chat") => chat_request(&args),
        Some("device") => Request::Device { name: args.get(1).cloned() },
        Some("tokenize") => {
            if args.len() < 2 {
                fail("usage: airt-cli tokenize <text...>");
            }
            Request::Tokenize { text: args[1..].join(" ") }
        }
        Some("create") => {
            let model = args.get(1).cloned().unwrap_or_else(|| "qwen3-4b".into());
            let tokens: Vec<u32> = args
                .iter()
                .skip(2)
                .filter_map(|s| s.parse().ok())
                .collect();
            Request::CreateSession {
                model,
                system_tokens: tokens,
            }
        }
        Some("fork") => Request::ForkSession { parent_id: id_arg(&args, "fork <parent_session_id>") },
        Some("evict") => Request::EvictSession { session_id: id_arg(&args, "evict <session_id>") },
        Some("close") => Request::CloseSession { session_id: id_arg(&args, "close <session_id>") },
        Some("generate") => Request::GenerateStream {
            session_id: id_arg(&args, "generate <session_id> [max_tokens]"),
            max_tokens: args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32),
        },
        Some("grant-browser") => {
            let session_id = id_arg(&args, "grant-browser <session_id> <domain...>");
            let domains = args.iter().skip(2).cloned().collect();
            Request::GrantBrowserDomains {
                session_id,
                domains,
            }
        }
        Some("browse") => {
            let session_id = id_arg(&args, "browse <session_id> <https://url>");
            let url = args
                .get(2)
                .cloned()
                .unwrap_or_else(|| fail("usage: airt-cli browse <session_id> <https://url>"));
            Request::BrowserNavigate { session_id, url }
        }
        Some("help" | "--help" | "-h") => {
            println!("{USAGE}");
            return;
        }
        Some(other) => fail(&format!("unknown command: {other}\n{USAGE}")),
    };

    // AIRT_SOCKET, else airtd.sock in the private runtime directory (as airtd finds it).
    let socket = airt_protocol::socket_path().unwrap_or_else(|e| {
        eprintln!("{e}\nThe daemon's directory must be private; set AIRT_SOCKET or AIRT_RUNTIME_DIR, or start airtd first.");
        std::process::exit(1);
    });
    let socket = socket.to_string_lossy().into_owned();
    match send(&socket, req) {
        // A chat's reply was streamed above; finish its line and summarise the turn.
        Response::ChatDone { session_id, prompt_tokens, reused_tokens, generated_tokens, total_tokens, stop, prefill_ms, generate_ms, tokens_per_second, sim, .. } => {
            println!();
            println!(
                "[session {session_id}: {prompt_tokens} prompt tokens ({reused_tokens} reused) in {prefill_ms} ms, {generated_tokens} generated in {generate_ms} ms ({tokens_per_second:.2} tok/s), {total_tokens} in the session, stopped at {stop}]"
            );
            // The same forward passes on the simulated device (predicted, not run).
            if let Some(s) = sim {
                let about = s.about.split(':').next().unwrap_or(&s.about);
                let rate = if s.generate_ms > 0.0 { generated_tokens as f64 * 1e3 / s.generate_ms } else { 0.0 };
                println!(
                    "[on {} ({about}, {} threads; {}): prompt in {:.0} ms, {generated_tokens} generated in {:.0} ms ({rate:.1} tok/s)]",
                    s.device,
                    s.threads,
                    how_known(s.calibrated),
                    s.prefill_ms,
                    s.generate_ms
                );
            }
        }
        Response::Device { current, presets } => print_devices(current, &presets),
        Response::Error { message } => {
            println!("{}", serde_json::to_string_pretty(&Response::Error { message }).unwrap());
            std::process::exit(1);
        }
        resp => println!("{}", serde_json::to_string_pretty(&resp).unwrap()),
    }
}
