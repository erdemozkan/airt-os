use airt_protocol::{read_message, write_message, Request, Response};
use std::io::{BufReader, Write};
use std::os::unix::net::UnixStream;

const USAGE: &str = "usage: airt-cli <command>
  ping | stats | gpu-check
  load <model.gguf>                     load a model for CPU inference
  chat [options] <message...>           send a message, stream the reply
       --session N    continue session N (default: a new session)
       --system TEXT  system prompt for a new session
       --max N        most tokens to generate (default 128)
       --temp T       sampling temperature (default 0: always the most likely token)
       --seed N       random seed when --temp is above 0
       --raw          send the text as written, without chat markers
  tokenize <text...>                    show the token ids of a text
  create [model] [tokens...]            new session from token ids
  fork <id> | evict <id> | close <id>
  generate <id> [max]                   continue a session, print the tokens
  grant-browser <id> <domains...> | browse <id> <url>";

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
    let mut words = Vec::new();
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().unwrap_or_else(|| fail(&format!("{name} needs a value")));
        match a.as_str() {
            "--session" => session_id = Some(value("--session").parse().unwrap_or_else(|_| fail("--session takes a number"))),
            "--system" => system = Some(value("--system")),
            "--max" => max_tokens = value("--max").parse().unwrap_or_else(|_| fail("--max takes a number")),
            "--temp" => temperature = value("--temp").parse().unwrap_or_else(|_| fail("--temp takes a number")),
            "--seed" => seed = value("--seed").parse().unwrap_or_else(|_| fail("--seed takes a number")),
            "--raw" => raw = true,
            _ => words.push(a.clone()),
        }
    }
    if words.is_empty() {
        fail("usage: airt-cli chat [--session N] [--system TEXT] [--max N] [--temp T] [--seed N] [--raw] <message...>");
    }
    Request::Chat { session_id, prompt: words.join(" "), system, max_tokens, temperature, top_p: 0.95, seed, raw }
}

fn main() {
    let socket = std::env::var("AIRT_SOCKET").unwrap_or_else(|_| "/tmp/airtd.sock".into());
    let args: Vec<String> = std::env::args().skip(1).collect();

    let req = match args.first().map(String::as_str) {
        Some("ping") | None => Request::Ping,
        Some("stats") => Request::Stats,
        Some("gpu-check") => Request::GpuCheck,
        Some("load") => Request::LoadModel {
            path: args.get(1).cloned().unwrap_or_else(|| fail("usage: airt-cli load <model.gguf>")),
        },
        Some("chat") => chat_request(&args),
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

    match send(&socket, req) {
        // A chat's reply was streamed above; finish its line and summarise the turn.
        Response::ChatDone { session_id, prompt_tokens, reused_tokens, generated_tokens, total_tokens, stop, prefill_ms, generate_ms, tokens_per_second, .. } => {
            println!();
            println!(
                "[session {session_id}: {prompt_tokens} prompt tokens ({reused_tokens} reused) in {prefill_ms} ms, {generated_tokens} generated in {generate_ms} ms ({tokens_per_second:.2} tok/s), {total_tokens} in the session, stopped at {stop}]"
            );
        }
        Response::Error { message } => {
            println!("{}", serde_json::to_string_pretty(&Response::Error { message }).unwrap());
            std::process::exit(1);
        }
        resp => println!("{}", serde_json::to_string_pretty(&resp).unwrap()),
    }
}
