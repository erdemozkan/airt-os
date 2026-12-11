//! airt-gateway: an OpenAI-style HTTP API (`/v1/chat/completions`, `/v1/models`, `/health`)
//! in front of airtd, with access keys and limits per key. Every chat is stateless: the
//! client sends the whole conversation, airtd runs it in a session of its own and closes it.

mod api;
mod http;
mod keys;
mod server;

use server::{Auth, Config, Gateway};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::time::Duration;

/// Print `message` and end the gateway.
fn die(message: &str) -> ! {
    eprintln!("airt-gateway: {message}");
    std::process::exit(1);
}

/// `name` from the environment as a number, else `default` (with a warning if it is set but not a number).
fn env_number<T: std::str::FromStr + std::fmt::Display + Copy>(name: &str, default: T) -> T {
    match std::env::var(name) {
        Ok(v) => v.trim().parse().unwrap_or_else(|_| {
            eprintln!("airt-gateway: {name}={v} is not a number; using {default}");
            default
        }),
        Err(_) => default,
    }
}

/// Who may use the API: the keys file, or no key on a loopback address when asked for.
fn auth(addr: &SocketAddr) -> Auth {
    let keys = std::env::var_os("AIRT_GATEWAY_KEYS").filter(|v| !v.is_empty()).map(PathBuf::from);
    let no_auth = std::env::var("AIRT_GATEWAY_NO_AUTH").is_ok_and(|v| v == "1");
    match keys {
        Some(path) => {
            if no_auth {
                eprintln!("airt-gateway: AIRT_GATEWAY_KEYS is set, so AIRT_GATEWAY_NO_AUTH=1 is ignored");
            }
            let keys = keys::load_keys(&path).unwrap_or_else(|e| die(&format!("AIRT_GATEWAY_KEYS: {e}")));
            eprintln!("airt-gateway: {} access key(s) from {}", keys.len(), path.display());
            Auth::Keys(keys)
        }
        None if no_auth && addr.ip().is_loopback() => {
            eprintln!("airt-gateway: WARNING: no access keys (AIRT_GATEWAY_NO_AUTH=1): anyone who can reach {addr} may use the model");
            Auth::Open
        }
        None if no_auth => die(&format!("AIRT_GATEWAY_NO_AUTH=1 is only allowed on a loopback address, not {addr}; set AIRT_GATEWAY_KEYS")),
        None => die("no access keys: set AIRT_GATEWAY_KEYS to a key file (one key per line, mode 600), or AIRT_GATEWAY_NO_AUTH=1 with a loopback AIRT_GATEWAY_ADDR"),
    }
}

fn main() {
    let addr_text = std::env::var("AIRT_GATEWAY_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".into());
    let addr: SocketAddr = addr_text.parse().unwrap_or_else(|_| die(&format!("AIRT_GATEWAY_ADDR={addr_text} is not an address and port such as 127.0.0.1:8080")));
    let auth = auth(&addr);
    let cfg = Config {
        socket: None,
        max_connections: env_number("AIRT_GATEWAY_MAX_CONNECTIONS", 32usize).max(1),
        max_body: env_number("AIRT_GATEWAY_MAX_BODY", 1usize << 20),
        head_timeout: Duration::from_secs(10),
        body_timeout: Duration::from_secs(30),
        idle_timeout: Duration::from_secs(15),
        write_timeout: Duration::from_secs(30),
        daemon_timeout: Duration::from_secs(600),
        default_max_tokens: env_number("AIRT_GATEWAY_MAX_TOKENS", 1024u32).max(1),
        limits: keys::Limits {
            concurrency: env_number("AIRT_GATEWAY_KEY_CONCURRENCY", 2usize).max(1),
            rpm: env_number("AIRT_GATEWAY_KEY_RPM", 60u32),
            generations: env_number("AIRT_GATEWAY_MAX_GENERATIONS", 4usize).max(1),
        },
    };
    let listener = TcpListener::bind(addr).unwrap_or_else(|e| die(&format!("cannot listen on {addr}: {e}")));
    let gw = Gateway::new(cfg, auth);
    match gw.model_name() {
        Ok(name) => eprintln!("airt-gateway: airtd serves {name}"),
        Err(e) => eprintln!("airt-gateway: airtd does not answer yet ({}); /health says 503 until it does", e.message),
    }
    let local = listener.local_addr().map_or(addr_text, |a| a.to_string());
    eprintln!("airt-gateway v{} listening on http://{local} (no TLS)", env!("CARGO_PKG_VERSION"));
    server::serve(listener, gw);
}
