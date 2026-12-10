//! One fetch through the checking egress proxy, with a real browser:
//!
//! `cargo run --release --no-default-features -p airt-sandbox --example fetch -- --allow example.com https://example.com/`
//!
//! Options: `--allow DOMAIN` (repeat it), `--bytes N` (bytes of the page shown, default
//! 400), `--timeout SECONDS` (default 30).

use airt_sandbox::{Capability, HardenedBrowserSpec, SessionPolicy};
use std::time::Duration;

fn main() {
    let mut allowed = Vec::new();
    let (mut bytes, mut secs, mut url) = (400usize, 30u64, None);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--allow" => allowed.extend(args.next()),
            "--bytes" => bytes = args.next().and_then(|v| v.parse().ok()).unwrap_or(bytes),
            "--timeout" => secs = args.next().and_then(|v| v.parse().ok()).unwrap_or(secs),
            _ => url = Some(a),
        }
    }
    let Some(url) = url else {
        eprintln!("usage: fetch [--allow DOMAIN]... [--bytes N] [--timeout SECONDS] URL");
        std::process::exit(2);
    };
    let mut policy = SessionPolicy::default();
    policy.grant(Capability::BrowserNavigate { allowed_domains: allowed });

    let Some(bin) = HardenedBrowserSpec::detect_binary() else {
        eprintln!("no Chrome or Chromium found");
        std::process::exit(1);
    };
    let dir = std::env::temp_dir().join(format!("airt-fetch-example-{}", std::process::id()));
    let spec = HardenedBrowserSpec { chromium_bin: bin, session_profile_dir: dir, max_memory_mb: 512, egress_proxy: None };

    let t = std::time::Instant::now();
    let fetch = match spec.fetch_page(&policy, &url, 1 << 20, Duration::from_secs(secs)) {
        Ok(f) => f,
        Err(e) => {
            println!("refused before launch: {e}");
            std::process::exit(1);
        }
    };
    println!("sandbox mode: {}", fetch.sandbox_mode);
    println!("proxy decisions ({}):", fetch.decisions.len());
    for d in &fetch.decisions {
        let addr = d.addr.map(|a| a.to_string()).unwrap_or_else(|| "-".into());
        let port = d.port.map(|p| p.to_string()).unwrap_or_else(|| "-".into());
        let verdict = if d.allowed { "ALLOW" } else { "DENY " };
        println!("  {verdict} {} {}:{port} -> {addr}  ({})", d.method, d.host, d.reason);
    }
    match fetch.dom {
        Ok(dom) => {
            let mut end = bytes.min(dom.len());
            while !dom.is_char_boundary(end) {
                end -= 1;
            }
            println!("page: {} bytes in {:.1} s; first {end}:\n{}", dom.len(), t.elapsed().as_secs_f32(), &dom[..end]);
        }
        Err(e) => {
            println!("page not loaded ({:.1} s): {e}", t.elapsed().as_secs_f32());
            std::process::exit(1);
        }
    }
}
