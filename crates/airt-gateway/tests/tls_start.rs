//! The gateway refuses to start with half of its TLS settings or with files it cannot use.

use std::process::Command;
use std::time::Duration;

fn data(name: &str) -> String {
    format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// Run the gateway with `env` (on a free loopback port, no keys): its exit code (None if it
/// was still running after two seconds, when it is killed) and what it printed.
fn run(env: &[(&str, String)]) -> (Option<i32>, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_airt-gateway"));
    cmd.env_clear().env("AIRT_GATEWAY_ADDR", "127.0.0.1:0").env("AIRT_GATEWAY_NO_AUTH", "1").env("AIRT_SOCKET", "/nonexistent/airt.sock");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped()).spawn().unwrap();
    let start = std::time::Instant::now();
    let code = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status.code().unwrap_or(-1));
        }
        if start.elapsed() > Duration::from_secs(2) {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let mut err = String::new();
    std::io::Read::read_to_string(child.stderr.as_mut().unwrap(), &mut err).unwrap();
    (code, err)
}

#[test]
fn half_of_the_tls_settings_is_refused() {
    let (code, err) = run(&[("AIRT_GATEWAY_TLS_CERT", data("ec-cert.pem"))]);
    assert_eq!(code, Some(1));
    assert!(err.contains("AIRT_GATEWAY_TLS_KEY is not"), "{err}");
    let (code, err) = run(&[("AIRT_GATEWAY_TLS_KEY", data("ec-key.pem"))]);
    assert_eq!(code, Some(1));
    assert!(err.contains("AIRT_GATEWAY_TLS_CERT is not"), "{err}");
}

#[test]
fn unusable_files_are_refused_without_showing_them() {
    let (code, err) = run(&[("AIRT_GATEWAY_TLS_CERT", data("ec-cert.pem")), ("AIRT_GATEWAY_TLS_KEY", data("rsa-key.pem"))]);
    assert_eq!(code, Some(1));
    assert!(err.contains("TLS: ") && !err.contains("BEGIN"), "{err}");
    let (code, err) = run(&[("AIRT_GATEWAY_TLS_CERT", data("ec-cert.pem")), ("AIRT_GATEWAY_TLS_KEY", data("nothing.pem"))]);
    assert_eq!(code, Some(1));
    assert!(err.contains("nothing.pem"), "{err}");
}

#[test]
fn both_settings_start_https() {
    // It keeps running (killed after two seconds) and says it listens on https://.
    let (code, err) = run(&[("AIRT_GATEWAY_TLS_CERT", data("ec-cert.pem")), ("AIRT_GATEWAY_TLS_KEY", data("ec-key.pem"))]);
    assert_eq!(code, None, "{err}");
    assert!(err.contains("listening on https://127.0.0.1:"), "{err}");
    // Neither: plain HTTP as before.
    let (code, err) = run(&[]);
    assert_eq!(code, None, "{err}");
    assert!(err.contains("listening on http://127.0.0.1:") && err.contains("(no TLS)"), "{err}");
}
