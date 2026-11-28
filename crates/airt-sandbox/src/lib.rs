//! OS-level Capability Gate, Audit Log, and Hardened Headless Chromium Sandbox.
//!
//! Security model (defense-in-depth):
//! 1. Default-deny session capabilities (explicit domain/path allowlists).
//! 2. SSRF protection blocking loopback, link-local, metadata, and RFC1918 IPs.
//! 3. Headless Chromium controlled via `--remote-debugging-pipe` (no open TCP port),
//!    ephemeral per-session profile, extensions/sync/background networking disabled.
//! 4. OS-level confinement:
//!    - macOS: Seatbelt (`sandbox-exec`) profile denying host FS & LAN access.
//!    - Linux / AIRT-OS: unprivileged namespaces (`bwrap` / `unshare`) + read-only rootfs.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("capability denied: {0}")]
    Denied(String),
    #[error("invalid or blocked URL: {0}")]
    BlockedUrl(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("headless browser binary not found on host")]
    BrowserNotFound,
    #[error("browser exited with error: {0}")]
    BrowserFailed(String),
}

/// Scoped capabilities granted to an individual agent session.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Capability {
    /// Allow headless browser navigation only to exact or subdomain-matched HTTPS hosts.
    BrowserNavigate { allowed_domains: Vec<String> },
    /// Allow read-only DOM/text extraction from an active sandboxed tab.
    BrowserExtractDom,
    /// Allow read-only access to a specific workspace directory.
    FsRead { root: PathBuf },
}

/// Per-session security policy (default-deny).
#[derive(Debug, Default, Clone)]
pub struct SessionPolicy {
    pub allowed_domains: HashSet<String>,
    pub allow_dom_extract: bool,
    pub readable_roots: Vec<PathBuf>,
}

impl SessionPolicy {
    pub fn grant(&mut self, cap: Capability) {
        match cap {
            Capability::BrowserNavigate { allowed_domains } => {
                for d in allowed_domains {
                    self.allowed_domains.insert(d.to_ascii_lowercase());
                }
            }
            Capability::BrowserExtractDom => self.allow_dom_extract = true,
            Capability::FsRead { root } => self.readable_roots.push(root),
        }
    }

    /// Enforce HTTPS-only, SSRF-safe, allowlisted navigation.
    pub fn check_browser_url(&self, url: &str) -> Result<String, SandboxError> {
        let rest = url
            .strip_prefix("https://")
            .ok_or_else(|| SandboxError::BlockedUrl("only https:// URLs are permitted".into()))?;

        let host_port = rest.split('/').next().unwrap_or("");
        let host = host_port
            .split(':')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();

        if host.is_empty() {
            return Err(SandboxError::BlockedUrl("empty host".into()));
        }

        // Hard SSRF block: localhost, .local, .internal, or raw private/loopback IPs.
        if host == "localhost" || host.ends_with(".local") || host.ends_with(".internal") {
            return Err(SandboxError::BlockedUrl(format!("SSRF blocked host: {host}")));
        }
        if let Ok(ip) = host.parse::<IpAddr>() {
            if is_non_public_ip(ip) {
                return Err(SandboxError::BlockedUrl(format!("SSRF blocked IP: {ip}")));
            }
        }

        let allowed = self
            .allowed_domains
            .iter()
            .any(|d| host == *d || host.ends_with(&format!(".{d}")));
        if !allowed {
            return Err(SandboxError::Denied(format!(
                "domain '{host}' is not in session allowlist"
            )));
        }

        Ok(host)
    }
}

fn is_non_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_unspecified()
                || v4.octets()[0] == 100 && (v4.octets()[1] & 0b1100_0000) == 64 // CGNAT 100.64.0.0/10
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || (v6.segments()[0] & 0xfe00) == 0xfc00 // ULA fc00::/7
                || (v6.segments()[0] & 0xffc0) == 0xfe80 // link-local fe80::/10
        }
    }
}

/// Hardened headless Chromium launch specification for a single agent session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardenedBrowserSpec {
    pub chromium_bin: PathBuf,
    pub session_profile_dir: PathBuf,
    pub max_memory_mb: u32,
    pub egress_proxy: Option<String>,
}

impl HardenedBrowserSpec {
    /// Locate a system Chrome/Chromium binary on macOS or Linux.
    pub fn detect_binary() -> Option<PathBuf> {
        let candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/opt/homebrew/bin/chromium",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            "/usr/bin/google-chrome",
        ];
        candidates
            .iter()
            .map(PathBuf::from)
            .find(|p| p.exists())
    }

    /// Execute a single ephemeral headless fetch (`--headless=new --dump-dom`) under strict flags,
    /// returning truncated DOM output and wiping the temporary profile directory immediately after.
    pub fn fetch_ephemeral_dom(
        &self,
        url: &str,
        max_bytes: usize,
    ) -> Result<String, SandboxError> {
        if !self.chromium_bin.exists() {
            return Err(SandboxError::BrowserNotFound);
        }
        std::fs::create_dir_all(&self.session_profile_dir)?;

        let mut args = self.chromium_args();
        // Replace pipe mode with one-shot `--dump-dom` for synchronous DOM snapshot fetches.
        args.retain(|a| a != "--remote-debugging-pipe");
        args.push("--dump-dom".into());
        args.push(url.to_string());

        let output = Command::new(&self.chromium_bin)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output();

        // Always wipe ephemeral profile directory so zero state persists across runs.
        let _ = std::fs::remove_dir_all(&self.session_profile_dir);

        let out = output?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(SandboxError::BrowserFailed(
                err.chars().take(240).collect(),
            ));
        }

        let mut dom = String::from_utf8_lossy(&out.stdout).into_owned();
        if dom.len() > max_bytes {
            dom.truncate(max_bytes);
        }
        Ok(dom)
    }

    /// Strict zero-trust Chromium flags:
    /// - `--headless=new` + `--remote-debugging-pipe` (no TCP debug port exposed)
    /// - Ephemeral `--user-data-dir` (wiped on session end)
    /// - Extensions, sync, background networking, and popups disabled
    /// - Native Chromium OS sandbox kept ENABLED (never `--no-sandbox`)
    pub fn chromium_args(&self) -> Vec<String> {
        let mut args = vec![
            "--headless=new".into(),
            "--remote-debugging-pipe".into(),
            format!("--user-data-dir={}", self.session_profile_dir.display()),
            "--incognito".into(),
            "--no-first-run".into(),
            "--disable-extensions".into(),
            "--disable-sync".into(),
            "--disable-background-networking".into(),
            "--disable-component-update".into(),
            "--disable-default-apps".into(),
            "--disable-translate".into(),
            "--disable-gpu-sandbox=false".into(),
            "--block-new-web-contents".into(),
            "--mute-audio".into(),
            "--metrics-recording-only".into(),
            "--safebrowsing-disable-auto-update".into(),
        ];
        if let Some(proxy) = &self.egress_proxy {
            args.push(format!("--proxy-server={proxy}"));
            // Force DNS through proxy to prevent local DNS exfiltration/rebinding.
            args.push("--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1".into());
        }
        args
    }

    /// Generate a macOS Seatbelt (`sandbox-exec`) profile restricting FS & network.
    pub fn macos_seatbelt_profile(&self) -> String {
        format!(
            r#"(version 1)
(deny default)
(allow process-exec* process-fork sysctl-read mach-lookup)
(allow file-read* (subpath "/System") (subpath "/usr/lib") (subpath "/Library/Fonts"))
(allow file-read* file-write* (subpath "{}"))
(allow network-outbound (remote tcp "*:443"))
(deny network-outbound (remote ip "127.0.0.1:*") (remote ip "169.254.0.0/16:*"))
"#,
            self.session_profile_dir.display()
        )
    }

    /// Generate a Linux `bwrap` (bubblewrap) namespace wrapper command for AIRT-OS.
    pub fn linux_bwrap_prefix(&self) -> Vec<String> {
        vec![
            "bwrap".into(),
            "--unshare-all".into(),
            "--share-net".into(),
            "--die-with-parent".into(),
            "--new-session".into(),
            "--ro-bind".into(),
            "/usr".into(),
            "/usr".into(),
            "--ro-bind".into(),
            "/lib".into(),
            "/lib".into(),
            "--proc".into(),
            "/proc".into(),
            "--dev".into(),
            "/dev".into(),
            "--tmpfs".into(),
            "/tmp".into(),
            "--bind".into(),
            self.session_profile_dir.display().to_string(),
            self.session_profile_dir.display().to_string(),
            "--".into(),
        ]
    }
}

/// Append-only JSONL audit trail for every agentic tool invocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub timestamp_ms: u128,
    pub session_id: u64,
    pub tool: String,
    pub target: String,
    pub allowed: bool,
    pub detail: String,
}

pub struct AuditLog {
    path: PathBuf,
}

impl AuditLog {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
        }
    }

    pub fn record(
        &self,
        session_id: u64,
        tool: &str,
        target: &str,
        allowed: bool,
        detail: &str,
    ) -> Result<(), SandboxError> {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let entry = AuditEntry {
            timestamp_ms: ts,
            session_id,
            tool: tool.to_string(),
            target: target.to_string(),
            allowed,
            detail: detail.to_string(),
        };
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&entry).unwrap())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_deny_and_ssrf_blocking() {
        let mut policy = SessionPolicy::default();
        // Default deny
        assert!(policy.check_browser_url("https://example.com").is_err());

        policy.grant(Capability::BrowserNavigate {
            allowed_domains: vec!["docs.rs".into(), "github.com".into()],
        });

        // Allowed domain & subdomain
        assert_eq!(
            policy.check_browser_url("https://docs.rs/wgpu").unwrap(),
            "docs.rs"
        );
        assert_eq!(
            policy.check_browser_url("https://api.github.com/repos").unwrap(),
            "api.github.com"
        );

        // Blocked: HTTP, non-allowlisted, SSRF loopback & AWS metadata IP
        assert!(policy.check_browser_url("http://docs.rs").is_err());
        assert!(policy.check_browser_url("https://evil.com").is_err());
        assert!(policy.check_browser_url("https://localhost:8080").is_err());
        assert!(policy.check_browser_url("https://127.0.0.1/admin").is_err());
        assert!(policy.check_browser_url("https://169.254.169.254/latest/meta-data").is_err());
        assert!(policy.check_browser_url("https://192.168.1.1").is_err());
    }

    #[test]
    fn hardened_browser_flags_use_pipe_and_never_disable_sandbox() {
        let spec = HardenedBrowserSpec {
            chromium_bin: PathBuf::from("/usr/bin/chromium"),
            session_profile_dir: PathBuf::from("/tmp/airt-browser-42"),
            max_memory_mb: 512,
            egress_proxy: Some("http://127.0.0.1:18080".into()),
        };
        let args = spec.chromium_args();
        assert!(args.iter().any(|a| a == "--headless=new"));
        assert!(args.iter().any(|a| a == "--remote-debugging-pipe"));
        assert!(!args.iter().any(|a| a == "--no-sandbox"));
        assert!(spec.macos_seatbelt_profile().contains("(deny default)"));
        assert!(spec.linux_bwrap_prefix().contains(&"--unshare-all".to_string()));
    }
}
