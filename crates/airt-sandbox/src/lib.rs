//! Capability gate, audit log and headless Chromium fetches for agent sessions.
//!
//! What this crate does:
//! 1. Default-deny session capabilities (explicit domain and path allowlists).
//! 2. A strict check of every navigation URL: `https://` only, the host parsed on its own
//!    (no user info, no percent-encoding, no IP addresses in any notation, no local names)
//!    and matched against the session's allowlist.
//! 3. A checking egress proxy ([`EgressProxy`], one per fetch on 127.0.0.1): `CONNECT` to
//!    port 443 of allowed names only, resolved by the proxy, refused when any address is
//!    not public, connected to the checked address. Redirects and sub-resources pass the
//!    same check; every decision is recorded.
//! 4. Chromium flags: `--headless=new`, no TCP debug port, an ephemeral profile, Chromium's
//!    own sandbox left on, and no direct network egress: all traffic (loopback included)
//!    goes to the egress proxy, or nowhere when there is none.
//!    [`HardenedBrowserSpec::fetch_page`] runs the whole path: URL check, proxy, browser.
//! 5. No OS confinement is applied: on macOS `sandbox-exec` breaks Chromium's own sandbox,
//!    and the Linux `bwrap` prefix is generated but not used or tested.
//!    [`HardenedBrowserSpec::sandbox_mode`] says what is actually applied.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{DirBuilder, OpenOptions};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use thiserror::Error;

mod egress;
pub use egress::{EgressProxy, ProxyDecision, ProxyLimits};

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

/// Names that lead to the local machine or network, with all their subdomains.
const LOCAL_NAMES: &[&str] = &[
    "localhost", "localdomain", "local", "internal", "intranet", "lan", "home", "corp", "private", "arpa",
];

/// Longest URL accepted.
const MAX_URL_LEN: usize = 8192;

impl SessionPolicy {
    pub fn grant(&mut self, cap: Capability) {
        match cap {
            Capability::BrowserNavigate { allowed_domains } => {
                for d in allowed_domains {
                    let d = d.to_ascii_lowercase();
                    let d = d.strip_suffix('.').unwrap_or(&d);
                    if !d.is_empty() {
                        self.allowed_domains.insert(d.to_string());
                    }
                }
            }
            Capability::BrowserExtractDom => self.allow_dom_extract = true,
            Capability::FsRead { root } => self.readable_roots.push(root),
        }
    }

    /// Check a navigation URL: `https://` only, a host name that is not local and not an IP
    /// address, and on the session's allowlist (the name itself or a subdomain of it).
    /// Returns the host in normal form (lower case, no trailing dot, no port).
    ///
    /// This checks the name only. What it resolves to and where redirects lead are not seen
    /// here: the egress proxy ([`EgressProxy`]) checks those.
    pub fn check_browser_url(&self, url: &str) -> Result<String, SandboxError> {
        let host = parse_https_host(url)?;
        self.check_host(&host)?;
        Ok(host)
    }

    /// A host in normal form (from `parse_authority`): not a local name, and on the
    /// allowlist. The URL check and the egress proxy's CONNECT check both end here.
    pub(crate) fn check_host(&self, host: &str) -> Result<(), SandboxError> {
        if LOCAL_NAMES.iter().any(|n| host == *n || host.ends_with(&format!(".{n}"))) {
            return Err(SandboxError::BlockedUrl(format!("SSRF blocked host: {host}")));
        }
        let allowed = self.allowed_domains.iter().any(|d| {
            host == d || host.strip_suffix(d.as_str()).is_some_and(|p| p.ends_with('.'))
        });
        if !allowed {
            return Err(SandboxError::Denied(format!(
                "domain '{host}' is not in session allowlist"
            )));
        }
        Ok(())
    }
}

fn blocked(msg: impl Into<String>) -> SandboxError {
    SandboxError::BlockedUrl(msg.into())
}

/// The error for a host that is an IP address.
fn ip_host_error(ip: IpAddr) -> SandboxError {
    if is_non_public_ip(ip) {
        blocked(format!("SSRF blocked IP: {ip}"))
    } else {
        blocked(format!("IP address hosts are not permitted ({ip}): name an allowed domain"))
    }
}

/// A port: 1 to 5 digits, 1..=65535.
fn parse_port(p: &str) -> Result<u16, SandboxError> {
    if p.is_empty() || p.len() > 5 || !p.bytes().all(|b| b.is_ascii_digit()) {
        return Err(blocked("malformed port"));
    }
    match p.parse::<u16>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(blocked("malformed port")),
    }
}

/// The host of an `https://` URL, in lower case without a trailing dot (see `parse_authority`).
fn parse_https_host(url: &str) -> Result<String, SandboxError> {
    if url.len() > MAX_URL_LEN {
        return Err(blocked("URL too long"));
    }
    // Browsers drop tabs and newlines and read `\` as `/`: none of them is accepted.
    if url.chars().any(|c| c.is_control() || c.is_whitespace() || c == '\\') {
        return Err(blocked("URL contains whitespace, control characters or a backslash"));
    }
    let rest = match url.get(..8) {
        Some(scheme) if scheme.eq_ignore_ascii_case("https://") => &url[8..],
        _ => return Err(blocked("only https:// URLs are permitted")),
    };
    let authority = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
    let (host, port) = parse_authority(authority)?;
    // The egress proxy opens tunnels to port 443 only: say so here, before anything starts.
    if port.is_some_and(|p| p != 443) {
        return Err(blocked("only port 443 is permitted"));
    }
    Ok(host)
}

/// The host (lower case, no trailing dot) and port of a `host[:port]` authority. Refuses
/// anything a browser could read differently from this parser, and every IP address host.
pub(crate) fn parse_authority(authority: &str) -> Result<(String, Option<u16>), SandboxError> {
    if authority.len() > MAX_URL_LEN {
        return Err(blocked("authority too long"));
    }
    if authority.chars().any(|c| c.is_control() || c.is_whitespace() || c == '\\') {
        return Err(blocked("host contains whitespace, control characters or a backslash"));
    }
    if authority.is_empty() {
        return Err(blocked("empty host"));
    }
    if authority.contains('@') {
        return Err(blocked("user names or passwords in URLs are not permitted"));
    }
    if authority.contains('%') {
        return Err(blocked("percent-encoding in the host is not permitted"));
    }
    if !authority.is_ascii() {
        return Err(blocked("non-ASCII host names must be written in punycode (xn--)"));
    }

    if let Some(r) = authority.strip_prefix('[') {
        let close = r.find(']').ok_or_else(|| blocked("malformed IPv6 address"))?;
        let after = &r[close + 1..];
        if !after.is_empty() {
            parse_port(after.strip_prefix(':').ok_or_else(|| blocked("malformed port"))?)?;
        }
        let ip: Ipv6Addr = r[..close].parse().map_err(|_| blocked("malformed IPv6 address"))?;
        return Err(ip_host_error(IpAddr::V6(ip)));
    }

    let (host, port) = match authority.split_once(':') {
        Some((h, p)) => (h, Some(parse_port(p)?)),
        None => (authority, None),
    };
    let mut host = host.to_ascii_lowercase();
    if host.ends_with('.') {
        host.pop();
    }
    if host.is_empty() {
        return Err(blocked("empty host"));
    }
    if host.len() > 253 {
        return Err(blocked("host name too long"));
    }
    for label in host.split('.') {
        if label.is_empty() {
            return Err(blocked("empty label in host name"));
        }
        if label.len() > 63 {
            return Err(blocked("label in host name too long"));
        }
        if !label.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
            return Err(blocked("host names may contain only letters, digits, '-' and '.'"));
        }
        if label.starts_with('-') || label.ends_with('-') {
            return Err(blocked("a label in the host name starts or ends with '-'"));
        }
    }
    // A host whose last label is a number is an IPv4 address to a browser, in any of its
    // notations (decimal, octal, hex, fewer than four parts): none is interpreted here.
    let last = host.rsplit('.').next().unwrap_or("");
    let numeric = last.bytes().all(|b| b.is_ascii_digit())
        || last.strip_prefix("0x").is_some_and(|h| h.bytes().all(|b| b.is_ascii_hexdigit()));
    if numeric {
        return Err(match host.parse::<Ipv4Addr>() {
            Ok(ip) => ip_host_error(IpAddr::V4(ip)),
            Err(_) => blocked(format!("numeric host '{host}' (an IPv4 address) is not permitted")),
        });
    }
    Ok((host, port))
}

/// Whether `ip` is anything other than a public unicast address: loopback, private,
/// shared (CGNAT), link-local, this-network, multicast, broadcast, reserved, documentation
/// and benchmark ranges, and IPv6 forms that carry an IPv4 address or lead to one.
fn is_non_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, c, _] = v4.octets();
            a == 0                                   // 0.0.0.0/8 this network
                || a == 10                           // 10.0.0.0/8
                || a == 127                          // 127.0.0.0/8 loopback
                || (a == 100 && (b & 0xc0) == 64)    // 100.64.0.0/10 shared (CGNAT)
                || (a == 169 && b == 254)            // 169.254.0.0/16 link-local
                || (a == 172 && (b & 0xf0) == 16)    // 172.16.0.0/12
                || (a == 192 && b == 168)            // 192.168.0.0/16
                || (a == 192 && b == 0 && c == 0)    // 192.0.0.0/24 protocol assignments
                || (a == 192 && b == 0 && c == 2)    // 192.0.2.0/24 documentation
                || (a == 198 && (b & 0xfe) == 18)    // 198.18.0.0/15 benchmarking
                || (a == 198 && b == 51 && c == 100) // 198.51.100.0/24 documentation
                || (a == 203 && b == 0 && c == 113)  // 203.0.113.0/24 documentation
                || a >= 224 // 224.0.0.0/4 multicast, 240.0.0.0/4 reserved, broadcast
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_non_public_ip(IpAddr::V4(v4)); // ::ffff:0:0/96
            }
            s[..6] == [0; 6]                                    // ::/96 compatible, ::1, ::
                || (s[0] == 0x64 && s[1] == 0xff9b)             // 64:ff9b::/96, 64:ff9b:1::/48 NAT64
                || (s[0] == 0x100 && s[1..4] == [0; 3])         // 100::/64 discard
                || (s[0] == 0x2001 && s[1] < 0x200)             // 2001::/23 IETF (Teredo among them)
                || (s[0] == 0x2001 && s[1] == 0xdb8)            // 2001:db8::/32 documentation
                || s[0] == 0x2002                               // 2002::/16 6to4
                || (s[0] & 0xfe00) == 0xfc00                    // fc00::/7 unique local
                || (s[0] & 0xffc0) == 0xfe80                    // fe80::/10 link-local
                || (s[0] & 0xffc0) == 0xfec0                    // fec0::/10 site-local
                || (s[0] & 0xff00) == 0xff00                    // ff00::/8 multicast
                || s[0] == 0x3fff && s[1] < 0x1000              // 3fff::/20 documentation
        }
    }
}

/// The proxy Chromium is pointed at when no egress proxy is configured: a name under the
/// reserved `.invalid` domain that never resolves, so every request fails.
pub const NO_EGRESS_PROXY: &str = "http://no-egress.invalid:1";

/// Default time limit for one `fetch_ephemeral_dom` run.
pub const DEFAULT_FETCH_TIMEOUT: Duration = Duration::from_secs(30);

/// The result of [`HardenedBrowserSpec::fetch_page`].
#[derive(Debug)]
pub struct PageFetch {
    /// The URL's host, as the URL check returned it.
    pub host: String,
    pub sandbox_mode: String,
    /// The page's DOM (at most the byte limit), or why there is none.
    pub dom: Result<String, SandboxError>,
    /// Every decision of the egress proxy, in order.
    pub decisions: Vec<ProxyDecision>,
}

/// Hardened headless Chromium launch specification for a single agent session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardenedBrowserSpec {
    pub chromium_bin: PathBuf,
    pub session_profile_dir: PathBuf,
    /// Memory for each browser process, in MiB (0: no limit). Enforced on Linux only: every
    /// process the fetch starts gets `RLIMIT_DATA` of this size (its private writable memory;
    /// a limit per process, not for the browser in all; `RLIMIT_AS` is not used, as Chromium
    /// reserves far more address space than it uses). Not enforced on macOS, which has no
    /// working per-process memory limit for this (`RLIMIT_DATA` and `RLIMIT_AS` do not hold
    /// for `mmap`). `sandbox_mode` says which applies.
    pub max_memory_mb: u32,
    /// The only way out to the network, as `http://127.0.0.1:PORT` (an [`EgressProxy`];
    /// `fetch_page` starts one and sets this). `None`: the browser has no network at all.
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

    /// The confinement actually applied by `fetch_ephemeral_dom`, for logs and replies.
    pub fn sandbox_mode(&self) -> String {
        let egress = match &self.egress_proxy {
            Some(p) => format!("egress only through proxy {p}"),
            None => "no network egress (no proxy configured)".to_string(),
        };
        // On macOS `sandbox-exec` around Chromium stops Chromium's own sandbox from starting
        // (see `macos_seatbelt_profile`); `bwrap` is not applied either.
        format!("chromium own sandbox, no debug port, {egress}; {}; no OS confinement profile applied", self.memory_mode())
    }

    /// The memory limit a fetch applies, as `sandbox_mode` reports it.
    fn memory_mode(&self) -> String {
        match self.memory_limit_bytes() {
            None if self.max_memory_mb == 0 => "no memory limit".to_string(),
            None => format!("memory limit {} MiB not enforced on this OS", self.max_memory_mb),
            Some(_) => format!("RLIMIT_DATA {} MiB per browser process", self.max_memory_mb),
        }
    }

    /// The `RLIMIT_DATA` a fetch sets on the browser, where it can be enforced (Linux).
    fn memory_limit_bytes(&self) -> Option<u64> {
        (cfg!(target_os = "linux") && self.max_memory_mb > 0).then(|| u64::from(self.max_memory_mb) << 20)
    }

    /// One headless fetch (`--headless=new --dump-dom`) with the flags of `chromium_args`,
    /// killed after `DEFAULT_FETCH_TIMEOUT`. Returns at most `max_bytes` of the page (cut at
    /// a character boundary), or an error when Chromium reports that the page did not load,
    /// and removes the temporary profile directory afterwards. No URL check and no proxy of
    /// its own: `fetch_page` adds those.
    pub fn fetch_ephemeral_dom(
        &self,
        url: &str,
        max_bytes: usize,
    ) -> Result<String, SandboxError> {
        self.fetch_ephemeral_dom_with_timeout(url, max_bytes, DEFAULT_FETCH_TIMEOUT)
    }

    /// `fetch_ephemeral_dom` with its own time limit.
    pub fn fetch_ephemeral_dom_with_timeout(
        &self,
        url: &str,
        max_bytes: usize,
        timeout: Duration,
    ) -> Result<String, SandboxError> {
        self.dump_dom(url, max_bytes, timeout, &[])
    }

    /// The whole fetch path for one URL: the URL check, a checking egress proxy for
    /// `policy` (see [`EgressProxy`]), the browser pointed at it, the proxy stopped.
    /// `egress_proxy` of `self` is replaced by that proxy. A URL that fails the check is
    /// refused before anything starts; after that the result carries the proxy's decisions
    /// whether the page loaded or not.
    pub fn fetch_page(
        &self,
        policy: &SessionPolicy,
        url: &str,
        max_bytes: usize,
        timeout: Duration,
    ) -> Result<PageFetch, SandboxError> {
        let host = policy.check_browser_url(url)?;
        let proxy = EgressProxy::start(policy)?;
        Ok(self.fetch_through(proxy, host, url, max_bytes, timeout, &[]))
    }

    /// `fetch_page` with a proxy already started and extra browser flags (tests).
    pub(crate) fn fetch_through(
        &self,
        proxy: EgressProxy,
        host: String,
        url: &str,
        max_bytes: usize,
        timeout: Duration,
        extra: &[String],
    ) -> PageFetch {
        let mut spec = self.clone();
        spec.egress_proxy = Some(proxy.proxy_url());
        let sandbox_mode = spec.sandbox_mode();
        let dom = spec.dump_dom(url, max_bytes, timeout, extra);
        let decisions = proxy.stop();
        PageFetch { host, sandbox_mode, dom, decisions }
    }

    fn dump_dom(
        &self,
        url: &str,
        max_bytes: usize,
        timeout: Duration,
        extra: &[String],
    ) -> Result<String, SandboxError> {
        if !self.chromium_bin.exists() {
            return Err(SandboxError::BrowserNotFound);
        }
        // A fresh directory only this user can enter; an existing one (left over, or put
        // there by someone else) is removed first, and creation fails if that is not possible.
        let dir = &self.session_profile_dir;
        let _ = std::fs::remove_dir_all(dir);
        if let Some(parent) = dir.parent() {
            std::fs::create_dir_all(parent)?;
        }
        DirBuilder::new().mode(0o700).create(dir)?;

        let mut args = self.chromium_args();
        // One-shot `--dump-dom` instead of pipe control.
        args.retain(|a| a != "--remote-debugging-pipe");
        args.extend(extra.iter().cloned());
        args.push("--dump-dom".into());
        args.push(url.to_string());

        let result = run_limited(&self.chromium_bin, &args, max_bytes, 64 * 1024, timeout, self.memory_limit_bytes());
        let _ = std::fs::remove_dir_all(dir);
        let run = result?;

        if run.timed_out {
            return Err(SandboxError::BrowserFailed(format!(
                "no result within {} s",
                timeout.as_secs_f32()
            )));
        }
        let err = String::from_utf8_lossy(&run.stderr);
        // Chromium exits with 0 when the page does not load, and says so on stderr.
        if let Some(line) = err.lines().find(|l| l.contains("Page load failed")) {
            let what = line.rsplit("] ").next().unwrap_or(line);
            return Err(SandboxError::BrowserFailed(what.chars().take(240).collect()));
        }
        if !run.success {
            let tail: Vec<char> = err.chars().rev().take(240).collect();
            return Err(SandboxError::BrowserFailed(tail.into_iter().rev().collect()));
        }
        let mut dom = String::from_utf8_lossy(&run.stdout).into_owned();
        truncate_at_char_boundary(&mut dom, max_bytes);
        Ok(dom)
    }

    /// Chromium flags (each checked against Chrome 159 with `fetch_page`, a NetLog and the
    /// proxy's decisions):
    /// - `--headless=new` + `--remote-debugging-pipe` (no TCP debug port)
    /// - an ephemeral `--user-data-dir`, no access to the macOS Keychain
    /// - extensions, sync, background networking, pings, network time queries and new
    ///   windows disabled. Chrome still tries some Google hosts (accounts, search, gstatic):
    ///   those reach the proxy as CONNECTs and are refused there.
    /// - Chromium's own sandbox left on: no flag here turns any sandbox off
    /// - no direct egress: all traffic, loopback included, goes to `egress_proxy`, and
    ///   every name lookup in the browser fails (the local proxy's address is excluded).
    ///   Without a proxy, the proxy is `NO_EGRESS_PROXY`, which never resolves, so the
    ///   browser reaches nothing. QUIC is off, and WebRTC gets no UDP sockets.
    pub fn chromium_args(&self) -> Vec<String> {
        let mut args: Vec<String> = vec![
            "--headless=new".into(),
            "--remote-debugging-pipe".into(),
            format!("--user-data-dir={}", self.session_profile_dir.display()),
            "--incognito".into(),
            "--no-first-run".into(),
            "--use-mock-keychain".into(),
            "--disable-extensions".into(),
            "--disable-sync".into(),
            "--disable-background-networking".into(),
            "--disable-component-update".into(),
            "--disable-default-apps".into(),
            "--disable-translate".into(),
            "--disable-domain-reliability".into(),
            "--disable-client-side-phishing-detection".into(),
            "--disable-features=NetworkTimeServiceQuerying".into(),
            "--no-pings".into(),
            "--block-new-web-contents".into(),
            "--mute-audio".into(),
            "--metrics-recording-only".into(),
            "--safebrowsing-disable-auto-update".into(),
        ];
        // Every name lookup fails: without this Chrome still starts lookups of the names it
        // sends to the proxy. The rules apply to the proxy's own address too, so a local
        // proxy's 127.0.0.1 is excluded (without that, Chrome cannot reach the proxy).
        match &self.egress_proxy {
            Some(proxy) => {
                args.push(format!("--proxy-server={proxy}"));
                args.push("--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1".into());
            }
            None => {
                args.push(format!("--proxy-server={NO_EGRESS_PROXY}"));
                args.push("--host-resolver-rules=MAP * ~NOTFOUND".into());
            }
        }
        // Loopback goes to the proxy too (Chromium bypasses the proxy for it by default).
        args.push("--proxy-bypass-list=<-loopback>".into());
        args.push("--disable-quic".into());
        // WebRTC may not send UDP around the proxy.
        args.push("--force-webrtc-ip-handling-policy=disable_non_proxied_udp".into());
        args
    }

    /// The egress proxy's port when it is on this machine (127.0.0.1, ::1 or localhost).
    fn local_proxy_port(&self) -> Option<u16> {
        let p = self.egress_proxy.as_deref()?;
        let rest = p.split_once("://").map_or(p, |(_, r)| r);
        let authority = rest.split('/').next()?;
        let (host, port) = authority.rsplit_once(':')?;
        let port: u16 = port.parse().ok()?;
        matches!(host, "127.0.0.1" | "[::1]" | "localhost").then_some(port)
    }

    /// A macOS Seatbelt (`sandbox-exec`) profile: reads of system libraries, fonts and the
    /// browser's own files, reads and writes in the session profile only, and no network
    /// except TCP to a local egress proxy's port. Seatbelt cannot name address ranges (only
    /// `*` or `localhost`), so private and other non-public ranges are kept out by allowing
    /// nothing but that one local port. A remote proxy, or none, means no network at all.
    ///
    /// Not usable for Chromium, and not applied by any fetch: tried with Chrome 159 on macOS
    /// 15, every helper (GPU, network, renderers) fails its own `sandbox_init` under an outer
    /// profile ("sandbox initialization failed: Operation not permitted"), even under
    /// `(allow default)`, and the browser crashes. Running it would need Chromium's sandbox
    /// turned off, which is worth more than this profile. It does confine programs that set
    /// up no sandbox of their own (the tests run `nc` under it). `mach-lookup` is left open.
    pub fn macos_seatbelt_profile(&self) -> String {
        let mut reads = vec![
            "(literal \"/\")".to_string(),
            "(subpath \"/System\")".to_string(),
            "(subpath \"/usr/lib\")".to_string(),
            "(subpath \"/Library/Fonts\")".to_string(),
            "(literal \"/dev/null\")".to_string(),
            "(literal \"/dev/random\")".to_string(),
            "(literal \"/dev/urandom\")".to_string(),
        ];
        if let Some(own) = browser_files_root(&self.chromium_bin) {
            reads.push(format!("(subpath \"{}\")", sbpl_escape(&own)));
        }
        let rw: Vec<String> = macos_path_forms(&self.session_profile_dir)
            .iter()
            .map(|p| format!("(subpath \"{}\")", sbpl_escape(p)))
            .collect();
        let network = match self.local_proxy_port() {
            Some(port) => format!("(allow network-outbound (remote tcp \"localhost:{port}\"))\n"),
            None => String::new(),
        };
        format!(
            "(version 1)\n(deny default)\n(allow process-exec* process-fork sysctl-read mach-lookup)\n\
             (allow file-read* {})\n(allow file-read* file-write* {})\n{network}",
            reads.join(" "),
            rw.join(" ")
        )
    }

    /// A Linux `bwrap` (bubblewrap) namespace wrapper for AIRT-OS. The network namespace is
    /// shared only when an egress proxy is configured; without one the browser gets an
    /// empty network namespace.
    pub fn linux_bwrap_prefix(&self) -> Vec<String> {
        let mut args: Vec<String> = vec![
            "bwrap".into(),
            "--unshare-all".into(),
        ];
        if self.egress_proxy.is_some() {
            args.push("--share-net".into());
        }
        args.extend(
            [
                "--die-with-parent",
                "--new-session",
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/lib",
                "/lib",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--bind",
            ]
            .map(String::from),
        );
        args.push(self.session_profile_dir.display().to_string());
        args.push(self.session_profile_dir.display().to_string());
        args.push("--".into());
        args
    }
}

/// The directory holding the browser's files: its `.app` bundle on macOS, else the
/// directory of the binary.
fn browser_files_root(bin: &Path) -> Option<String> {
    let s = bin.to_str()?;
    match s.find(".app/") {
        Some(i) => Some(s[..i + 4].to_string()),
        None => bin.parent().map(|p| p.display().to_string()),
    }
}

/// `p` as given, and as macOS reports it when it lies under `/tmp` or `/var` (both are
/// links into `/private`, and Seatbelt matches the real path).
fn macos_path_forms(p: &Path) -> Vec<String> {
    let s = p.display().to_string();
    let mut forms = vec![s.clone()];
    if s.starts_with("/tmp/") || s.starts_with("/var/") {
        forms.push(format!("/private{s}"));
    }
    forms
}

/// A string for a double-quoted Seatbelt literal.
fn sbpl_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Cut `s` to at most `max` bytes without splitting a character.
fn truncate_at_char_boundary(s: &mut String, max: usize) {
    if s.len() > max {
        let mut cut = max;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
    }
}

struct LimitedRun {
    success: bool,
    timed_out: bool,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// Keep the first `limit` bytes of `r` and read the rest to its end without keeping it, so
/// the writer never blocks on a full pipe.
fn read_limited(mut r: impl Read, limit: usize) -> Vec<u8> {
    let mut kept = Vec::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        match r.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let room = limit.saturating_sub(kept.len());
                kept.extend_from_slice(&buf[..n.min(room)]);
            }
        }
    }
    kept
}

/// Keep the last `limit` bytes of `r`, read to its end.
fn read_tail(mut r: impl Read, limit: usize) -> Vec<u8> {
    let mut kept = Vec::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        match r.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                kept.extend_from_slice(&buf[..n]);
                if kept.len() > 2 * limit {
                    kept.drain(..kept.len() - limit);
                }
            }
        }
    }
    if kept.len() > limit {
        kept.drain(..kept.len() - limit);
    }
    kept
}

/// Run `bin` in a process group of its own, keep at most `out_limit` bytes of its standard
/// output and the last `err_limit` of its standard error, and kill the whole group when it is still
/// running after `timeout` (and in any case once it has finished, for helpers left behind).
/// `data_limit`: `RLIMIT_DATA` (soft and hard) for it and every process it starts (Linux).
fn run_limited(
    bin: &Path,
    args: &[String],
    out_limit: usize,
    err_limit: usize,
    timeout: Duration,
    data_limit: Option<u64>,
) -> Result<LimitedRun, SandboxError> {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    if let Some(bytes) = data_limit {
        let lim = libc::rlimit { rlim_cur: bytes as libc::rlim_t, rlim_max: bytes as libc::rlim_t };
        // SAFETY: the closure runs in the child between fork and exec and only calls
        // setrlimit, which is async-signal-safe; `lim` is a plain copy.
        unsafe {
            cmd.pre_exec(move || {
                if libc::setrlimit(libc::RLIMIT_DATA, &lim) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    let mut child = cmd.spawn()?;
    let pgid = child.id() as libc::pid_t;
    let kill_group = || {
        // SAFETY: kill(2) with a negative pid signals the process group the child leads.
        unsafe { libc::kill(-pgid, libc::SIGKILL) };
    };
    let out = child.stdout.take().map(|o| std::thread::spawn(move || read_limited(o, out_limit)));
    let err = child.stderr.take().map(|e| std::thread::spawn(move || read_tail(e, err_limit)));

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            kill_group();
            break child.wait()?;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    kill_group();
    let stdout = out.and_then(|t| t.join().ok()).unwrap_or_default();
    let stderr = err.and_then(|t| t.join().ok()).unwrap_or_default();
    Ok(LimitedRun { success: status.success() && !timed_out, timed_out, stdout, stderr })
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
    max_bytes: u64,
}

/// The most bytes of an entry's `target` and `detail` kept in the audit log; a longer value
/// keeps its first bytes (cut at a character boundary) and a note of its whole length.
pub const MAX_AUDIT_FIELD: usize = 256;
/// The audit log's default size limit (`AuditLog::with_max_bytes`): 16 MiB.
pub const DEFAULT_AUDIT_MAX_BYTES: u64 = 16 << 20;

/// `value` for the audit log: whole when it has at most `MAX_AUDIT_FIELD` bytes, else its
/// first bytes and how long it was.
pub fn audit_field(value: &str) -> String {
    if value.len() <= MAX_AUDIT_FIELD {
        return value.to_string();
    }
    let mut cut = value.to_string();
    truncate_at_char_boundary(&mut cut, MAX_AUDIT_FIELD);
    format!("{cut}... [cut: {} bytes in all]", value.len())
}

impl AuditLog {
    /// An audit log at `path` of at most `DEFAULT_AUDIT_MAX_BYTES`.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            max_bytes: DEFAULT_AUDIT_MAX_BYTES,
        }
    }

    /// The same log with its size limit: an entry that would take the file past `max_bytes`
    /// first moves the file to `<path>.1` (replacing an older one) and starts a new file, so
    /// the log takes at most about twice `max_bytes` on disk.
    pub fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    fn open(&self) -> std::io::Result<std::fs::File> {
        OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&self.path)
    }

    /// Append one entry. The file is created readable by its owner only, and a symbolic
    /// link at its path is refused rather than followed. `target` and `detail` are kept to
    /// `MAX_AUDIT_FIELD` bytes each (`audit_field`), so one entry is at most a few KiB, and the
    /// file is rotated at the size limit (`with_max_bytes`).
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
            tool: audit_field(tool),
            target: audit_field(target),
            allowed,
            detail: audit_field(detail),
        };
        let mut line = serde_json::to_string(&entry).unwrap();
        line.push('\n');
        let mut f = self.open()?;
        let size = f.metadata()?.len();
        if size > 0 && size + line.len() as u64 > self.max_bytes {
            // The full file becomes `.1`; the link check holds for the new file too.
            let mut old = self.path.clone().into_os_string();
            old.push(".1");
            std::fs::rename(&self.path, &old)?;
            f = self.open()?;
        }
        f.write_all(line.as_bytes())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> SessionPolicy {
        let mut policy = SessionPolicy::default();
        policy.grant(Capability::BrowserNavigate {
            allowed_domains: vec!["docs.rs".into(), "GitHub.com.".into(), "xn--bcher-kva.example".into()],
        });
        policy
    }

    fn spec(proxy: Option<&str>) -> HardenedBrowserSpec {
        HardenedBrowserSpec {
            chromium_bin: PathBuf::from("/usr/bin/chromium"),
            session_profile_dir: PathBuf::from("/tmp/airt-browser-42"),
            max_memory_mb: 512,
            egress_proxy: proxy.map(String::from),
        }
    }

    #[test]
    fn default_deny_and_ssrf_blocking() {
        assert!(SessionPolicy::default().check_browser_url("https://example.com").is_err());
        let policy = policy();

        assert_eq!(policy.check_browser_url("https://docs.rs/wgpu").unwrap(), "docs.rs");
        assert_eq!(policy.check_browser_url("https://api.github.com/repos").unwrap(), "api.github.com");

        assert!(policy.check_browser_url("http://docs.rs").is_err());
        assert!(policy.check_browser_url("https://evil.com").is_err());
        assert!(policy.check_browser_url("https://localhost:8080").is_err());
        assert!(policy.check_browser_url("https://127.0.0.1/admin").is_err());
        assert!(policy.check_browser_url("https://169.254.169.254/latest/meta-data").is_err());
        assert!(policy.check_browser_url("https://192.168.1.1").is_err());
    }

    #[test]
    fn normal_urls_pass_in_normal_form() {
        let p = policy();
        for (url, host) in [
            ("https://docs.rs", "docs.rs"),
            ("https://docs.rs/", "docs.rs"),
            ("https://docs.rs./wgpu", "docs.rs"),
            ("HTTPS://DOCS.RS/Wgpu", "docs.rs"),
            ("https://docs.rs:443/x?y=1#z", "docs.rs"),
            ("https://docs.rs?q=a@b", "docs.rs"),
            ("https://docs.rs#a@b", "docs.rs"),
            ("https://docs.rs/a%20b/@c", "docs.rs"),
            ("https://a-b.c.docs.rs/", "a-b.c.docs.rs"),
            ("https://github.com", "github.com"),
            ("https://www.xn--bcher-kva.example/", "www.xn--bcher-kva.example"),
        ] {
            assert_eq!(p.check_browser_url(url).unwrap(), host, "{url}");
        }
    }

    #[test]
    fn only_port_443_passes_the_url_check() {
        let p = policy();
        for url in ["https://docs.rs:8443/", "https://docs.rs:80/", "https://docs.rs:4430", "https://docs.rs:1/x"] {
            let err = p.check_browser_url(url).unwrap_err();
            assert!(matches!(err, SandboxError::BlockedUrl(_)), "{url}: {err}");
        }
        assert!(p.check_browser_url("https://docs.rs:443/").is_ok());
    }

    #[test]
    fn audit_bypasses_are_refused() {
        let p = policy();
        for url in [
            // user info
            "https://docs.rs:x@evil.com/",
            "https://docs.rs@evil.com/",
            "https://user:pass@docs.rs/",
            // query, fragment, path after the real host
            "https://evil.com?.docs.rs",
            "https://evil.com#.docs.rs",
            "https://evil.com/.docs.rs",
            "https://169.254.169.254?.docs.rs",
            "https://127.0.0.1#.docs.rs",
            // backslash, whitespace, control characters
            "https://evil.com\\.docs.rs",
            "https://docs.rs\\@evil.com",
            "https://evil.com\t.docs.rs",
            "https://do\ncs.rs",
            " https://docs.rs",
            "https://docs.rs ",
            "https://docs.rs\u{0}",
            "https://docs.rs\u{7f}",
            "https://docs.rs\u{a0}.evil.com",
            // percent-encoding
            "https://doc%73.rs",
            "https://evil.com%2edocs.rs",
            "https://docs.rs%2f@evil.com",
            // suffix tricks and labels
            "https://evildocs.rs",
            "https://docs.rs.evil.com",
            "https://docs.rs../",
            "https://.docs.rs/",
            "https://a..docs.rs/",
            "https://-a.docs.rs/",
            "https://a_b.docs.rs/",
            "https://docs.rs:/",
            "https://docs.rs:0/",
            "https://docs.rs:65536/",
            "https://docs.rs:44a/",
            "https://docs.rs:1:2/",
            // non-ASCII (Cyrillic o) and full-width characters
            "https://d\u{43e}cs.rs/",
            "https://docs\u{ff0e}rs/",
            // scheme forms
            "https:docs.rs",
            "https:/docs.rs",
            "https:///docs.rs",
            "https://",
            "//docs.rs",
            "ftp://docs.rs",
            "javascript:alert(1)//docs.rs",
        ] {
            assert!(p.check_browser_url(url).is_err(), "{url:?} passed");
        }
        let long = format!("https://docs.rs/{}", "a".repeat(MAX_URL_LEN));
        assert!(p.check_browser_url(&long).is_err());
    }

    #[test]
    fn local_names_are_refused_even_when_allowed() {
        let mut p = SessionPolicy::default();
        p.grant(Capability::BrowserNavigate {
            allowed_domains: vec!["localhost".into(), "local".into(), "internal".into(), "arpa".into()],
        });
        for url in [
            "https://localhost/",
            "https://localhost./",
            "https://LOCALHOST:8443/",
            "https://foo.localhost/",
            "https://printer.local/",
            "https://metadata.google.internal/",
            "https://router.home.arpa/",
            "https://1.0.0.127.in-addr.arpa/",
        ] {
            assert!(matches!(p.check_browser_url(url), Err(SandboxError::BlockedUrl(_))), "{url}");
        }
    }

    #[test]
    fn ip_hosts_in_every_notation_are_refused() {
        let mut p = policy();
        // Even an allowlisted address is refused: IP hosts are never matched.
        p.grant(Capability::BrowserNavigate { allowed_domains: vec!["8.8.8.8".into(), "1".into()] });
        for url in [
            "https://127.0.0.1/",
            "https://127.0.0.1./",
            "https://127.1/",
            "https://2130706433/",
            "https://0x7f000001/",
            "https://0X7F000001/",
            "https://0x7f.1/",
            "https://0177.0.0.1/",
            "https://017700000001/",
            "https://0/",
            "https://0x/",
            "https://169.254.169.254/",
            "https://0xa9fea9fe/",
            "https://2852039166/",
            "https://8.8.8.8/",
            "https://docs.rs.1/",
            "https://foo.0x10/",
            "https://[::1]/",
            "https://[::1]:443/",
            "https://[::ffff:127.0.0.1]/",
            "https://[::ffff:7f00:1]/",
            "https://[::ffff:a9fe:a9fe]/",
            "https://[fd00::1]/",
            "https://[fe80::1]/",
            "https://[fe80::1%25en0]/",
            "https://[2606:4700:4700::1111]/",
            "https://[::1]x/",
            "https://[::1/",
            "https://[docs.rs]/",
        ] {
            assert!(matches!(p.check_browser_url(url), Err(SandboxError::BlockedUrl(_))), "{url}");
        }
        let msg = p.check_browser_url("https://0x7f000001/").unwrap_err().to_string();
        assert!(msg.contains("numeric host"), "{msg}");
        let msg = p.check_browser_url("https://[::ffff:127.0.0.1]/").unwrap_err().to_string();
        assert!(msg.contains("SSRF"), "{msg}");
    }

    #[test]
    fn non_public_addresses() {
        let np = |s: &str| is_non_public_ip(s.parse().unwrap());
        for a in [
            "0.0.0.0", "0.1.2.3", "10.1.2.3", "127.0.0.1", "127.255.255.254", "100.64.0.1",
            "100.127.255.255", "169.254.169.254", "172.16.0.1", "172.31.255.255", "192.168.0.1",
            "192.0.0.8", "192.0.2.1", "198.18.0.1", "198.19.255.255", "198.51.100.7", "203.0.113.9",
            "224.0.0.1", "239.255.255.250", "240.0.0.1", "255.255.255.255",
            "::", "::1", "::127.0.0.1", "::ffff:127.0.0.1", "::ffff:10.0.0.1", "::ffff:169.254.169.254",
            "64:ff9b::a9fe:a9fe", "64:ff9b:1::1", "100::1", "2001::1", "2001:db8::1", "2002:7f00:1::",
            "fc00::1", "fd12:3456::1", "fe80::1", "febf::1", "fec0::1", "ff02::1", "3fff::1",
        ] {
            assert!(np(a), "{a} counted as public");
        }
        for a in [
            "1.1.1.1", "8.8.8.8", "100.63.255.255", "100.128.0.0", "172.15.0.1", "172.32.0.1",
            "192.169.0.1", "198.20.0.1", "223.255.255.255", "::ffff:8.8.8.8",
            "2606:4700:4700::1111", "2a00:1450::1", "2001:4860:4860::8888",
        ] {
            assert!(!np(a), "{a} counted as non-public");
        }
    }

    #[test]
    fn hardened_browser_flags_use_pipe_and_never_disable_sandbox() {
        for s in [spec(Some("http://127.0.0.1:18080")), spec(None)] {
            let args = s.chromium_args();
            assert!(args.iter().any(|a| a == "--headless=new"));
            assert!(args.iter().any(|a| a == "--remote-debugging-pipe"));
            for a in &args {
                let l = a.to_ascii_lowercase();
                assert!(!l.contains("sandbox"), "a flag touches a sandbox: {a}");
                assert!(!l.contains("no-zygote") && !l.contains("single-process"), "{a}");
                assert!(!l.contains("in-process-gpu"), "{a}");
            }
        }
        assert!(spec(None).linux_bwrap_prefix().contains(&"--unshare-all".to_string()));
    }

    #[test]
    fn without_a_proxy_there_is_no_network_path() {
        let s = spec(None);
        let args = s.chromium_args();
        assert!(args.contains(&format!("--proxy-server={NO_EGRESS_PROXY}")));
        assert!(args.contains(&"--host-resolver-rules=MAP * ~NOTFOUND".to_string()));
        assert!(args.contains(&"--proxy-bypass-list=<-loopback>".to_string()));
        assert!(args.contains(&"--disable-quic".to_string()));
        assert!(!args.iter().any(|a| a.contains("EXCLUDE") || a.contains("certificate")));
        assert!(!s.linux_bwrap_prefix().contains(&"--share-net".to_string()));
        assert!(!s.macos_seatbelt_profile().contains("network-outbound"));
        assert!(s.sandbox_mode().contains("no network egress"));
        assert!(s.sandbox_mode().contains("no OS confinement"));

        let p = spec(Some("http://127.0.0.1:18080"));
        let args = p.chromium_args();
        assert!(args.contains(&"--proxy-server=http://127.0.0.1:18080".to_string()));
        assert!(args.contains(&"--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1".to_string()));
        assert!(args.contains(&"--proxy-bypass-list=<-loopback>".to_string()));
        assert!(!args.iter().any(|a| a.contains("certificate")));
        assert!(p.linux_bwrap_prefix().contains(&"--share-net".to_string()));
        let prof = p.macos_seatbelt_profile();
        assert!(prof.contains("(allow network-outbound (remote tcp \"localhost:18080\"))"), "{prof}");
        assert!(p.sandbox_mode().contains("proxy http://127.0.0.1:18080"));
        // A proxy elsewhere cannot be confined to one host in Seatbelt: no network.
        assert!(!spec(Some("http://10.0.0.5:3128")).macos_seatbelt_profile().contains("network-outbound"));
    }

    #[test]
    fn seatbelt_profile_paths() {
        let mut s = spec(None);
        s.chromium_bin = PathBuf::from("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome");
        s.session_profile_dir = PathBuf::from("/tmp/a\"b");
        let prof = s.macos_seatbelt_profile();
        assert!(prof.starts_with("(version 1)\n(deny default)\n"));
        assert!(prof.contains("(subpath \"/Applications/Google Chrome.app\")"), "{prof}");
        assert!(prof.contains("(subpath \"/tmp/a\\\"b\") (subpath \"/private/tmp/a\\\"b\")"), "{prof}");
    }

    /// The profile is accepted by Seatbelt and confines a real process: it runs, may not
    /// read the home directories, and may open TCP connections only to the proxy's port.
    #[cfg(target_os = "macos")]
    #[test]
    fn seatbelt_profile_loads_and_confines() {
        if !Path::new("/usr/bin/sandbox-exec").exists() || !Path::new("/usr/bin/nc").exists() {
            return;
        }
        let open = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let other = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (port, other_port) = (open.local_addr().unwrap().port(), other.local_addr().unwrap().port());
        let mut s = spec(Some(&format!("http://127.0.0.1:{port}")));
        s.chromium_bin = PathBuf::from("/usr/bin/nc");
        let with_proxy = s.macos_seatbelt_profile();
        s.egress_proxy = None;
        let without = s.macos_seatbelt_profile();
        // Every program run here is in /usr/bin, the directory the profile lets the
        // "browser" (nc) read.
        let run = |prof: &str, argv: &[&str]| {
            Command::new("/usr/bin/sandbox-exec")
                .args(["-p", prof])
                .args(argv)
                .stderr(Stdio::null())
                .stdout(Stdio::null())
                .status()
                .unwrap()
                .success()
        };
        let (p, q) = (port.to_string(), other_port.to_string());
        let nc_p = ["/usr/bin/nc", "-z", "-G", "2", "127.0.0.1", &p];
        let nc_q = ["/usr/bin/nc", "-z", "-G", "2", "127.0.0.1", &q];
        assert!(run(&without, &["/usr/bin/true"]), "the profile does not load:\n{without}");
        assert!(!run(&without, &["/usr/bin/find", "/Users", "-maxdepth", "1"]));
        assert!(!run(&without, &nc_p));
        assert!(run(&with_proxy, &nc_p), "{with_proxy}");
        assert!(!run(&with_proxy, &nc_q));
    }

    fn fake_browser(name: &str, script: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("airt-sandbox-test-{}-{name}", std::process::id()));
        std::fs::write(&p, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        p
    }

    fn fetch_spec(bin: PathBuf, name: &str) -> HardenedBrowserSpec {
        HardenedBrowserSpec {
            chromium_bin: bin,
            session_profile_dir: std::env::temp_dir()
                .join(format!("airt-sandbox-test-{}-{name}-profile", std::process::id())),
            max_memory_mb: 64,
            egress_proxy: None,
        }
    }

    #[test]
    fn fetch_cuts_output_at_a_character_boundary() {
        // 3000 two-byte characters, then more output than the limit keeps.
        let bin = fake_browser("utf8", "i=0; while [ $i -lt 3000 ]; do printf '\\303\\251'; i=$((i+1)); done");
        let s = fetch_spec(bin.clone(), "utf8");
        let dom = s.fetch_ephemeral_dom("https://docs.rs/", 1001).unwrap();
        assert_eq!(dom.len(), 1000);
        assert!(dom.chars().all(|c| c == '\u{e9}'));
        assert!(!s.session_profile_dir.exists());
        std::fs::remove_file(bin).unwrap();
    }

    #[test]
    fn fetch_kills_a_browser_that_does_not_finish() {
        let bin = fake_browser("hang", "printf partial; sleep 30 & sleep 30");
        let s = fetch_spec(bin.clone(), "hang");
        let t = Instant::now();
        let err = s
            .fetch_ephemeral_dom_with_timeout("https://docs.rs/", 100, Duration::from_millis(300))
            .unwrap_err();
        assert!(matches!(err, SandboxError::BrowserFailed(_)), "{err}");
        // The background `sleep` (a helper in the same group) was killed too, or the
        // pipe would have stayed open for 30 s.
        assert!(t.elapsed() < Duration::from_secs(10), "{:?}", t.elapsed());
        assert!(!s.session_profile_dir.exists());
        std::fs::remove_file(bin).unwrap();
    }

    #[test]
    fn the_memory_limit_is_set_where_it_holds_and_reported() {
        // `ulimit -d` prints the data limit in KiB, or "unlimited".
        let bin = fake_browser("ulimit", "ulimit -d");
        let mut s = fetch_spec(bin.clone(), "ulimit");
        s.max_memory_mb = 64;
        let out = s.fetch_ephemeral_dom("https://docs.rs/", 100).unwrap();
        if cfg!(target_os = "linux") {
            assert_eq!(out.trim(), "65536");
            assert!(s.sandbox_mode().contains("RLIMIT_DATA 64 MiB per browser process"), "{}", s.sandbox_mode());
        } else {
            assert!(s.sandbox_mode().contains("memory limit 64 MiB not enforced on this OS"), "{}", s.sandbox_mode());
        }
        s.max_memory_mb = 0;
        assert!(s.sandbox_mode().contains("no memory limit"));
        std::fs::remove_file(bin).unwrap();
    }

    #[test]
    fn truncation_keeps_whole_characters() {
        let mut s = "aé€😀".to_string(); // 1 + 2 + 3 + 4 bytes
        truncate_at_char_boundary(&mut s, 5);
        assert_eq!(s, "aé");
        let mut s = "abc".to_string();
        truncate_at_char_boundary(&mut s, 10);
        assert_eq!(s, "abc");
    }

    #[test]
    fn audit_log_is_private_and_refuses_links() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("airt-sandbox-test-{}-audit", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("audit.jsonl");
        AuditLog::new(&path).record(1, "t", "x", true, "d").unwrap();
        AuditLog::new(&path).record(2, "t", "y", false, "d").unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 2);

        let target = dir.join("victim");
        std::fs::write(&target, "keep").unwrap();
        let link = dir.join("link.jsonl");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(AuditLog::new(&link).record(3, "t", "z", true, "d").is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "keep");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn audit_entries_are_bounded_and_the_log_rotates() {
        let dir = std::env::temp_dir().join(format!("airt-sandbox-test-{}-audit-cap", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("audit.jsonl");
        // A 4 MiB URL adds a few hundred bytes, cut at a character boundary, its length noted.
        let huge = format!("https://{}é{}", "a".repeat(MAX_AUDIT_FIELD - 9), "b".repeat(4 << 20));
        let log = AuditLog::new(&path).with_max_bytes(4096);
        log.record(1, "browser_navigate", &huge, false, &huge).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.len() < 2 * MAX_AUDIT_FIELD + 400, "{} bytes", text.len());
        let e: AuditEntry = serde_json::from_str(text.trim_end()).unwrap();
        assert!(e.target.starts_with("https://aaaa") && !e.target.contains('é'), "{}", e.target);
        assert!(e.target.ends_with(&format!("... [cut: {} bytes in all]", huge.len())), "{}", e.target);
        assert_eq!(audit_field("short"), "short");
        // Past 4096 bytes the file moves to .1 and a new one starts: never more than two files
        // of at most 4096 bytes each.
        for i in 0..200 {
            log.record(i, "browser_navigate", &huge, false, "refused").unwrap();
            assert!(std::fs::metadata(&path).unwrap().len() <= 4096);
        }
        let old = dir.join("audit.jsonl.1");
        assert!(std::fs::metadata(&old).unwrap().len() <= 4096);
        let last: Vec<AuditEntry> = std::fs::read_to_string(&path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(last.last().unwrap().session_id, 199);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Tests with the real browser: `cargo test -- --ignored`. They skip when no browser is
    /// found. Pages come from `openssl s_server` on a local port with a certificate made
    /// here; the test proxy resolves the test names itself and sends the one public test
    /// address to that port, so nothing leaves the machine.
    mod real_browser {
        use super::*;
        use crate::egress::testkit::{self, PUBLIC};
        use std::net::{SocketAddr, TcpListener, TcpStream};
        use std::sync::Mutex;

        /// One browser at a time.
        static ONE: Mutex<()> = Mutex::new(());

        /// For the self-signed test certificate only; never in `chromium_args`.
        const TEST_ONLY: &str = "--ignore-certificate-errors";
        const LIMIT: Duration = Duration::from_secs(20);

        fn browser() -> Option<PathBuf> {
            let b = HardenedBrowserSpec::detect_binary();
            if b.is_none() {
                eprintln!("skipped: no Chrome or Chromium found");
            }
            b
        }

        fn spec(bin: PathBuf, name: &str) -> HardenedBrowserSpec {
            HardenedBrowserSpec {
                chromium_bin: bin,
                session_profile_dir: std::env::temp_dir()
                    .join(format!("airt-sandbox-test-{}-{name}-profile", std::process::id())),
                max_memory_mb: 512,
                egress_proxy: None,
            }
        }

        fn test_policy() -> SessionPolicy {
            let mut p = SessionPolicy::default();
            p.grant(Capability::BrowserNavigate { allowed_domains: vec!["allowed.test".into()] });
            p
        }

        /// `openssl s_server -HTTP` in a directory of its own: each file holds a whole
        /// HTTP response, headers included. Stopped (its process group) when dropped.
        struct TlsServer {
            child: std::process::Child,
            port: u16,
            dir: PathBuf,
        }

        impl TlsServer {
            fn start(name: &str, files: &[(&str, String)]) -> Self {
                let dir = std::env::temp_dir().join(format!("airt-sandbox-test-{}-{name}-www", std::process::id()));
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                let ok = Command::new("/usr/bin/openssl")
                    .args(["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "key.pem", "-out", "cert.pem"])
                    .args(["-days", "1", "-subj", "/CN=allowed.test"])
                    .current_dir(&dir)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .unwrap()
                    .success();
                assert!(ok, "openssl req failed");
                for (f, body) in files {
                    std::fs::write(dir.join(f), body).unwrap();
                }
                let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
                let child = Command::new("/usr/bin/openssl")
                    .args(["s_server", "-accept", &port.to_string(), "-cert", "cert.pem", "-key", "key.pem", "-HTTP", "-quiet"])
                    .current_dir(&dir)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .process_group(0)
                    .spawn()
                    .unwrap();
                let t = Instant::now();
                while TcpStream::connect(("127.0.0.1", port)).is_err() {
                    assert!(t.elapsed() < Duration::from_secs(5), "s_server did not start");
                    std::thread::sleep(Duration::from_millis(20));
                }
                TlsServer { child, port, dir }
            }
        }

        impl Drop for TlsServer {
            fn drop(&mut self) {
                // SAFETY: kill(2) on the process group this test started.
                unsafe { libc::kill(-(self.child.id() as libc::pid_t), libc::SIGKILL) };
                let _ = self.child.wait();
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }

        fn page(body: &str) -> String {
            format!("HTTP/1.0 200 OK\r\nContent-Type: text/html\r\n\r\n<html><body>{body}</body></html>")
        }

        fn redirect(to: &str) -> String {
            format!("HTTP/1.0 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\n\r\n")
        }

        /// A listener on 127.0.0.1 (and ::1 when the port is free there) that nothing may reach.
        struct Trap {
            port: u16,
            listeners: Vec<TcpListener>,
        }

        impl Trap {
            fn new() -> Self {
                let l4 = TcpListener::bind("127.0.0.1:0").unwrap();
                let port = l4.local_addr().unwrap().port();
                let mut listeners = vec![l4];
                listeners.extend(TcpListener::bind(("::1", port)).ok());
                for l in &listeners {
                    l.set_nonblocking(true).unwrap();
                }
                Trap { port, listeners }
            }

            fn hits(&self) -> usize {
                self.listeners.iter().map(|l| std::iter::from_fn(|| l.accept().ok()).count()).sum()
            }
        }

        /// `fetch_page` with the test proxy and the test-only certificate flag.
        fn fetch(bin: PathBuf, name: &str, server: &TlsServer, url: &str) -> (PageFetch, Vec<SocketAddr>) {
            let host = test_policy().check_browser_url(url).unwrap();
            let (proxy, seen) = testkit::proxy(ProxyLimits::default(), server.port);
            let t = Instant::now();
            let f = spec(bin, name).fetch_through(proxy, host, url, 1 << 20, LIMIT, &[TEST_ONLY.into()]);
            eprintln!("{url}: {:.1} s, dom {:?}", t.elapsed().as_secs_f32(), f.dom.as_ref().map(|d| d.len()));
            for d in &f.decisions {
                eprintln!("  {} {} {}:{:?} -> {:?} ({})", if d.allowed { "ALLOW" } else { "DENY " }, d.method, d.host, d.port, d.addr, d.reason);
            }
            assert!(t.elapsed() < LIMIT + Duration::from_secs(5));
            let seen = seen.lock().unwrap().clone();
            // The connector is only ever given the checked public address.
            assert!(seen.iter().all(|a| *a == SocketAddr::new(PUBLIC, 443)), "{seen:?}");
            (f, seen)
        }

        fn denied<'a>(f: &'a PageFetch, host: &str) -> Option<&'a ProxyDecision> {
            f.decisions.iter().find(|d| d.host == host && !d.allowed)
        }

        fn allowed(f: &PageFetch, host: &str) -> bool {
            f.decisions.iter().any(|d| d.host == host && d.allowed && d.addr == Some(SocketAddr::new(PUBLIC, 443)))
        }

        #[test]
        #[ignore]
        fn without_a_proxy_the_browser_reaches_nothing() {
            let Some(bin) = browser() else { return };
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let trap = Trap::new();
            let s = spec(bin, "noproxy");
            assert!(s.egress_proxy.is_none());
            for url in [format!("https://127.0.0.1:{}/", trap.port), format!("https://localhost:{}/", trap.port), "https://example.com/".into()] {
                let t = Instant::now();
                let err = s.dump_dom(&url, 1 << 20, LIMIT, &[TEST_ONLY.into()]).unwrap_err();
                eprintln!("{url}: {err} ({:.1} s)", t.elapsed().as_secs_f32());
                assert!(err.to_string().contains("ERR_PROXY_CONNECTION_FAILED"), "{err}");
                assert!(t.elapsed() < LIMIT);
            }
            assert_eq!(trap.hits(), 0);
            assert!(!s.session_profile_dir.exists());
        }

        #[test]
        #[ignore]
        fn an_allowed_host_loads_through_the_proxy() {
            let Some(bin) = browser() else { return };
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let srv = TlsServer::start("allowed", &[("index.html", page("<p>MARKER-ALLOWED</p>"))]);
            let (f, seen) = fetch(bin, "allowed", &srv, "https://allowed.test/index.html");
            let dom = f.dom.as_ref().unwrap();
            assert!(dom.contains("MARKER-ALLOWED"), "{dom}");
            assert!(allowed(&f, "allowed.test"));
            assert!(!seen.is_empty());
            assert!(f.sandbox_mode.contains("egress only through"), "{}", f.sandbox_mode);
        }

        #[test]
        #[ignore]
        fn redirects_to_other_hosts_are_refused() {
            let Some(bin) = browser() else { return };
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let srv = TlsServer::start("redirect", &[
                ("to-evil.html", redirect("https://evil.test/index.html")),
                ("to-private.html", redirect("https://private.allowed.test/index.html")),
                ("index.html", page("<p>MARKER-REDIRECTED</p>")),
            ]);
            let (f, _) = fetch(bin.clone(), "redirect", &srv, "https://allowed.test/to-evil.html");
            assert!(allowed(&f, "allowed.test"));
            let d = denied(&f, "evil.test").expect("no CONNECT to evil.test");
            assert!(d.reason.contains("allowlist"), "{d:?}");
            assert!(!f.dom.as_ref().is_ok_and(|d| d.contains("MARKER-REDIRECTED")));

            let (f, _) = fetch(bin, "redirect", &srv, "https://allowed.test/to-private.html");
            let d = denied(&f, "private.allowed.test").expect("no CONNECT to private.allowed.test");
            assert!(d.reason.contains("non-public"), "{d:?}");
            assert!(!f.dom.as_ref().is_ok_and(|d| d.contains("MARKER-REDIRECTED")));
        }

        #[test]
        #[ignore]
        fn sub_resources_on_other_hosts_are_refused() {
            let Some(bin) = browser() else { return };
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let body = "<p>MARKER-SUB</p><img src=\"https://evil.test/a.png\">\
                <script src=\"https://private.allowed.test/s.js\"></script>\
                <iframe src=\"https://mixed.allowed.test/index.html\"></iframe>\
                <link rel=\"stylesheet\" href=\"https://cdn.evil.test/x.css\">";
            let srv = TlsServer::start("sub", &[("index.html", page(body))]);
            let (f, _) = fetch(bin, "sub", &srv, "https://allowed.test/index.html");
            assert!(f.dom.as_ref().unwrap().contains("MARKER-SUB"));
            assert!(allowed(&f, "allowed.test"));
            assert!(denied(&f, "evil.test").unwrap().reason.contains("allowlist"));
            assert!(denied(&f, "cdn.evil.test").unwrap().reason.contains("allowlist"));
            assert!(denied(&f, "private.allowed.test").unwrap().reason.contains("non-public"));
            assert!(denied(&f, "mixed.allowed.test").unwrap().reason.contains("non-public"));
        }

        #[test]
        #[ignore]
        fn an_allowed_name_with_a_private_address_is_refused() {
            let Some(bin) = browser() else { return };
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let srv = TlsServer::start("private", &[("index.html", page("<p>MARKER-PRIVATE</p>"))]);
            let (f, seen) = fetch(bin, "private", &srv, "https://private.allowed.test/index.html");
            let err = f.dom.as_ref().unwrap_err().to_string();
            assert!(err.contains("ERR_TUNNEL_CONNECTION_FAILED"), "{err}");
            let d = denied(&f, "private.allowed.test").unwrap();
            assert_eq!(d.addr, Some("10.0.0.7:443".parse().unwrap()));
            assert!(f.decisions.iter().all(|d| !d.allowed || d.host != "private.allowed.test"));
            assert!(seen.iter().all(|a| *a == SocketAddr::new(PUBLIC, 443)));
        }

        #[test]
        #[ignore]
        fn loopback_from_a_page_never_reaches_a_local_listener() {
            let Some(bin) = browser() else { return };
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let trap = Trap::new();
            let t = trap.port;
            let mut body = String::from("<p>MARKER-LOOP</p>");
            for u in [
                format!("https://127.0.0.1:{t}/a.png"),
                format!("https://localhost:{t}/b.png"),
                format!("http://127.0.0.1:{t}/c.png"),
                format!("http://localhost:{t}/d.png"),
                format!("https://[::1]:{t}/e.png"),
                "https://loop.allowed.test/f.png".into(),
            ] {
                body.push_str(&format!("<img src=\"{u}\">"));
            }
            body.push_str(&format!("<iframe src=\"https://127.0.0.1:{t}/\"></iframe>"));
            let srv = TlsServer::start("loop", &[("index.html", page(&body))]);
            let (f, _) = fetch(bin, "loop", &srv, "https://allowed.test/index.html");
            assert_eq!(trap.hits(), 0, "a page reached the local listener");
            assert!(f.dom.as_ref().unwrap().contains("MARKER-LOOP"));
            assert!(denied(&f, "loop.allowed.test").unwrap().reason.contains("non-public"));
        }

        /// By hand, with the network: `AIRT_LIVE_FETCH=1 cargo test -- --ignored live_`.
        #[test]
        #[ignore]
        fn live_example_com() {
            if std::env::var_os("AIRT_LIVE_FETCH").is_none() {
                eprintln!("skipped: set AIRT_LIVE_FETCH=1");
                return;
            }
            let Some(bin) = browser() else { return };
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let mut policy = SessionPolicy::default();
            policy.grant(Capability::BrowserNavigate { allowed_domains: vec!["example.com".into()] });
            let s = spec(bin, "live");
            let f = s.fetch_page(&policy, "https://example.com/", 1 << 20, DEFAULT_FETCH_TIMEOUT).unwrap();
            for d in &f.decisions {
                eprintln!("  {} {} {}:{:?} -> {:?} ({})", if d.allowed { "ALLOW" } else { "DENY " }, d.method, d.host, d.port, d.addr, d.reason);
            }
            let dom = f.dom.unwrap();
            eprintln!("{} bytes, title found: {}", dom.len(), dom.contains("Example Domain"));
            assert!(dom.contains("Example Domain"));
            assert!(f.decisions.iter().any(|d| d.allowed && d.host == "example.com"));
            assert!(f.decisions.iter().all(|d| !d.allowed || d.host == "example.com"));
            let err = s.fetch_page(&policy, "https://example.org/", 1 << 20, DEFAULT_FETCH_TIMEOUT).unwrap_err();
            eprintln!("example.org: {err}");
            assert!(matches!(err, SandboxError::Denied(_)), "{err}");
        }
    }
}
