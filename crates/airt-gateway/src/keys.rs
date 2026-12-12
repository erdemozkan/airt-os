//! Access keys (`AIRT_GATEWAY_KEYS`) and the limits on each key.

use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

/// The shortest key the file may hold.
pub const MIN_KEY_LEN: usize = 16;
/// The largest key file read.
const MAX_FILE_BYTES: u64 = 1 << 20;

/// One access key and the name logs use for it.
pub struct Key {
    pub name: String,
    secret: Vec<u8>,
}

impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Key({})", self.name)
    }
}

/// The keys in a key file's text: one per line, an optional name after white space, `#` lines
/// and blank lines skipped. A key without a name is named `line-N` by its line number, so no
/// part of a key is ever in a name, a log line or an error. Errors give the line, never the key.
pub fn parse_keys(text: &str) -> Result<Vec<Key>, String> {
    let mut keys: Vec<Key> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let n = i + 1;
        let (key, name) = match line.find(char::is_whitespace) {
            Some(at) => (&line[..at], line[at..].trim()),
            None => (line, ""),
        };
        if !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(format!("line {n}: a key must be printable ASCII"));
        }
        if key.len() < MIN_KEY_LEN {
            return Err(format!("line {n}: a key must be at least {MIN_KEY_LEN} characters long"));
        }
        if name.chars().any(char::is_control) {
            return Err(format!("line {n}: the key's name has a control character"));
        }
        if keys.iter().any(|k| k.secret == key.as_bytes()) {
            return Err(format!("line {n}: the same key as an earlier line"));
        }
        let name = if name.is_empty() { format!("line-{n}") } else { name.to_string() };
        keys.push(Key { name, secret: key.as_bytes().to_vec() });
    }
    if keys.is_empty() {
        return Err("no keys in it".into());
    }
    Ok(keys)
}

/// The keys in the file at `path`, which must be a regular file (not a symlink) owned by this
/// process's user and closed to everyone else.
pub fn load_keys(path: &Path) -> Result<Vec<Key>, String> {
    use std::io::Read;
    let shown = path.display();
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| if e.raw_os_error() == Some(libc::ELOOP) { format!("{shown} is a symlink; name the file itself") } else { format!("{shown}: {e}") })?;
    let meta = file.metadata().map_err(|e| format!("{shown}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{shown} is not a regular file"));
    }
    // SAFETY: geteuid has no preconditions.
    let uid = unsafe { libc::geteuid() };
    if meta.uid() != uid {
        return Err(format!("{shown} belongs to uid {}, not to the gateway's user (uid {uid})", meta.uid()));
    }
    if meta.mode() & 0o077 != 0 {
        return Err(format!("{shown} is open to other users (mode {:o}); chmod 600 it", meta.mode() & 0o777));
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!("{shown} is larger than {MAX_FILE_BYTES} bytes"));
    }
    let mut text = String::new();
    file.read_to_string(&mut text).map_err(|e| format!("{shown}: {e}"))?;
    parse_keys(&text).map_err(|e| format!("{shown}: {e}"))
}

/// The key in an `Authorization: Bearer KEY` value.
pub fn bearer(value: &str) -> Option<&str> {
    let (scheme, key) = value.split_once(' ')?;
    let key = key.trim_start_matches(' ');
    (scheme.eq_ignore_ascii_case("bearer") && !key.is_empty()).then_some(key)
}

/// Whether `given` is `secret`, in a time that depends only on the secret's length.
fn same(secret: &[u8], given: &[u8]) -> bool {
    let mut diff = secret.len() ^ given.len();
    for (i, &s) in secret.iter().enumerate() {
        diff |= usize::from(s ^ given.get(i).copied().unwrap_or(0));
    }
    std::hint::black_box(diff) == 0
}

/// Which of `keys` is `given`: every key is compared, the whole of each.
pub fn find(keys: &[Key], given: &str) -> Option<usize> {
    let mut found = usize::MAX;
    for (i, k) in keys.iter().enumerate() {
        let hit = same(&k.secret, given.as_bytes());
        found = if hit { i } else { found };
    }
    (found != usize::MAX).then_some(found)
}

/// Limits per key, and on the gateway as a whole.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Requests one key may have in flight (`AIRT_GATEWAY_KEY_CONCURRENCY`).
    pub concurrency: usize,
    /// Requests per minute for one key, a token bucket that holds a minute's worth
    /// (`AIRT_GATEWAY_KEY_RPM`; 0: no limit).
    pub rpm: u32,
    /// Chat completions in flight over all keys (`AIRT_GATEWAY_MAX_GENERATIONS`).
    pub generations: usize,
}

/// Why a request was turned away.
#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    /// The key has as many requests in flight as it may.
    Busy,
    /// The key used up its requests for now: one is free again in this many seconds.
    Rate(u64),
}

struct KeyState {
    in_flight: usize,
    tokens: f64,
    at: Option<Instant>,
}

pub struct Limiter {
    limits: Limits,
    keys: Mutex<Vec<KeyState>>,
    generations: AtomicUsize,
}

impl Limiter {
    pub fn new(keys: usize, limits: Limits) -> Arc<Self> {
        let fresh = || KeyState { in_flight: 0, tokens: f64::from(limits.rpm), at: None };
        Arc::new(Self { limits, keys: Mutex::new((0..keys).map(|_| fresh()).collect()), generations: AtomicUsize::new(0) })
    }

    /// Admit a request of key `key` at `now`: in flight until the guard is dropped.
    pub fn admit(self: &Arc<Self>, key: usize, now: Instant) -> Result<InFlight, Refused> {
        let mut keys = self.keys.lock().unwrap_or_else(PoisonError::into_inner);
        let k = &mut keys[key];
        if k.in_flight >= self.limits.concurrency {
            return Err(Refused::Busy);
        }
        if self.limits.rpm > 0 {
            let (cap, per_sec) = (f64::from(self.limits.rpm), f64::from(self.limits.rpm) / 60.0);
            if let Some(at) = k.at {
                k.tokens = (k.tokens + now.saturating_duration_since(at).as_secs_f64() * per_sec).min(cap);
            }
            k.at = Some(now);
            // (With a little slack for rounding: 20 s of a 2 a minute bucket is 2/3 of a request.)
            if k.tokens < 1.0 - 1e-9 {
                return Err(Refused::Rate(((1.0 - k.tokens) / per_sec - 1e-6).ceil().max(1.0) as u64));
            }
            k.tokens -= 1.0;
        }
        k.in_flight += 1;
        Ok(InFlight { limiter: Arc::clone(self), key })
    }

    /// A place for one more chat completion, if fewer than the limit are running.
    pub fn generation(self: &Arc<Self>) -> Option<Generation> {
        if self.generations.fetch_add(1, Ordering::SeqCst) >= self.limits.generations {
            self.generations.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(Generation(Arc::clone(self)))
    }
}

/// A request in flight for its key.
pub struct InFlight {
    limiter: Arc<Limiter>,
    key: usize,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.limiter.keys.lock().unwrap_or_else(PoisonError::into_inner)[self.key].in_flight -= 1;
    }
}

/// A chat completion in flight.
pub struct Generation(Arc<Limiter>);

impl Drop for Generation {
    fn drop(&mut self) {
        self.0.generations.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    #[test]
    fn a_key_file_has_keys_names_and_comments() {
        let keys = parse_keys("# the team\n\n  k-aaaaaaaaaaaaaaaa   alice smith \nk-bbbbbbbbbbbbbbbb\n\t# old: k-cccccccccccccccc\n").unwrap();
        assert_eq!(keys.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), ["alice smith", "line-4"]);
        assert_eq!(format!("{:?}", keys[0]), "Key(alice smith)");
        // No part of a key in a name: not even its first characters.
        let keys = parse_keys("sk-0123456789abcdef\n").unwrap();
        assert_eq!(keys[0].name, "line-1");
        assert!(!format!("{:?}", keys[0]).contains("sk-0"));
        for (text, want) in [
            ("short alice\n", "line 1: a key must be at least 16"),
            ("# c\nk-aaaaaaaaaaaaaaaa a\nk-aaaaaaaaaaaaaaaa b\n", "line 3: the same key"),
            ("k-aaaaaaaaaaaaaaaé\n", "line 1: a key must be printable ASCII"),
            ("k-aaaaaaaaaaaaaaaa a\u{1b}[2J\n", "line 1: the key's name has a control character"),
            ("# nothing\n\n", "no keys"),
        ] {
            let e = parse_keys(text).unwrap_err();
            assert!(e.starts_with(want), "{text:?}: {e}");
            assert!(!e.contains("aaaa"), "an error showed a key: {e}");
        }
    }

    #[test]
    fn a_key_file_must_be_a_private_regular_file() {
        let dir = std::env::temp_dir().join(format!("airt-gateway-keys-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("keys");
        std::fs::write(&file, "k-aaaaaaaaaaaaaaaa alice\n").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(load_keys(&file).unwrap()[0].name, "alice");
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o640)).unwrap();
        assert!(load_keys(&file).unwrap_err().contains("open to other users (mode 640)"));
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        let link = dir.join("link");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(load_keys(&link).unwrap_err().contains("is a symlink"));
        assert!(load_keys(&dir).unwrap_err().contains("not a regular file"));
        let fifo = dir.join("fifo");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: a valid C string.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert!(load_keys(&fifo).unwrap_err().contains("not a regular file"));
        assert!(load_keys(&dir.join("missing")).is_err());
        // Owned by another user: /etc/hosts, owned by root, unless the tests run as root.
        // SAFETY: geteuid has no preconditions.
        if unsafe { libc::geteuid() } != 0 {
            assert!(load_keys(Path::new("/etc/hosts")).unwrap_err().contains("belongs to uid 0"));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_a_whole_key_matches() {
        let keys = parse_keys("k-aaaaaaaaaaaaaaaa a\nk-bbbbbbbbbbbbbbbb b\n").unwrap();
        assert_eq!(find(&keys, "k-bbbbbbbbbbbbbbbb"), Some(1));
        assert_eq!(find(&keys, "k-aaaaaaaaaaaaaaaa"), Some(0));
        for wrong in ["", "k-aaaaaaaaaaaaaaa", "k-aaaaaaaaaaaaaaaaa", "k-aaaaaaaaaaaaaaab", "K-AAAAAAAAAAAAAAAA"] {
            assert_eq!(find(&keys, wrong), None, "{wrong}");
        }
        assert_eq!(bearer("Bearer k-1"), Some("k-1"));
        assert_eq!(bearer("bearer   k-1"), Some("k-1"));
        assert_eq!(bearer("Basic k-1"), None);
        assert_eq!(bearer("Bearer"), None);
        assert_eq!(bearer("Bearer "), None);
    }

    #[test]
    fn a_key_has_its_concurrency_and_its_rate() {
        let l = Limiter::new(2, Limits { concurrency: 2, rpm: 0, generations: 1 });
        let t = Instant::now();
        let a = l.admit(0, t).unwrap();
        let _b = l.admit(0, t).unwrap();
        assert_eq!(l.admit(0, t).err(), Some(Refused::Busy));
        // Another key is not held up.
        let _c = l.admit(1, t).unwrap();
        drop(a);
        assert!(l.admit(0, t).is_ok());
        // Two requests a minute: two at once, then one every 30 seconds.
        let l = Limiter::new(1, Limits { concurrency: 9, rpm: 2, generations: 1 });
        assert!(l.admit(0, t).is_ok() && l.admit(0, t).is_ok());
        assert_eq!(l.admit(0, t).err(), Some(Refused::Rate(30)));
        assert_eq!(l.admit(0, t + Duration::from_secs(20)).err(), Some(Refused::Rate(10)));
        assert!(l.admit(0, t + Duration::from_secs(30)).is_ok());
        assert!(l.admit(0, t + Duration::from_secs(31)).is_err());
        // Waiting long fills the bucket to a minute's worth, no more.
        let later = t + Duration::from_secs(3600);
        assert!(l.admit(0, later).is_ok() && l.admit(0, later).is_ok() && l.admit(0, later).is_err());
        // Generations over all keys.
        let l = Limiter::new(1, Limits { concurrency: 9, rpm: 0, generations: 2 });
        let (g1, _g2) = (l.generation().unwrap(), l.generation().unwrap());
        assert!(l.generation().is_none());
        drop(g1);
        assert!(l.generation().is_some());
    }
}
