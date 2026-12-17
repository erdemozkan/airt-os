//! A small thread pool for the forward pass (no dependencies).
//!
//! A token's forward pass is about a hundred short parallel steps (one per
//! group of matrix-vector products), each a few to a few hundred
//! microseconds, so waking threads through the OS for each would cost more
//! than it saves. Workers therefore spin on a shared word between steps,
//! then yield, and only park after a while without work (between requests).
//! The caller takes part in every step as thread 0.
//!
//! A step's work is handed out on demand (each thread takes the next piece
//! from a shared counter until none is left), so the step is done once the
//! caller has run out of pieces and the workers that took some have finished.
//! The caller therefore does not wait for a worker that never joined the step:
//! when the machine is busy, such a worker may not get a CPU for a whole
//! scheduler time slice, and waiting for it would stall every step by that
//! much. The caller closes the step once its own share returns; a worker that
//! comes later skips it.

use std::cell::UnsafeCell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Spins before a waiting worker starts yielding, then yields before it parks.
const SPINS: u32 = 20_000;
const YIELDS: u32 = 200;

/// The step word: `epoch << EPOCH_SHIFT | limit << LIMIT_SHIFT | CLOSED | joined`.
/// `epoch` counts steps, `limit` is the threads the step may use (workers
/// `1..limit` may join it), CLOSED is set by the caller when its share is
/// done, and `joined` counts the workers running the step now.
const JOINED: u64 = (1 << 11) - 1;
const CLOSED: u64 = 1 << 11;
const LIMIT_SHIFT: u32 = 12;
const EPOCH_SHIFT: u32 = 24;
/// The most threads a pool has (the limit takes 12 bits, `joined` 11).
const MAX_THREADS: usize = 1024;

fn epoch_of(w: u64) -> u64 {
    w >> EPOCH_SHIFT
}

fn limit_of(w: u64) -> usize {
    ((w >> LIMIT_SHIFT) & 0xfff) as usize
}

type Job = dyn Fn(usize) + Sync;

struct Shared {
    /// The current step's job; written by `run` before it publishes the step,
    /// read by workers that joined it (see `step`).
    job: UnsafeCell<*const Job>,
    /// The step word (see `JOINED`). A worker joins a step with a
    /// compare-and-swap that adds 1 to `joined` while the step is open, and
    /// takes the 1 away when done.
    step: Padded<AtomicU64>,
    /// Per worker (index 1 on; 0 unused): parked or about to park.
    asleep: Box<[AtomicBool]>,
    sleepers: AtomicUsize,
    panicked: AtomicBool,
    quit: AtomicBool,
    /// Held by the `run` in progress: a second `run` at the same time (from
    /// another thread, or from inside a step) panics instead of racing it.
    busy: AtomicBool,
}

// SAFETY: `job` is only written by `run` while it holds `busy`, between steps:
// the previous step is closed and its `joined` count is 0, so no worker reads
// it then, and none can start to (joining needs an open step). A worker reads
// `job` only after its compare-and-swap joined the step that `run` published
// (with release, after writing `job`), and stops before it takes its 1 from
// `joined` (release); `run` closes the step and does not return before it sees
// `joined` at 0 (acquire). So every read of a step's `job` happens before the
// `run` that published it returns, and a worker that comes after the step was
// closed fails to join it (its compare-and-swap expects the word without
// CLOSED) and never reads `job`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// A value alone on its own 128-byte cache line (Apple's cache line; twice
/// x86's): aligned to 128 and padded to 128, so a counter the pool's threads
/// all write does not share its line with anything they read.
#[repr(align(128))]
pub(crate) struct Padded<T>(pub T);
const _: () = assert!(std::mem::size_of::<Padded<AtomicUsize>>() == 128);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// A pointer handed to the pool's threads, each of which writes its own part.
pub(crate) struct SyncPtr<T>(pub *mut T);
// Copy whatever `T` is (a derive would ask `T: Copy`).
impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncPtr<T> {}
// SAFETY: users hand out disjoint ranges; see `Model::matvecs` and `Engine::forward`.
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// The pointer (a method, so that closures capture the whole `SyncPtr`).
    pub fn get(self) -> *mut T {
        self.0
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// The threads a step uses now (`set_threads`), the caller included.
    active: usize,
}

impl Pool {
    /// A pool of `threads` threads in all: the caller and `threads - 1` workers.
    pub fn new(threads: usize) -> Pool {
        let threads = threads.clamp(1, MAX_THREADS);
        let noop: &Job = &|_| {};
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(noop as *const Job),
            step: Padded(AtomicU64::new(CLOSED)),
            asleep: (0..threads).map(|_| AtomicBool::new(false)).collect(),
            sleepers: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            busy: AtomicBool::new(false),
        });
        let workers = (1..threads)
            .map(|i| {
                let shared = shared.clone();
                thread::Builder::new()
                    .name(format!("airt-engine-{i}"))
                    .spawn(move || worker(&shared, i))
                    .expect("cannot start an engine thread")
            })
            .collect();
        Pool { shared, workers, active: threads }
    }

    /// `AIRT_THREADS` if set, else the CPUs this process may use.
    pub fn default_threads() -> usize {
        Self::threads_from_env().unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()))
    }

    /// Threads for passes of one token (writing): `AIRT_THREADS` if
    /// set, else the performance cores where the system tells them apart
    /// (macOS), else `default_threads`. Such a pass is a few hundred short
    /// steps, and a slower core that takes the last piece of a step holds up
    /// the others.
    pub fn default_write_threads() -> usize {
        let all = Self::default_threads();
        if Self::threads_from_env().is_some() {
            return all;
        }
        performance_cores().map_or(all, |n| n.clamp(1, all))
    }

    fn threads_from_env() -> Option<usize> {
        std::env::var("AIRT_THREADS").ok().and_then(|v| v.trim().parse().ok()).filter(|&n: &usize| n >= 1)
    }

    /// The threads a step uses now (`set_threads`), the caller included.
    pub fn threads(&self) -> usize {
        self.active
    }

    /// The threads the pool has, the caller included.
    pub fn max_threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Use only the first `threads` threads (1 to `max_threads`) for the
    /// following steps. The workers left out park at the next step and cost
    /// nothing until a step wants them again.
    pub fn set_threads(&mut self, threads: usize) {
        self.active = threads.clamp(1, self.max_threads());
    }

    /// Run a step: `f(0)` on the calling thread, and `f(i)` on each worker `i`
    /// (below `threads()`) that joins before `f(0)` returns; return when all of
    /// these have finished. Not every `i` runs, and a worker may join late or
    /// not at all, so `f` must do the whole step when it runs alone: take
    /// pieces of work from a shared counter until none is left. Each `i` runs
    /// on one thread at a time. A panic in a worker is raised here.
    ///
    /// One step at a time: calling `run` while another `run` of the same pool
    /// is in progress (from another thread, or from inside `f`) panics.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.active == 1 {
            f(0);
            return;
        }
        let s = &*self.shared;
        if s.busy.swap(true, Ordering::Acquire) {
            panic!("Pool::run called while the pool is already running a step");
        }
        // Lets go of `busy` on every way out, a panic included.
        struct Release<'a>(&'a AtomicBool);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _release = Release(&s.busy);
        let before = s.step.load(Ordering::Relaxed);
        debug_assert!(before & CLOSED != 0 && before & JOINED == 0);
        // SAFETY: the previous step is closed and nobody is in it (see
        // `Shared`), so no worker reads `job` now; the lifetime is erased
        // because `run` does not return before every worker that joined this
        // step has finished with it, and no other can join after.
        unsafe { *s.job.get() = std::mem::transmute::<&(dyn Fn(usize) + Sync), *const Job>(f) };
        let epoch = (epoch_of(before) + 1) & (u64::MAX >> EPOCH_SHIFT);
        s.step.store(epoch << EPOCH_SHIFT | (self.active as u64) << LIMIT_SHIFT, Ordering::SeqCst);
        // Wake the workers this step may use that went to sleep. A worker
        // announces its sleep before it looks at the step a last time, and we
        // look after publishing the step: one of us sees the other.
        if s.sleepers.load(Ordering::SeqCst) > 0 {
            for (i, w) in self.workers.iter().enumerate().take(self.active - 1) {
                if s.asleep[i + 1].load(Ordering::SeqCst) {
                    w.thread().unpark();
                }
            }
        }
        let mine = panic::catch_unwind(AssertUnwindSafe(|| f(0)));
        // Close the step: no worker joins it after this. Then wait for those in it.
        let mut w = s.step.fetch_or(CLOSED, Ordering::Acquire) | CLOSED;
        let mut spins = 0u32;
        while w & JOINED != 0 {
            spins += 1;
            if spins < SPINS {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
            w = s.step.load(Ordering::Acquire);
        }
        if let Err(e) = mine {
            panic::resume_unwind(e);
        }
        if s.panicked.swap(false, Ordering::Relaxed) {
            panic!("an engine thread panicked");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::SeqCst);
        for w in &self.workers {
            w.thread().unpark();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Whether worker `i` may join the step in word `w` now.
fn joinable(w: u64, i: usize) -> bool {
    w & CLOSED == 0 && i < limit_of(w)
}

fn worker(s: &Shared, i: usize) {
    // The last step this worker ran or passed over: none yet (epoch 0 is the
    // pool's start; a step published before this thread started is still new to it).
    let mut seen = 0;
    let mut spins = 0u32;
    loop {
        if s.quit.load(Ordering::Relaxed) {
            return;
        }
        let w = s.step.load(Ordering::Acquire);
        if epoch_of(w) != seen {
            if !joinable(w, i) {
                // Closed before we came, or not for us. A step that leaves us
                // out is a pass on fewer threads (writing): go to sleep at once
                // rather than spin through it.
                seen = epoch_of(w);
                if i >= limit_of(w) {
                    spins = SPINS + YIELDS;
                }
                continue;
            }
            // Join, unless the step closed (or another worker joined: retry).
            if s.step.compare_exchange_weak(w, w + 1, Ordering::Acquire, Ordering::Relaxed).is_err() {
                continue;
            }
            seen = epoch_of(w);
            // SAFETY: see `Shared`: we joined the step, so `job` is this
            // step's and stays valid until we take our 1 from `joined`.
            let job = unsafe { &**s.job.get() };
            if panic::catch_unwind(AssertUnwindSafe(|| job(i))).is_err() {
                s.panicked.store(true, Ordering::Relaxed);
            }
            s.step.fetch_sub(1, Ordering::Release);
            spins = 0;
            continue;
        }
        spins += 1;
        if spins < SPINS {
            std::hint::spin_loop();
        } else if spins < SPINS + YIELDS {
            thread::yield_now();
        } else {
            // Announce the sleep, then look again: `run` publishes a step
            // before it looks for sleepers, so one of us sees the other.
            s.asleep[i].store(true, Ordering::SeqCst);
            s.sleepers.fetch_add(1, Ordering::SeqCst);
            let w = s.step.load(Ordering::SeqCst);
            let ready = epoch_of(w) != seen && joinable(w, i);
            if !ready && !s.quit.load(Ordering::SeqCst) {
                thread::park();
            }
            s.sleepers.fetch_sub(1, Ordering::SeqCst);
            s.asleep[i].store(false, Ordering::SeqCst);
            spins = 0;
        }
    }
}

/// The performance cores, where the system tells them apart: macOS's
/// `hw.perflevel0.logicalcpu` (perflevel0 is the fastest kind of core).
#[cfg(target_os = "macos")]
fn performance_cores() -> Option<usize> {
    extern "C" {
        fn sysctlbyname(name: *const std::ffi::c_char, oldp: *mut std::ffi::c_void, oldlenp: *mut usize, newp: *mut std::ffi::c_void, newlen: usize) -> i32;
    }
    let mut n: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: a NUL-terminated name, and room for the 4-byte integer it holds.
    let r = unsafe { sysctlbyname(c"hw.perflevel0.logicalcpu".as_ptr(), (&mut n as *mut i32).cast(), &mut len, std::ptr::null_mut(), 0) };
    (r == 0 && len == std::mem::size_of::<i32>() && n >= 1).then_some(n as usize)
}

#[cfg(not(target_os = "macos"))]
fn performance_cores() -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};

    /// A step as the engine's: `pieces` pieces handed out from a counter, each
    /// adding its number (plus `base`) to `total`; returns the threads that took part.
    fn counted_step(pool: &Pool, pieces: u64, base: u64, total: &AtomicU64) -> u64 {
        let next = AtomicU64::new(0);
        let who = AtomicU64::new(0);
        pool.run(&|i| loop {
            let p = next.fetch_add(1, Ordering::Relaxed);
            if p >= pieces {
                break;
            }
            who.fetch_or(1 << i, Ordering::Relaxed);
            total.fetch_add(base + p, Ordering::Relaxed);
        });
        who.load(Ordering::Relaxed)
    }

    /// Wait (up to 10 s) until `cond` holds.
    fn wait_for(what: &str, cond: impl Fn() -> bool) {
        let t = Instant::now();
        while !cond() {
            assert!(t.elapsed() < Duration::from_secs(10), "timed out waiting: {what}");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn every_step_does_all_its_work() {
        for threads in [1, 2, 5] {
            let pool = Pool::new(threads);
            assert_eq!(pool.threads(), threads);
            let total = AtomicU64::new(0);
            let mut seen = 0;
            for step in 0..2000u64 {
                seen |= counted_step(&pool, 16, step * 100, &total);
            }
            let want: u64 = (0..2000u64).map(|s| 16 * s * 100 + (0..16).sum::<u64>()).sum();
            assert_eq!(total.load(Ordering::Relaxed), want);
            assert!(seen & 1 == 1 && seen < 1 << threads, "threads {threads}: {seen:b}");
        }
    }

    /// Steps whose job is still read after `run` returned would see the
    /// step's flag poisoned (the flags are never freed, so reading one late is
    /// safe here). The caller's share returns at once in half the steps, so the
    /// workers come late to many.
    #[test]
    fn late_workers_never_run_a_finished_step() {
        let busy: Vec<_> = (0..8).map(|_| Arc::new(AtomicBool::new(true))).collect();
        // Oversubscribe the CPUs, so that workers lose their CPU at any point.
        let hogs: Vec<_> = busy
            .iter()
            .map(|b| {
                let b = b.clone();
                thread::spawn(move || {
                    while b.load(Ordering::Relaxed) {
                        std::hint::spin_loop();
                    }
                })
            })
            .collect();
        let bad = AtomicUsize::new(0);
        let ran = AtomicUsize::new(0);
        let pool = Pool::new(6);
        let mut flags: Vec<Box<AtomicBool>> = Vec::new();
        for step in 0..20_000 {
            let open = Box::new(AtomicBool::new(true));
            let (open_ref, bad, ran) = (&*open, &bad, &ran);
            pool.run(&move |i| {
                if i == 0 && step % 2 == 0 {
                    for _ in 0..500 {
                        std::hint::spin_loop();
                    }
                }
                if i > 0 {
                    if !open_ref.load(Ordering::SeqCst) {
                        bad.fetch_add(1, Ordering::SeqCst);
                    }
                    ran.fetch_add(1, Ordering::Relaxed);
                    // Linger in some steps, so that the caller has to wait for us.
                    if step % 7 == 0 {
                        for _ in 0..1000 {
                            std::hint::spin_loop();
                        }
                    }
                    if !open_ref.load(Ordering::SeqCst) {
                        bad.fetch_add(1, Ordering::SeqCst);
                    }
                }
            });
            open.store(false, Ordering::SeqCst);
            flags.push(open);
        }
        // Give a late worker time to show itself.
        thread::sleep(Duration::from_millis(50));
        for b in &busy {
            b.store(false, Ordering::Relaxed);
        }
        for h in hogs {
            h.join().unwrap();
        }
        drop(pool);
        assert_eq!(bad.load(Ordering::SeqCst), 0, "workers ran a step after it had returned");
        assert!(ran.load(Ordering::Relaxed) > 0, "no worker ever joined a step");
    }

    #[test]
    fn workers_wake_up_after_parking() {
        let mut pool = Pool::new(4);
        for round in 0..3 {
            if round == 2 {
                // Parked because a step left them out, not for lack of steps.
                pool.set_threads(2);
                pool.run(&|_| {});
                pool.set_threads(4);
            }
            wait_for("every worker parks", || pool.shared.sleepers.load(Ordering::SeqCst) == 3);
            // The caller's share waits until all three workers have joined.
            let joined = AtomicUsize::new(0);
            let t = Instant::now();
            pool.run(&|i| {
                if i == 0 {
                    while joined.load(Ordering::SeqCst) < 3 {
                        assert!(t.elapsed() < Duration::from_secs(10), "round {round}: parked workers did not wake");
                        std::hint::spin_loop();
                    }
                } else {
                    joined.fetch_add(1, Ordering::SeqCst);
                }
            });
        }
    }

    #[test]
    fn steps_use_only_the_threads_set() {
        let mut pool = Pool::new(8);
        assert_eq!((pool.threads(), pool.max_threads()), (8, 8));
        pool.set_threads(3);
        assert_eq!(pool.threads(), 3);
        let total = AtomicU64::new(0);
        let mut seen = 0;
        let t = Instant::now();
        // Many steps, long enough for the workers left out to park.
        while t.elapsed() < Duration::from_millis(300) {
            seen |= counted_step(&pool, 64, 0, &total);
        }
        assert!(seen < 1 << 3, "a worker above the set threads ran: {seen:b}");
        // Workers 3 to 7 sleep through it.
        wait_for("the workers left out park", || (3..8).all(|i| pool.shared.asleep[i].load(Ordering::SeqCst)));
        // All again: every worker can take part.
        pool.set_threads(8);
        let mut seen = 0;
        let t = Instant::now();
        while seen != 0xff {
            assert!(t.elapsed() < Duration::from_secs(10), "workers missing after set_threads(8): {seen:b}");
            let next = AtomicUsize::new(0);
            let who = AtomicU64::new(0);
            pool.run(&|i| {
                who.fetch_or(1 << i, Ordering::Relaxed);
                // Enough pieces, each slow enough, that the workers get some.
                while next.fetch_add(1, Ordering::Relaxed) < 64 {
                    thread::sleep(Duration::from_micros(50));
                }
            });
            seen |= who.load(Ordering::Relaxed);
        }
        // Beyond the pool's threads, and 0, are clamped.
        pool.set_threads(100);
        assert_eq!(pool.threads(), 8);
        pool.set_threads(0);
        assert_eq!(pool.threads(), 1);
    }

    /// Pools of 1 to 8 threads at once, more threads than CPUs, each step
    /// checked: every piece done once.
    #[test]
    fn many_steps_when_oversubscribed() {
        thread::scope(|sc| {
            for threads in 1..=8 {
                sc.spawn(move || {
                    let mut pool = Pool::new(threads);
                    for step in 0..5000u64 {
                        // Now and then fewer threads, as a writing pass.
                        pool.set_threads(if step % 50 < 10 { 1 + threads / 2 } else { threads });
                        let total = AtomicU64::new(0);
                        let pieces = 1 + step % 40;
                        counted_step(&pool, pieces, step, &total);
                        assert_eq!(total.load(Ordering::Relaxed), pieces * step + pieces * (pieces - 1) / 2, "threads {threads} step {step}");
                    }
                });
            }
        });
    }

    #[test]
    fn a_panic_in_a_worker_reaches_the_caller() {
        let pool = Pool::new(3);
        for _ in 0..20 {
            // The caller's share waits for a worker to join (and fail).
            let joined = AtomicBool::new(false);
            let t = Instant::now();
            let r = panic::catch_unwind(AssertUnwindSafe(|| {
                pool.run(&|i| {
                    if i == 0 {
                        while !joined.load(Ordering::SeqCst) {
                            assert!(t.elapsed() < Duration::from_secs(10), "no worker joined");
                            std::hint::spin_loop();
                        }
                    } else {
                        joined.store(true, Ordering::SeqCst);
                        panic!("worker {i} fails");
                    }
                })
            }));
            assert!(r.is_err() && joined.load(Ordering::SeqCst), "the worker's panic did not reach the caller");
            // The pool still works afterwards.
            let total = AtomicU64::new(0);
            counted_step(&pool, 10, 0, &total);
            assert_eq!(total.load(Ordering::Relaxed), 45);
        }
    }

    #[test]
    fn a_second_run_at_the_same_time_panics() {
        // From inside a step.
        let pool = Pool::new(2);
        let r = panic::catch_unwind(AssertUnwindSafe(|| pool.run(&|i| if i == 0 { pool.run(&|_| {}) })));
        assert!(r.is_err());
        // From another thread, while a step runs.
        let started = AtomicBool::new(false);
        let release = AtomicBool::new(false);
        thread::scope(|sc| {
            sc.spawn(|| {
                pool.run(&|i| {
                    if i == 0 {
                        started.store(true, Ordering::SeqCst);
                        while !release.load(Ordering::SeqCst) {
                            std::hint::spin_loop();
                        }
                    }
                })
            });
            while !started.load(Ordering::SeqCst) {
                std::hint::spin_loop();
            }
            let r = panic::catch_unwind(AssertUnwindSafe(|| pool.run(&|_| {})));
            release.store(true, Ordering::SeqCst);
            assert!(r.is_err());
        });
        // Free again afterwards.
        let total = AtomicU64::new(0);
        counted_step(&pool, 10, 0, &total);
        assert_eq!(total.load(Ordering::Relaxed), 45);
    }

    #[test]
    fn performance_cores_are_at_most_all() {
        let all = thread::available_parallelism().map_or(1, |n| n.get());
        if let Some(n) = performance_cores() {
            assert!(n >= 1 && n <= all, "{n} of {all}");
        }
    }
}
