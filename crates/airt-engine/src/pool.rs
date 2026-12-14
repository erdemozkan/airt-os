//! A small thread pool for the forward pass (no dependencies).
//!
//! A token's forward pass is about a hundred short parallel steps (one per
//! group of matrix-vector products), each a few to a few hundred
//! microseconds, so waking threads through the OS for each would cost more
//! than it saves. Workers therefore spin on a shared counter between steps,
//! then yield, and only park after a while without work (between requests).
//! The caller takes part in every step as worker 0.

use std::cell::UnsafeCell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Spins before a waiting worker starts yielding, then yields before it parks.
const SPINS: u32 = 20_000;
const YIELDS: u32 = 200;

type Job = dyn Fn(usize) + Sync;

struct Shared {
    /// The current step; written by `run` before `epoch` moves on, read by
    /// workers after they see the new epoch, valid until `pending` is 0.
    job: UnsafeCell<*const Job>,
    epoch: AtomicUsize,
    /// Workers still running the current step.
    pending: AtomicUsize,
    sleepers: AtomicUsize,
    panicked: AtomicBool,
    quit: AtomicBool,
    /// Held by the `run` in progress: a second `run` at the same time (from
    /// another thread, or from inside a step) panics instead of racing it.
    busy: AtomicBool,
}

// SAFETY: `job` is only written by `run` while it holds `busy` and no worker
// reads it (every worker has finished the previous step: `pending` is 0), and
// read by workers after an acquire of the epoch that `run` released after
// writing it.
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
}

impl Pool {
    /// A pool of `threads` threads in all: the caller and `threads - 1` workers.
    pub fn new(threads: usize) -> Pool {
        let threads = threads.max(1);
        let noop: &Job = &|_| {};
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(noop as *const Job),
            epoch: AtomicUsize::new(0),
            pending: AtomicUsize::new(0),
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
        Pool { shared, workers }
    }

    /// `AIRT_THREADS` if set, else the CPUs this process may use.
    pub fn default_threads() -> usize {
        std::env::var("AIRT_THREADS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n: &usize| n >= 1)
            .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()))
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Run `f(i)` for every thread index `i` (0 on the calling thread) and
    /// return when all have finished. A panic in a worker is raised here.
    ///
    /// One step at a time: calling `run` while another `run` of the same pool
    /// is in progress (from another thread, or from inside `f`) panics.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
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
        // SAFETY: every worker finished the previous step (pending is 0), so
        // none reads `job` now; the lifetime is erased because `run` does not
        // return before every worker has finished with it.
        unsafe { *s.job.get() = std::mem::transmute::<&(dyn Fn(usize) + Sync), *const Job>(f) };
        s.pending.store(self.workers.len(), Ordering::Relaxed);
        s.epoch.fetch_add(1, Ordering::SeqCst);
        if s.sleepers.load(Ordering::SeqCst) > 0 {
            for w in &self.workers {
                w.thread().unpark();
            }
        }
        let mine = panic::catch_unwind(AssertUnwindSafe(|| f(0)));
        let mut spins = 0u32;
        while s.pending.load(Ordering::Acquire) != 0 {
            spins += 1;
            if spins < SPINS {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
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

fn worker(s: &Shared, i: usize) {
    let mut seen = 0usize;
    loop {
        let mut spins = 0u32;
        loop {
            if s.quit.load(Ordering::Relaxed) {
                return;
            }
            if s.epoch.load(Ordering::Acquire) != seen {
                break;
            }
            spins += 1;
            if spins < SPINS {
                std::hint::spin_loop();
            } else if spins < SPINS + YIELDS {
                thread::yield_now();
            } else {
                // Announce the sleep, then look again: `run` moves the epoch
                // before it looks for sleepers, so one of us sees the other.
                s.sleepers.fetch_add(1, Ordering::SeqCst);
                if s.epoch.load(Ordering::SeqCst) == seen && !s.quit.load(Ordering::SeqCst) {
                    thread::park();
                }
                s.sleepers.fetch_sub(1, Ordering::SeqCst);
                spins = 0;
            }
        }
        seen = s.epoch.load(Ordering::Acquire);
        // SAFETY: see `Shared`: written before the epoch we just acquired,
        // and valid until we decrement `pending`.
        let job = unsafe { &**s.job.get() };
        if panic::catch_unwind(AssertUnwindSafe(|| job(i))).is_err() {
            s.panicked.store(true, Ordering::Relaxed);
        }
        s.pending.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn every_thread_runs_every_step() {
        for threads in [1, 2, 5] {
            let pool = Pool::new(threads);
            assert_eq!(pool.threads(), threads);
            let total = AtomicU64::new(0);
            for step in 0..2000u64 {
                pool.run(&|i| {
                    total.fetch_add(step * 10 + i as u64, Ordering::Relaxed);
                });
            }
            let per_step: u64 = (0..threads as u64).sum();
            let want: u64 = (0..2000u64).map(|s| s * 10 * threads as u64 + per_step).sum();
            assert_eq!(total.load(Ordering::Relaxed), want);
        }
    }

    #[test]
    fn workers_wake_up_after_parking() {
        let pool = Pool::new(3);
        let n = AtomicUsize::new(0);
        pool.run(&|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        thread::sleep(std::time::Duration::from_millis(300)); // long enough to park
        pool.run(&|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn a_panic_in_a_worker_reaches_the_caller() {
        let pool = Pool::new(2);
        let r = panic::catch_unwind(AssertUnwindSafe(|| pool.run(&|i| assert!(i != 1, "worker 1 fails"))));
        assert!(r.is_err());
        // The pool still works afterwards.
        let n = AtomicUsize::new(0);
        pool.run(&|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 2);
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
        let n = AtomicUsize::new(0);
        pool.run(&|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 2);
    }
}
