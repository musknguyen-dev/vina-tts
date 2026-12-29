//! A small fork-join pool for very short parallel regions.
//!
//! One audio frame runs about 130 matrix products, most of them a few tens of
//! microseconds long, so handing work out has to cost next to nothing. Idle
//! workers spin briefly before they sleep, tasks are claimed one at a time
//! (which balances performance and efficiency cores by itself), and the caller
//! waits for the *tasks*, never for the workers: a worker the operating system
//! has not woken up yet simply misses the round instead of holding it up.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// How long an idle worker keeps looking for the next region before sleeping.
const SPIN: Duration = Duration::from_micros(150);

const MAX_TASKS: usize = u16::MAX as usize;

thread_local! {
    /// Which thread of its pool this is; the caller of a region is number 0.
    static ME: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

type Task<'a> = dyn Fn(usize) + Sync + 'a;

struct Shared {
    /// `epoch << 32 | tasks << 16 | next task`. All three change together, so
    /// a finished region stays finished: a late worker can neither take a task
    /// from it nor one of a newer region it has not looked at yet.
    ticket: AtomicU64,
    done: AtomicUsize,
    panicked: AtomicBool,
    /// The two halves of the `&dyn Fn` fat pointer of the current region.
    job: [AtomicUsize; 2],
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
    quit: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    /// Held while a region runs. A second caller runs its work inline.
    busy: Mutex<()>,
}

impl Shared {
    /// Run tasks of region `epoch` until none are left.
    fn work(&self, epoch: u32) {
        // Read before claiming. If a claim succeeds the region is still live,
        // so these were its values: the owner only replaces them after every
        // task of the region has finished.
        let job = [self.job[0].load(Acquire), self.job[1].load(Acquire)];
        loop {
            let t = self.ticket.load(Acquire);
            let (tasks, next) = ((t >> 16) as u16, t as u16);
            if (t >> 32) as u32 != epoch || next >= tasks {
                return;
            }
            if self.ticket.compare_exchange_weak(t, t + 1, AcqRel, Relaxed).is_err() {
                continue;
            }
            // SAFETY: the claim proves the region is live, and `run` does not
            // return (so the closure stays borrowed) until `done == tasks`.
            let f: &Task = unsafe { std::mem::transmute::<[usize; 2], &Task>(job) };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(next as usize))).is_err() {
                self.panicked.store(true, Release);
            }
            self.done.fetch_add(1, AcqRel);
        }
    }

    fn worker(&self) {
        let mut seen = 0u32;
        loop {
            let start = Instant::now();
            let mut spins = 0u32;
            let epoch = loop {
                let e = (self.ticket.load(Acquire) >> 32) as u32;
                if e != seen {
                    break e;
                }
                spins += 1;
                if spins % 64 == 0 && start.elapsed() > SPIN {
                    let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                    self.sleepers.fetch_add(1, SeqCst);
                    while (self.ticket.load(SeqCst) >> 32) as u32 == seen && !self.quit.load(Acquire) {
                        guard = self.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    self.sleepers.fetch_sub(1, SeqCst);
                }
                if self.quit.load(Acquire) {
                    return;
                }
                std::hint::spin_loop();
            };
            seen = epoch;
            self.work(epoch);
        }
    }
}

impl Pool {
    /// `threads` counts the calling thread; 0 picks a default for this CPU.
    pub fn new(threads: usize) -> Self {
        let threads = if threads == 0 { default_threads() } else { threads.min(64) };
        let shared = Arc::new(Shared {
            ticket: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            job: [AtomicUsize::new(0), AtomicUsize::new(0)],
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            wake: Condvar::new(),
            quit: AtomicBool::new(false),
        });
        let workers = (1..threads)
            .filter_map(|i| {
                let s = shared.clone();
                std::thread::Builder::new()
                    .name(format!("vina-{i}"))
                    .spawn(move || {
                        ME.set(i);
                        s.worker()
                    })
                    .ok()
            })
            .collect();
        Self { shared, workers, busy: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Call `f(0..tasks)`, spread over the pool, and return when all are done.
    pub fn run(&self, tasks: usize, f: impl Fn(usize) + Sync) {
        if tasks > MAX_TASKS {
            let per = tasks.div_ceil(MAX_TASKS);
            return self.region(tasks.div_ceil(per), &|i| (i * per..tasks.min((i + 1) * per)).for_each(&f));
        }
        self.region(tasks, &f);
    }

    /// Like [`Pool::run`], but the same task goes to the same thread each time
    /// as far as possible: what it reads may still be in the cache of that
    /// core. Threads that are done take tasks from the far end of others.
    pub fn run_near(&self, tasks: usize, f: impl Fn(usize) + Sync) {
        /// Alone on its cache line.
        #[repr(align(64))]
        struct Queue(AtomicU64);
        let n = self.threads();
        if tasks <= 1 || n == 1 || tasks > MAX_TASKS {
            return self.run(tasks, f);
        }
        // `from << 32 | to`
        let queues: [Queue; 64] = std::array::from_fn(|i| {
            let at = |i: usize| (tasks * i.min(n) / n) as u64;
            Queue(AtomicU64::new(at(i) << 32 | at(i + 1)))
        });
        let take = |q: &Queue, front: bool| {
            let mut v = q.0.load(Acquire);
            loop {
                if v >> 32 >= v & 0xffff_ffff {
                    return None;
                }
                let rest = if front { v + (1 << 32) } else { v - 1 };
                match q.0.compare_exchange_weak(v, rest, AcqRel, Acquire) {
                    Ok(_) => break,
                    Err(now) => v = now,
                }
            }
            Some(if front { v >> 32 } else { (v & 0xffff_ffff) - 1 } as usize)
        };
        self.run(n, |_| {
            let me = ME.get() % n;
            while let Some(i) = take(&queues[me], true) {
                f(i);
            }
            for other in 1..n {
                while let Some(i) = take(&queues[(me + other) % n], false) {
                    f(i);
                }
            }
        });
    }

    fn region(&self, tasks: usize, f: &Task) {
        let guard = if tasks > 1 && !self.workers.is_empty() { self.busy.try_lock().ok() } else { None };
        let Some(_guard) = guard else {
            (0..tasks).for_each(f);
            return;
        };
        let s = &*self.shared;
        // SAFETY: only splits the fat pointer; see `Shared::work` for its use.
        let job = unsafe { std::mem::transmute::<&Task, [usize; 2]>(f) };
        s.job[0].store(job[0], Release);
        s.job[1].store(job[1], Release);
        s.done.store(0, Release);
        let epoch = ((s.ticket.load(Relaxed) >> 32) as u32).wrapping_add(1);
        s.ticket.store((epoch as u64) << 32 | (tasks as u64) << 16, SeqCst);
        if s.sleepers.load(SeqCst) > 0 {
            drop(s.lock.lock().unwrap_or_else(|e| e.into_inner()));
            s.wake.notify_all();
        }
        s.work(epoch);
        let mut spins = 0u32;
        while s.done.load(Acquire) < tasks {
            spins += 1;
            if spins % 4096 == 0 {
                // A worker holding a task was descheduled: give it the core.
                std::thread::yield_now();
            }
            std::hint::spin_loop();
        }
        if s.panicked.swap(false, AcqRel) {
            panic!("a parallel task panicked");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Release);
        drop(self.shared.lock.lock().unwrap_or_else(|e| e.into_inner()));
        self.shared.wake.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Synthesis is limited by memory bandwidth, not by core count: hyper-threads
/// and cores past the first eight or so add heat, not speed.
fn default_threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    match logical {
        0..=2 => logical,
        3..=5 => logical - 1,
        n => (n / 2).clamp(4, 8),
    }
}

/// A raw pointer that may cross threads. Callers write disjoint ranges.
#[derive(Clone, Copy)]
pub(crate) struct Shared2<T>(*mut T);
unsafe impl<T> Send for Shared2<T> {}
unsafe impl<T> Sync for Shared2<T> {}
impl<T> Shared2<T> {
    pub fn new(s: &mut [T]) -> Self {
        Self(s.as_mut_ptr())
    }
    /// # Safety
    /// `offset..offset + len` must be in bounds and not aliased elsewhere.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, offset: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(offset), len)
    }
    pub unsafe fn at(&self, offset: usize) -> *mut T {
        self.0.add(offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once() {
        let pool = Pool::new(6);
        for round in 0..3000 {
            let n = round % 37;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            let hit = |i: usize| {
                hits[i].fetch_add(1, Relaxed);
            };
            if round % 2 == 0 {
                pool.run(n, hit);
            } else {
                pool.run_near(n, hit);
            }
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
        }
    }

    /// Tiny regions of growing size leave workers arriving late all the time;
    /// one of them must not run a task of a region that is still being set up.
    #[test]
    fn late_workers_do_not_disturb_the_next_region() {
        let pool = Pool::new(8);
        for round in 0..200_000usize {
            let n = [2, 40, 3, 64][round % 4];
            let hits = [const { AtomicUsize::new(0) }; 64];
            pool.run(n, |i| {
                hits[i].fetch_add(round + 1, Relaxed);
            });
            assert!(hits[..n].iter().all(|h| h.load(Relaxed) == round + 1), "round {round}");
        }
        let count = AtomicUsize::new(0);
        pool.run(200_001, |_| {
            count.fetch_add(1, Relaxed);
        });
        assert_eq!(count.load(Relaxed), 200_001);
    }

    #[test]
    fn nested_and_concurrent_calls_complete() {
        let pool = Pool::new(4);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..300 {
                        let sum = AtomicUsize::new(0);
                        pool.run(8, |i| {
                            pool.run(3, |j| {
                                sum.fetch_add(i * j, Relaxed);
                            })
                        });
                        assert_eq!(sum.load(Relaxed), 28 * 3);
                    }
                });
            }
        });
    }

    #[test]
    #[should_panic(expected = "a parallel task panicked")]
    fn a_panic_reaches_the_caller() {
        Pool::new(3).run(50, |i| assert!(i != 31));
    }
}
