//! "Guarding view memory ahead" on a thread of its own, beside the
//! submitting thread (`VICTORY_GUARD_BESIDE=1` or `=2`; off by default).
//!
//! After a submission's one write-watch asking, the view memory its lists
//! refresh is guarded in one go (`crate::watch::guard_ahead`, from
//! readmet3xt-lab/foxhound dd8c48abb): the walk of the lists' steps for the
//! ranges (`super::guarded_refreshes`), then the guards' protection changes,
//! the pages they found written noted in the journal and published. Some 4 ms
//! a frame of the submitting thread (run s-both10: 3.98-4.72 ms, 260
//! protection changes 2.2 ms of it), and nothing on that thread needs it
//! before the refreshes: what comes between, "title bytes under flights'
//! writes" (1.6-1.9 ms) and the planning of the refreshes in front (0.8 ms),
//! does not read what it guards or publishes.
//!
//! With the switch the walk and the guarding are a job for the thread kept
//! for it, begun where they were done, and waited for:
//! - `=1`: before the refreshes in front copy anything (where their planning
//!   ends), or before the steps if there are none: what the refreshes find is
//!   what they found without the switch;
//! - `=2`: before the lists' steps, the refreshes in front running beside it
//!   too. A refresh of a range the guarding has not published yet guards it
//!   itself (`crate::watch::writes`), as with `VICTORY_GUARD_BATCH=0`; the
//!   guarding holds its blocks (`Askings`) while it notes them, so the two
//!   never note the same block at once, and a block noted twice is only
//!   copied once more.
//!
//! Nothing is seen later than before: the guarding is the same call on the
//! same ranges after the same asking, and either way every refresh of view
//! memory reads its range only once its pages are noted and published, by
//! the guarding or by itself. The job holds pointers to the submission's
//! lists: the [`Beside`] it returns waits for it when dropped, so it never
//! outlives them (a panic or an early return included).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::HostList;

/// `VICTORY_GUARD_BESIDE`: 0 off, 1 waited for before the refreshes in front,
/// 2 before the lists' steps.
pub(super) fn guard_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_GUARD_BESIDE").ok().as_deref()))
}

fn mode_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Since the last line: jobs, their nanoseconds on the thread, waits of the
/// submitting thread that found the job not done, their nanoseconds, and
/// jobs done on the submitting thread (no thread to give them to).
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// When a job is done, read with no lock.
struct Done {
    done: Mutex<bool>,
    told: Condvar,
    is_done: AtomicBool,
}

impl Done {
    fn set(&self) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.is_done.store(true, Ordering::Release);
        self.told.notify_all();
    }
}

/// A job given to the thread beside ([`run`]); waited for by [`Beside::wait`]
/// or when dropped.
pub(super) struct Beside(Option<Arc<Done>>);

impl Beside {
    /// Until the job is done (at once if it is, or was waited for).
    pub(super) fn wait(&mut self) {
        let Some(done) = self.0.take() else {
            return;
        };
        if done.is_done.load(Ordering::Acquire) {
            return;
        }
        let began = std::time::Instant::now();
        let mut is = done.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*is {
            is = done.told.wait(is).unwrap_or_else(|e| e.into_inner());
        }
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
        COUNTS[3].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        self.wait();
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// `job` on the thread kept for it, after those given it before; here and now
/// if there is no such thread. Its [`Beside`] waits for it.
fn run(job: Job) -> Beside {
    static THREAD: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = std::sync::OnceLock::new();
    let done = Arc::new(Done { done: Mutex::new(false), told: Condvar::new(), is_done: AtomicBool::new(false) });
    let told = done.clone();
    let job: Job = Box::new(move || {
        let began = std::time::Instant::now();
        // (However it ends, the submitting thread that waits goes on: a
        // range not guarded here is guarded by its own refresh.)
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        COUNTS[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        told.set();
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-guard".into())
            .spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-guard");
                // (The submitting thread waits for it: above normal as that
                // thread is, unless `VICTORY_HELPER_PRIORITY` says what our
                // helpers run at; as `crate::watch`'s asking thread.)
                if std::env::var_os("VICTORY_HELPER_PRIORITY").is_none() {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
                    // SAFETY: this thread's own priority.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
                }
                jobs.into_iter().for_each(|job| job())
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    let sent = match thread {
        Some(send) => send.lock().unwrap_or_else(|e| e.into_inner()).send(job).map_err(|e| e.0),
        None => Err(job),
    };
    if let Err(job) = sent {
        COUNTS[4].fetch_add(1, Ordering::Relaxed);
        job();
    }
    Beside(Some(done))
}

/// The submission's lists, for the job: they outlive it, as the [`Beside`]
/// that waits for it is dropped before them.
struct Lists(Vec<*const HostList>);

// SAFETY: the lists outlive the job (see `Lists`), and a list's steps are
// read under its own lock (`HostList::deferred`).
unsafe impl Send for Lists {}

/// [`crate::watch::guard_ahead`] of the view memory `runs` refresh, begun on
/// the thread beside.
pub(super) fn guard(runs: &[&HostList]) -> Beside {
    let lists = Lists(runs.iter().map(|&list| std::ptr::from_ref(list)).collect());
    run(Box::new(move || {
        let lists = lists;
        // SAFETY: as `Lists` says.
        let runs: Vec<&HostList> = lists.0.iter().map(|&list| unsafe { &*list }).collect();
        crate::watch::guard_ahead(&super::guarded_refreshes(&runs));
    }))
}

/// The line, with the submit clock's (only once something was given to the
/// thread).
pub(super) fn line(frames: f64) {
    let c: Vec<u64> = COUNTS.iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
    if frames <= 0.0 || c.iter().all(|&n| n == 0) {
        return;
    }
    tracing::info!("{}", text(&c.iter().map(|&n| n as f64 / frames).collect::<Vec<_>>()));
}

fn text(c: &[f64]) -> String {
    format!(
        "guarding view memory ahead beside the submitting thread per frame (VICTORY_GUARD_BESIDE={}): {:.1} jobs, {:.2} ms on that thread; \
         the submitting thread waited for {:.1} of them {:.2} ms; {:.1} done on the submitting thread (no thread)",
        guard_mode(),
        c[0],
        c[1] / 1e6,
        c[2],
        c[3] / 1e6,
        c[4],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mode_is_read_from_its_value() {
        assert_eq!(mode_of(None), 0);
        assert_eq!(mode_of(Some("0")), 0);
        assert_eq!(mode_of(Some("1")), 1);
        assert_eq!(mode_of(Some(" 2 ")), 2);
        assert_eq!(mode_of(Some("yes")), 0);
    }

    #[test]
    fn a_job_beside_is_done_before_its_wait_returns() {
        let seen = Arc::new(AtomicBool::new(false));
        let ran = seen.clone();
        let mut beside = run(Box::new(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            ran.store(true, Ordering::Release);
        }));
        beside.wait();
        assert!(seen.load(Ordering::Acquire));
        // Waited for once: again, at once.
        beside.wait();
    }

    #[test]
    fn a_job_beside_is_waited_for_when_dropped_and_a_panic_ends_it() {
        let seen = Arc::new(AtomicBool::new(false));
        let ran = seen.clone();
        drop(run(Box::new(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            ran.store(true, Ordering::Release);
        })));
        assert!(seen.load(Ordering::Acquire));
        // A job that panics still lets its waiter go, and the thread goes on.
        drop(run(Box::new(|| panic!("a job beside that panics"))));
        let after = Arc::new(AtomicBool::new(false));
        let ran = after.clone();
        drop(run(Box::new(move || ran.store(true, Ordering::Release))));
        assert!(after.load(Ordering::Acquire));
    }

    #[test]
    fn jobs_run_in_the_order_given() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut waits: Vec<Beside> = (0..8)
            .map(|i| {
                let order = order.clone();
                run(Box::new(move || order.lock().unwrap().push(i)))
            })
            .collect();
        waits.iter_mut().for_each(Beside::wait);
        assert_eq!(*order.lock().unwrap(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn the_line_says_what_was_counted() {
        let line = text(&[22.0, 4.25e6, 3.0, 0.5e6, 0.0]);
        assert!(line.contains("22.0 jobs, 4.25 ms on that thread"), "{line}");
        assert!(line.contains("waited for 3.0 of them 0.50 ms"), "{line}");
    }
}
