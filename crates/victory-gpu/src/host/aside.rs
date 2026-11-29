//! Work for a list that a thread of ours does while the title records on:
//! the pass over the heap's buffer views (`crate::draw`), which took 12 to 17
//! ms of one recording thread at the frame's first list that needs it, with
//! the submission of that list, and of those behind it, waiting.
//! `VICTORY_HEAP_PASS_ASIDE=0`: done where it is needed, as before.
//!
//! What it finds are refreshes of host copies, which are steps of the list
//! for its submission, and what it makes are descriptors, which the card
//! reads when the list runs: both are there when the list is closed
//! (`HostList::close` waits), and the refreshes stand at the place in the
//! list's steps where the pass was begun.
//!
//! Or rather, with `VICTORY_SWEEP_FIRST` (on), in the first list **given to
//! the card** in a frame that picks views from the heap ([`Sweeps`]); such a
//! list's close leaves them to its submission (`HostList::take_given`). The
//! pass is begun by whichever list is translated first, and lists are
//! translated on many threads, in no order: in a recording of 1,148 frames
//! (ReVIctory's) the title's scene data went up with a later list than the
//! first that reads it in four of ten, so that list ran on what the buffer
//! had held two frames before. From ReTerryDavis/ReVIctory b2a3e09a1
//! (ported by hand).

use std::sync::Arc;

use super::*;

/// A host copy, and the title memory of it (from, to).
pub(crate) type Refresh = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);

/// What is being found, until it is.
pub(crate) struct Coming(Mutex<Option<Arc<Vec<Refresh>>>>, std::sync::Condvar);

/// Since the last frame line: microseconds lists waited at their close.
pub(crate) static WAITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Coming {
    /// What was found.
    pub(crate) fn wait(&self) -> Arc<Vec<Refresh>> {
        let began = std::time::Instant::now();
        let _waiting = crate::timeline::span("a list's close waits for the heap's views");
        let mut found = self.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            // (Kept: a pass may be given to the list that began it and to a
            // frame's first list that picks, ReVIctory b2a3e09a1.)
            if let Some(found) = found.as_ref() {
                WAITED.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                return found.clone();
            }
            found = self.1.wait(found).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn found(&self, what: Vec<Refresh>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(what));
        self.1.notify_all();
    }

    /// What was found, if it was by now.
    fn now(&self) -> Option<Arc<Vec<Refresh>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Whether what the pass finds goes to the first list of a frame that picks
/// views from the heap, in the order of the submissions.
/// (`VICTORY_SWEEP_FIRST=0`: to the list that began it, at its close.)
/// From ReTerryDavis/ReVIctory b2a3e09a1.
pub(crate) fn sweep_first() -> bool {
    crate::toggled!("VICTORY_SWEEP_FIRST")
}

type Key = (usize, u64, u64);

fn key(r: &Refresh) -> Key {
    (Arc::as_ptr(&r.0) as usize, r.1, r.2)
}

/// The passes over a heap's buffer views, and what the frame being submitted
/// was given of them.
#[derive(Default)]
struct Sweeps {
    /// The heap, the pass begun last and the one before it.
    heap: usize,
    newest: Option<Arc<Coming>>,
    before: Option<Arc<Coming>>,
    /// The frame (by the presents so far) and what its lists were given.
    frame: Option<u64>,
    placed: std::collections::HashSet<Key, std::hash::BuildHasherDefault<AddressHash>>,
}

impl Sweeps {
    /// A pass over `heap` begins.
    fn begun(&mut self, heap: usize, coming: &Arc<Coming>) {
        if self.heap != heap {
            *self = Sweeps { heap, ..Default::default() };
        }
        self.before = self.newest.replace(coming.clone());
    }

    /// The pass a frame's first list takes: the newest if it has ended, or
    /// the one the list itself began, or the one before; else the newest has
    /// to be waited for.
    fn pass(&self, own: Option<&Arc<Coming>>) -> Option<Arc<Coming>> {
        let ended = |c: &&Arc<Coming>| c.now().is_some();
        let newest = self.newest.as_ref().filter(ended);
        newest.or(own).or(self.before.as_ref().filter(ended)).or(self.newest.as_ref()).cloned()
    }

    /// A list that picks views of `heap` is submitted in `frame`; `own`: the
    /// pass it began, if it did. The pass whose refreshes it is given, and
    /// whether it is the first of the frame.
    fn turn(&mut self, frame: u64, heap: usize, own: Option<&Arc<Coming>>) -> Option<(Arc<Coming>, bool)> {
        if self.heap != heap {
            // (Another heap than the passes are of: its own alone.)
            return own.map(|own| (own.clone(), true));
        }
        if self.frame != Some(frame) {
            self.frame = Some(frame);
            self.placed.clear();
            return self.pass(own).map(|pass| (pass, true));
        }
        own.map(|own| (own.clone(), false))
    }

    /// Of `found`, what the frame's lists were not given yet.
    fn rest(&mut self, found: &[Refresh]) -> Vec<Refresh> {
        found.iter().filter(|r| self.placed.insert(key(r))).cloned().collect()
    }
}

static SWEEPS: Mutex<Option<Sweeps>> = Mutex::new(None);
/// Presents so far.
static SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Since the last frame line: frames' first lists given the refreshes, those
/// of them that had not begun a pass themselves, the refreshes given to them,
/// and refreshes later lists of theirs were given besides.
static GIVEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A frame is shown: the submissions from here on are the next one's.
pub(crate) fn shown() {
    SHOWN.fetch_add(1, Ordering::Relaxed);
}

/// As [`begin`], of the pass over the buffer views of the heap at `heap`.
pub(crate) fn sweep(heap: usize, work: impl FnOnce() -> Vec<Refresh> + Send + 'static) -> Arc<Coming> {
    // (Known before it can end, and in the order they run.)
    let mut sweeps = SWEEPS.lock().unwrap_or_else(|e| e.into_inner());
    let coming = begin(work);
    sweeps.get_or_insert_with(Default::default).begun(heap, &coming);
    coming
}

/// The refreshes a list that picks views of the heap at `heap` is given as it
/// is submitted. `own`: the pass it began, if it did.
pub(crate) fn given(heap: usize, own: Option<&Arc<Coming>>) -> Vec<Refresh> {
    let turn = {
        let mut sweeps = SWEEPS.lock().unwrap_or_else(|e| e.into_inner());
        sweeps.get_or_insert_with(Default::default).turn(SHOWN.load(Ordering::Relaxed), heap, own)
    };
    let Some((pass, first)) = turn else {
        return Vec::new();
    };
    // (Not under the lock: lists that begin passes take it.)
    let found = pass.wait();
    let mut sweeps = SWEEPS.lock().unwrap_or_else(|e| e.into_inner());
    let out = sweeps.get_or_insert_with(Default::default).rest(&found);
    if first {
        GIVEN[0].fetch_add(1, Ordering::Relaxed);
        GIVEN[1].fetch_add(u64::from(own.is_none()), Ordering::Relaxed);
        GIVEN[2].fetch_add(out.len() as u64, Ordering::Relaxed);
    } else {
        GIVEN[3].fetch_add(out.len() as u64, Ordering::Relaxed);
    }
    out
}

/// For the frame-rate line (`split_line`).
#[cfg(feature = "diagnostics")]
pub(super) fn log(frames: f64) {
    let [first, moved, refreshes, more] = GIVEN.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    if first > 0.0 {
        tracing::info!(
            "the heap's buffers, per frame (VICTORY_SWEEP_FIRST): brought up to date with the first list submitted that picks from it \
             {first:.2} times, {refreshes:.0} of them ({moved:.2} where another list had begun the pass); {more:.1} more with later lists"
        );
    }
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_PASS_ASIDE").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// `work` begins on the thread for it, one after another; here and now if
/// there is no such thread.
pub(crate) fn begin(work: impl FnOnce() -> Vec<Refresh> + Send + 'static) -> std::sync::Arc<Coming> {
    static THREAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    let coming = std::sync::Arc::new(Coming(Mutex::new(None), std::sync::Condvar::new()));
    let told = coming.clone();
    let job: Job = Box::new(move || {
        // (However it ends, the list that waits goes on.)
        let _aside = crate::timeline::span("beside: the heap's views");
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default();
        told.found(found);
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-aside".into())
            .spawn(move || {
                crate::cores::keep_on_fast_cores("victory-aside");
                // (The submitting thread waits for its pass at the lists' close.)
                let mut priority = crate::cores::Priority::new();
                jobs.into_iter().for_each(|job| {
                    priority.keep();
                    job()
                })
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    coming
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pass(what: Option<Vec<Refresh>>) -> Arc<Coming> {
        let coming = Arc::new(Coming(Mutex::new(None), std::sync::Condvar::new()));
        if let Some(what) = what {
            coming.found(what);
        }
        coming
    }

    /// Whichever list began the pass, a frame's first list that picks is
    /// given the refreshes, one time, and a pass not ended is not waited for
    /// while there is one that has. From ReTerryDavis/ReVIctory b2a3e09a1.
    #[test]
    fn the_first_list_of_a_frame_is_given_the_refreshes() {
        let same = |a: Option<(Arc<Coming>, bool)>, b: &Arc<Coming>, first: bool| {
            a.is_some_and(|(c, f)| Arc::ptr_eq(&c, b) && f == first)
        };
        let mut sweeps = Sweeps::default();
        // Nothing begun: nothing given.
        assert!(sweeps.turn(0, 7, None).is_none());
        let one = pass(Some(Vec::new()));
        sweeps.begun(7, &one);
        // Frame 1: the first list had begun none, the one behind it had.
        assert!(same(sweeps.turn(1, 7, None), &one, true));
        assert!(sweeps.turn(1, 7, None).is_none());
        assert!(same(sweeps.turn(1, 7, Some(&one)), &one, false));
        // Frame 2: the pass is still running. What ended before it does...
        let two = pass(None);
        sweeps.begun(7, &two);
        assert!(same(sweeps.turn(2, 7, None), &one, true));
        // ...but a list that began it is given that one, as before.
        assert!(same(sweeps.turn(3, 7, Some(&two)), &two, true));
        // It has ended: the newest, whoever began it.
        two.found(Vec::new());
        assert!(same(sweeps.turn(4, 7, Some(&one)), &two, true));
        // Another heap's list: its own alone, and the frame's turn is kept.
        let other = pass(None);
        assert!(sweeps.turn(5, 8, None).is_none());
        assert!(same(sweeps.turn(5, 8, Some(&other)), &other, true));
        assert!(same(sweeps.turn(5, 7, None), &two, true));
        // The first pass ever is waited for.
        let mut sweeps = Sweeps::default();
        let first = pass(None);
        sweeps.begun(7, &first);
        assert!(same(sweeps.turn(1, 7, None), &first, true));
        // A pass over another heap: the old ones are none of its.
        sweeps.begun(9, &pass(None));
        assert!(sweeps.before.is_none());
    }


    #[test]
    fn what_is_found_is_waited_for_and_a_panic_lets_the_list_go_on() {
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let coming = begin(move || {
            let _ = wait.recv();
            Vec::new()
        });
        assert!(coming.0.lock().unwrap().is_none());
        go.send(()).unwrap();
        assert!(coming.wait().is_empty());
        assert!(begin(|| panic!("a panic of the work")).wait().is_empty());
        assert!(begin(Vec::new).wait().is_empty());
    }
}
