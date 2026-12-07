//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// How a list that binds a pipeline of the title's decoration bake is
/// translated (`VICTORY_THIN_BAKE`; 1 when unset here: with 2 the
/// title stood still for 66 s at the opening's first bake, run t1, and not
/// with 1 or 0, runs t3 and t2): 0, by our threads like
/// any other, as before; 1, at the title's calls from that bind on, until it
/// binds another pipeline, once what was written of the list before is
/// translated; 2, as 1, and once all that any list handed over before is
/// translated as well.
///
/// Why: the pass ahead of a bake draw (`crate::draw` `State::early_textures`)
/// uploads into the bake's list every texture slot due at that moment, and a
/// slot that is not due any more was taken by a list recorded, and so
/// submitted, before. That holds when each call is translated at the call.
/// Translated later and several lists at a time, a list recorded after the
/// bake's (and submitted after it) could take a slot first: the bake then
/// sampled a texture whose upload had not run, blocks of coloured noise baked
/// into clothes for the whole scene (the opening of a new game: run
/// intro-s-fino against intro-s-grosso). A frame has a handful of bake draws.
fn in_order() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_THIN_BAKE").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    })
}

/// Whether a draw with `pipeline` bound is translated at the call
/// ([`in_order`]).
fn bakes(pipeline: This) -> bool {
    #[cfg(not(test))]
    let bakes = |p| crate::draw::bake_pipeline(p);
    #[cfg(test)]
    let bakes = |p| {
        let _ = crate::draw::bake_pipeline;
        p == tests::BAKE
    };
    in_order() > 0 && !pipeline.is_null() && bakes(pipeline)
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
    /// Calls are translated here, at the call ([`in_order`]).
    here: bool,
    /// The recording has had no call but its reset, syncs and its close
    /// ([`Recording::only_syncs`]): kept here too, so that a call clears the
    /// recording's flag once.
    syncs: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        let recording = Arc::new(Recording::new(kind));
        {
            let mut live = held(&LIVE);
            if live.len() >= 256 && live.len().is_power_of_two() {
                live.retain(|r| r.strong_count() > 0);
            }
            live.push(Arc::downgrade(&recording));
        }
        self.recording = Some(recording);
        self.closed = false;
        self.submitted = false;
        self.here = false;
        self.syncs = true;
        self.bound(bakes(pipeline));
        self.put(RESET, &[pipeline as u64]);
    }

    /// A pipeline is bound: whether one of the bake's ([`in_order`]). From
    /// one on calls are translated at the call, once what is due before is
    /// translated; from another one on they are written down again.
    fn bound(&mut self, bakes: bool) {
        if bakes == self.here || self.closed {
            return;
        }
        if !bakes {
            self.here = false;
            return;
        }
        let Some(recording) = self.recording.clone() else { return };
        self.hand_over();
        let began = std::time::Instant::now();
        if in_order() >= 2 {
            let live: Vec<Arc<Recording>> = held(&LIVE).iter().filter_map(std::sync::Weak::upgrade).collect();
            for other in live.iter().filter(|r| !Arc::ptr_eq(r, &recording)) {
                other.caught_up();
            }
        }
        recording.caught_up();
        STATS[5].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        self.here = true;
    }

    /// Translates what was written just now, here ([`Self::here`]).
    fn run_here(&mut self) {
        let Some(recording) = &self.recording else { return };
        let words = std::mem::take(&mut self.words);
        let draw = words.first().is_some_and(|&w| {
            let op = w & 0xffff;
            op == Plain::DRAW as u64 || op == Plain::DRAW_INDEXED as u64 || op == Plain::EXECUTE_INDIRECT as u64
        });
        STATS[4].fetch_add(u64::from(draw), Relaxed);
        recording.translate_one(words);
    }

    /// A call `op` is written down: one but a reset, a sync or a close
    /// clears [`Recording::only_syncs`] (`VICTORY_FLUSH_SUBMIT_SKIP`).
    #[inline]
    fn not_only_syncs(&mut self, op: u64) {
        if self.syncs && !syncs_only_op(op) {
            self.did_more();
        }
    }

    /// The recording did something but a sync ([`Recording::only_syncs`]).
    #[cold]
    fn did_more(&mut self) {
        self.syncs = false;
        if let Some(recording) = &self.recording {
            recording.syncs.store(false, Release);
        }
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.not_only_syncs(op);
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.here {
            self.run_here();
        } else if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.not_only_syncs(op);
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.here {
            self.run_here();
        } else if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            inner.handed += 1;
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            schedule_run(recording);
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Puts `recording` among those with words to translate: among the
/// submitted ones with [`order`] if it was submitted.
fn schedule_run(recording: &Arc<Recording>) {
    if order() && recording.urgent.load(Acquire) {
        held(&READY).urgent.push_back(recording.clone());
    } else {
        held(&READY).push_back(recording.clone());
    }
    WORK.notify_one();
}

/// Whether the lists of submissions are translated first, in the order they
/// were submitted (`VICTORY_THIN_ORDER=1`; off by default: one line of
/// recordings, in the order their words were handed over).
///
/// Why: the line's thread goes on with a submission only once all its lists
/// are translated, and it stood at "lists being translated" (run t56: the
/// frame period follows that wait, r = 0.89). A submitted list's last words
/// are handed over at its close or submission, behind every piece handed
/// over before it, also the first pieces of lists the title is still
/// recording, which nothing waits for yet. With the switch a submitted
/// recording goes ahead of those, and one already waiting with earlier words
/// is moved ahead when it is submitted. What is translated is the same, list
/// by list in its own order; only which list a thread takes next changes.
fn order() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_THIN_ORDER"))
}

/// The recordings with words to translate: the submitted ones first with
/// [`order`].
struct Ready {
    urgent: VecDeque<Arc<Recording>>,
    rest: VecDeque<Arc<Recording>>,
}

impl Ready {
    const fn new() -> Self {
        Ready { urgent: VecDeque::new(), rest: VecDeque::new() }
    }

    fn push_back(&mut self, r: Arc<Recording>) {
        self.rest.push_back(r);
    }

    fn pop_front(&mut self) -> Option<Arc<Recording>> {
        self.urgent.pop_front().or_else(|| self.rest.pop_front())
    }

    #[cfg_attr(not(test), allow(dead_code))] // (the tests' worker waits on it)
    fn is_empty(&self) -> bool {
        self.urgent.is_empty() && self.rest.is_empty()
    }

    /// `r` was submitted: ahead with the submitted ones, if it waits among
    /// the rest.
    fn hurry(&mut self, r: &Arc<Recording>) {
        if let Some(at) = self.rest.iter().position(|x| Arc::ptr_eq(x, r)) {
            if let Some(r) = self.rest.remove(at) {
                self.urgent.push_back(r);
                HURRIED.fetch_add(1, Relaxed);
            }
        }
    }
}

/// Since the last line: recordings moved ahead when submitted ([`order`]).
static HURRIED: AtomicU64 = AtomicU64::new(0);

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<Ready> = Mutex::new(Ready::new());
static WORK: Condvar = Condvar::new();
/// The recordings begun, for [`Front::bound`] (some are gone).
static LIVE: Mutex<Vec<std::sync::Weak<Recording>>> = Mutex::new(Vec::new());
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle; draws of the bake translated at the
/// call ([`in_order`]) and the microseconds the title waited before them.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Since the last line: waits for a recording to be translated to its end
/// ([`Recording::wait`], the lanes that submit), and their microseconds.
static WAITED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Since the last line: the line's thread standing with lists being
/// translated at the head of the line (the oldest head), and at another
/// head only: stands and microseconds each ([`line_stood`]).
static LINE_STOOD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Since the last line: the translating threads' own processor time in
/// pieces (ticks of the time stamp counter, `QueryThreadCycleTime`), the
/// pieces begun on a slow core (where there are two kinds) and all pieces.
static OWN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The line's thread stood for `took` at lists being translated, at its
/// oldest head (`head`) or at another one (`crate::queue::behind`, which
/// waits in its own stand, not in [`Recording::wait`]).
pub(crate) fn line_stood(head: bool, took: std::time::Duration) {
    let at = if head { 0 } else { 2 };
    LINE_STOOD[at].fetch_add(1, Relaxed);
    LINE_STOOD[at + 1].fetch_add(took.as_micros() as u64, Relaxed);
}

/// Whether the line's thread translates itself the lists of a submission it
/// stands at (`VICTORY_LINE_HELPS`; 0, off, by default): 1, the lists of the
/// heads of the line that no thread of ours translates now; 2, as 1, and a
/// thread of ours on a slow core that translates one gives it up to the
/// line's thread at its next piece, while that one stands.
///
/// Why. The line's thread (`victory-submit`, on a fast core) stood 3.5 to
/// 9 ms a frame at "lists being translated" (runs t68), asleep, while the
/// eight threads of ours were all busy (276 ms of wall time a frame for
/// 63,000 calls: ~7.9 threads), so the head's lists mostly waited among
/// [`READY`] behind others; and half of the pieces ran on slow cores at
/// ~4 us a call against ~2.3 on a fast one. A thread that stands with work
/// it waits for left undone does that work itself (help first).
///
/// Exact: a recording is translated by one thread at a time, its pieces
/// taken one by one in order under its lock ([`Inner::running`]), as with
/// the threads of ours, which already translate any recordings at once; the
/// line's thread is one more such thread (it does not wait for the line:
/// `crate::queue::no_drain_here` holds for it), helping only between its
/// entries, holding no lock of the line. It translates at most
/// [`help_budget`] at a time, then hands the recording back to the threads
/// of ours (first among `READY`) and looks at the line again.
#[cfg(not(test))]
pub(crate) fn line_helps() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_LINE_HELPS").ok().as_deref().map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}
#[cfg(test)]
pub(crate) fn line_helps() -> u8 {
    tests::HELPS.load(Relaxed)
}

/// How long the line's thread translates before it looks at the line again
/// ([`line_helps`]; `VICTORY_LINE_HELPS_US`, 1000).
fn help_budget() -> std::time::Duration {
    static US: OnceLock<u64> = OnceLock::new();
    std::time::Duration::from_micros(*US.get_or_init(|| {
        std::env::var("VICTORY_LINE_HELPS_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000u64).clamp(50, 20_000)
    }))
}

/// Since the last line ([`line_helps`]): pieces and calls the line's thread
/// translated, their microseconds; times it took a recording; recordings it
/// handed back at its budget; recordings a thread of ours on a slow core
/// gave up to it.
static HELP: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const H_PIECES: usize = 0;
const H_CALLS: usize = 1;
const H_US: usize = 2;
const H_TAKEN: usize = 3;
const H_BACK: usize = 4;
const H_GIVEN: usize = 5;

/// The line's thread stands now, asleep ([`line_helps`] 2).
static LINE_STANDS: AtomicBool = AtomicBool::new(false);

/// The line's thread goes to stand (`true`) or is awake again
/// (`crate::queue::behind`).
pub(crate) fn line_stands(stands: bool) {
    if line_helps() >= 2 {
        LINE_STANDS.store(stands, Relaxed);
    }
}

/// Whether this thread runs on a slow core now (where there are two kinds).
#[cfg(test)]
fn on_slow_core() -> bool {
    tests::SLOW.get()
}
#[cfg(all(windows, not(test)))]
fn on_slow_core() -> bool {
    crate::cores::now().0
}
#[cfg(all(not(windows), not(test)))]
fn on_slow_core() -> bool {
    false
}

/// The line's thread stands at submissions whose lists are being translated
/// (`recordings`, the oldest head's first): it translates some of them
/// itself, those no thread of ours translates now, for at most
/// [`help_budget`] ([`line_helps`]). Whether it translated anything.
pub(crate) fn help(recordings: &[&Arc<Recording>]) -> bool {
    help_for(recordings, help_budget())
}

fn help_for(recordings: &[&Arc<Recording>], budget: std::time::Duration) -> bool {
    if line_helps() == 0 {
        return false;
    }
    let until = std::time::Instant::now() + budget;
    let mut did = false;
    for r in recordings {
        if std::time::Instant::now() >= until && did {
            break;
        }
        if r.done() || !r.take_for_line() {
            continue;
        }
        HELP[H_TAKEN].fetch_add(1, Relaxed);
        let (pieces, _) = r.run_taken(Some(until));
        did |= pieces > 0;
    }
    did
}

/// The calling thread's processor time so far, in ticks.
#[cfg(windows)]
fn own_ticks() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    // (kernel32's; not among the crate's windows-sys features.)
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: windows_sys::Win32::Foundation::HANDLE, cycles: *mut u64) -> i32;
    }
    let mut c = 0u64;
    // SAFETY: the calling thread's pseudo handle.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}
#[cfg(not(windows))]
fn own_ticks() -> u64 {
    0
}

/// Ticks of [`own_ticks`] per microsecond (the time stamp counter's rate,
/// measured once on a thread of ours; 0 until then).
static TICKS_PER_US: AtomicU64 = AtomicU64::new(0);

#[cfg(target_arch = "x86_64")]
fn measure_ticks() {
    // SAFETY: a read of the time stamp counter.
    let (t, w) = (unsafe { std::arch::x86_64::_rdtsc() }, std::time::Instant::now());
    std::thread::sleep(std::time::Duration::from_millis(50));
    // SAFETY: as above.
    let ticks = unsafe { std::arch::x86_64::_rdtsc() } - t;
    let us = w.elapsed().as_micros().max(1) as u64;
    TICKS_PER_US.store((ticks / us).max(1), Relaxed);
}
#[cfg(not(target_arch = "x86_64"))]
fn measure_ticks() {}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    /// When the title last submitted it (`crate::heap_twin::stamp`; 0
    /// without the twin, `VICTORY_HEAP_TWIN`).
    pub(crate) heap_twin_seq: AtomicU64,
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// Submitted ([`order`]).
    urgent: AtomicBool,
    /// Since it was begun (the list made or reset), nothing but syncs
    /// (`SyncX` at the top and bottom of the pipe, the console's cache-flush
    /// calls) was written down: no draw, dispatch, copy, barrier, state,
    /// upload, query, memory write or wait, nor work of ours
    /// ([`Front::not_only_syncs`], [`for_external`]). Methods that write
    /// nothing down record nothing either (object methods, ignored state).
    /// For `VICTORY_FLUSH_SUBMIT_SKIP` (`crate::queue::behind`).
    syncs: AtomicBool,
    /// The line's thread stands at it and would translate it itself
    /// ([`line_helps`] 2): a thread of ours on a slow core gives it up at its
    /// next piece.
    line_wants: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    query_objects: std::collections::HashMap<usize, crate::query::Reference>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// A thread translates it now (pieces taken one by one under this lock,
    /// so never two at once; [`line_helps`]: the line's thread may be it).
    running: bool,
    /// The title needs the open back list for a synchronous host API call.
    waiting_for_back: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
    /// Streams handed over, and of them translated (in order).
    handed: u64,
    translated: u64,
    /// Threads waiting in [`Recording::caught_up`].
    waiters: u32,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            heap_twin_seq: AtomicU64::new(0),
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            urgent: AtomicBool::new(false),
            syncs: AtomicBool::new(true),
            line_wants: AtomicBool::new(false),
        }
    }

    /// Whether the recording wrote down nothing but syncs ([`Self::syncs`]).
    pub(crate) fn only_syncs(&self) -> bool {
        self.syncs.load(Acquire)
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        if self.done() {
            return;
        }
        let began = std::time::Instant::now();
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        drop(inner);
        WAITED[0].fetch_add(1, Relaxed);
        WAITED[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is (a thread of ours, which took it from
    /// [`READY`]).
    fn run(self: &Arc<Self>) {
        {
            let mut inner = held(&self.inner);
            // ([`line_helps`]: the line's thread translates it now, or ran it
            // to its end and this was left among `READY`; the thread that
            // runs it takes what comes in meanwhile.)
            if inner.running {
                return;
            }
            if inner.chunks.is_empty() {
                inner.scheduled = false;
                if inner.waiting_for_back {
                    self.moved.notify_all();
                }
                return;
            }
            inner.running = true;
        }
        self.run_taken(None);
    }

    /// Translates the pieces of it one by one, in order, once this thread has
    /// taken it ([`Inner::running`]), until there are none: pieces, calls.
    /// `line` ([`line_helps`]): the line's thread runs it until then, after
    /// which it hands it back to the threads of ours. Else a thread of ours
    /// on a slow core gives it up to the line's thread when that one wants it
    /// and stands.
    fn run_taken(self: &Arc<Self>, line: Option<std::time::Instant>) -> (u64, u64) {
        let (mut pieces, mut calls) = (0u64, 0u64);
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                if inner.chunks.is_empty() {
                    inner.scheduled = false;
                    inner.running = false;
                    if inner.waiting_for_back {
                        self.moved.notify_all();
                    }
                    return (pieces, calls);
                }
                let give_up = match line {
                    Some(until) => pieces > 0 && std::time::Instant::now() >= until,
                    None => line_helps() >= 2 && self.line_wants.load(Relaxed) && LINE_STANDS.load(Relaxed) && on_slow_core(),
                };
                if give_up {
                    // Still scheduled: whoever takes it next goes on with it.
                    inner.running = false;
                    drop(inner);
                    self.line_wants.store(false, Relaxed);
                    if line.is_some() {
                        // Back to the threads of ours, first.
                        HELP[H_BACK].fetch_add(1, Relaxed);
                        held(&READY).urgent.push_front(self.clone());
                        WORK.notify_one();
                    } else {
                        // Left for the line's thread, which stands: woken.
                        // (It takes it at its next look, before it stands
                        // again: see `help`.)
                        HELP[H_GIVEN].fetch_add(1, Relaxed);
                        #[cfg(not(test))]
                        crate::queue::line_moved();
                    }
                    return (pieces, calls);
                }
                let Some(chunk) = inner.chunks.pop_front() else { unreachable!() };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                (chunk, inner.back as This)
            };
            let (n, closed) = self.translate_on(back, &chunk, line.is_some());
            pieces += 1;
            calls += n;
            self.translated(chunk, closed, true);
        }
    }

    /// The line's thread takes it to translate, if no thread does now and it
    /// has pieces left; else, with [`line_helps`] 2, asks a thread of ours on
    /// a slow core that translates it to give it up.
    fn take_for_line(&self) -> bool {
        let mut inner = held(&self.inner);
        if inner.chunks.is_empty() {
            return false;
        }
        if inner.running {
            if line_helps() >= 2 {
                self.line_wants.store(true, Relaxed);
            }
            return false;
        }
        inner.running = true;
        inner.scheduled = true;
        self.line_wants.store(false, Relaxed);
        true
    }

    /// Waits until all that was handed over of it by now is translated.
    fn caught_up(&self) {
        let mut inner = held(&self.inner);
        let target = inner.handed;
        inner.waiters += 1;
        while inner.translated < target {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        inner.waiters -= 1;
    }

    /// Translates `words` here: nothing of it is handed over nor being
    /// translated elsewhere ([`Front::here`]).
    fn translate_one(&self, words: Vec<u64>) {
        let back = {
            let mut inner = held(&self.inner);
            if inner.back == 0 {
                inner.back = back_list(self.kind) as usize;
            }
            inner.back as This
        };
        let (_, closed) = self.translate_on(back, &words, false);
        self.translated(words, closed, false);
    }

    /// [`translate`] of a stream, counted (`line`: by the line's thread,
    /// [`line_helps`], counted apart); the calls, and whether it closed the
    /// list.
    fn translate_on(&self, back: This, stream: &[u64], line: bool) -> (u64, bool) {
        let began = std::time::Instant::now();
        let ticks = own_ticks();
        #[cfg(windows)]
        let slow = crate::cores::now().0;
        #[cfg(not(windows))]
        let slow = false;
        // (`VICTORY_THIN_LEAN`: counts of the calls added once a piece.)
        let lean = super::lean();
        if lean {
            super::batch_counts(true);
        }
        #[cfg(not(test))]
        let (calls, closed) = translate(back, stream, || self.abandoned.load(Acquire));
        #[cfg(test)]
        let (calls, closed) = tests::translate(back, stream);
        if lean {
            super::batch_counts(false);
        }
        if line {
            HELP[H_PIECES].fetch_add(1, Relaxed);
            HELP[H_CALLS].fetch_add(calls, Relaxed);
            HELP[H_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            return (calls, closed);
        }
        STATS[0].fetch_add(calls, Relaxed);
        STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        OWN[0].fetch_add(own_ticks().saturating_sub(ticks), Relaxed);
        OWN[1].fetch_add(u64::from(slow), Relaxed);
        OWN[2].fetch_add(1, Relaxed);
        (calls, closed)
    }

    /// A stream is translated (`handed`: one that was handed over).
    fn translated(&self, chunk: Vec<u64>, closed: bool, handed: bool) {
        let mut inner = held(&self.inner);
        inner.kept.push(chunk);
        if handed {
            inner.translated += 1;
            if inner.waiters > 0 {
                self.moved.notify_all();
            }
        }
        if closed {
            inner.closed = true;
            let kept = std::mem::take(&mut inner.kept);
            self.done.store(true, Release);
            self.moved.notify_all();
            drop(inner);
            give_back(kept);
            STATS[2].fetch_add(1, Relaxed);
            // (Not in the tests, which have no line.)
            #[cfg(test)]
            let _ = crate::queue::line_moved;
            #[cfg(not(test))]
            crate::queue::line_moved();
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            // (`crate::host::allocator_cap`) The list of ours keeps no host
            // lists while it waits in `BACKS`: its next recording's reset
            // takes one. (7ccc94f also frees lists past 64 with
            // `Box::from_raw`; not done: a list is a few KiB of our memory and
            // one never freed cannot be used after it is.)
            // From voidopcode/vilocity 4ea5b295a
            #[cfg(all(windows, not(test)))]
            if crate::host::allocator_cap().is_some() {
                // SAFETY: a list of ours (`back_list`, never freed) that
                // nobody else uses: this was the last share of its
                // recording, so no thread translates into it, the title
                // never sees it, and a submission of it took the host lists
                // it ran (`super::detach`). What is let go here was never
                // submitted (a list left in the middle, or an empty one), and
                // goes behind the submissions running now all the same.
                let back = unsafe { &mut *(inner.back as *mut List) };
                if let Some(host) = back.host.take() {
                    crate::host::retire(host);
                }
                for part in back.earlier.drain(..) {
                    crate::host::retire(part.host);
                }
            }
            held(&BACKS).push(inner.back);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// A list of ours, closed (in the tests: none).
#[cfg(test)]
fn back_list(_kind: u32) -> This {
    std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast()
}

/// A list of ours, closed.
#[cfg(not(test))]
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

/// The threads that translate (`VICTORY_THIN_THREADS`, 8).
fn thread_count() -> usize {
    std::env::var("VICTORY_THIN_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8usize).clamp(1, 32)
}

fn start() {
    let threads = thread_count();
    for i in 0..threads {
        let worker = move || {
            if i == 0 {
                measure_ticks();
            }
            #[cfg(windows)]
            crate::cores::keep_list_thread(i);
            #[cfg(not(windows))]
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                // (`VICTORY_CPU_CLOCK`: the translation on a processor.)
                let _cpu = crate::cpuclock::Piece::begin(crate::cpuclock::THIN);
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    // (For the graphics heap's twin: when the title submitted them. From
    // codefloe.com/TrustNo1/Darner ea36ba9.)
    let seq = crate::heap_twin::stamp();
    lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            if order()
                && let Some(r) = &front.recording
                && !r.urgent.swap(true, AcqRel)
            {
                // (Before its last words go: they go ahead.)
                held(&READY).hurry(r);
            }
            front.close();
            front.submitted = true;
            let recording = front.recording.clone();
            if seq != 0
                && let Some(r) = &recording
            {
                r.heap_twin_seq.store(seq, SeqCst);
            }
            recording
        })
        .collect()
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    let stood: Vec<f64> = LINE_STOOD.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    let own: Vec<u64> = OWN.iter().map(|s| s.swap(0, Relaxed)).collect();
    let per_us = TICKS_PER_US.load(Relaxed);
    let own_ms = if per_us > 0 { own[0] as f64 / per_us as f64 / 1000.0 / frames } else { 0.0 };
    let slow_share = if own[2] > 0 { 100.0 * own[1] as f64 / own[2] as f64 } else { 0.0 };
    tracing::info!(
        "list translation: the line's thread stood at lists being translated {:.2} ms a frame in {:.1} stands with them          its oldest head, {:.2} ms in {:.1} with them another head; the threads' own processor time {:.1} ms a frame          (wall {:.1}: the rest not running), {:.1} us a call; {:.0}% of pieces begun on a slow core; {:.1} lists moved          ahead when submitted (VICTORY_THIN_ORDER={}, VICTORY_THIN_CORES={}, VICTORY_THIN_LEAN={})",
        stood[1] / 1000.0,
        stood[0],
        stood[3] / 1000.0,
        stood[2],
        own_ms,
        s[1] / 1000.0,
        if s[0] > 0.0 { own_ms * 1000.0 / s[0] } else { 0.0 },
        slow_share,
        HURRIED.swap(0, Relaxed) as f64 / frames,
        u8::from(order()),
        crate::cores::list_cores(),
        u8::from(crate::list::lean()),
    );
    if line_helps() > 0 {
        let h: Vec<f64> = HELP.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the line's thread translating the lists it stands at itself, per frame (VICTORY_LINE_HELPS={}, VICTORY_LINE_HELPS_US={}): {:.1} pieces, {:.0} calls in {:.2} ms ({:.2} us a call), {:.1} recordings taken, {:.1} handed back at the budget, {:.1} given up to it by slow cores; it still stood {:.2} ms at the oldest head's lists, {:.2} ms at another's",
            line_helps(),
            help_budget().as_micros(),
            h[H_PIECES],
            h[H_CALLS],
            h[H_US] / 1000.0,
            if h[H_CALLS] > 0.0 { h[H_US] / h[H_CALLS] } else { 0.0 },
            h[H_TAKEN],
            h[H_BACK],
            h[H_GIVEN],
            stood[1] / 1000.0,
            stood[3] / 1000.0,
        );
    }
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}; bake draws translated at the call {:.2} ({:.0} since the last line), the title waited {:.2} ms a frame before them (VICTORY_THIN_BAKE={}); submissions waited for translation {:.1} times, {:.2} ms a frame (VICTORY_THIN_THREADS={})",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3],
        s[4],
        s[4] * frames,
        s[5] / 1000.0,
        in_order(),
        WAITED[0].swap(0, Relaxed) as f64 / frames,
        WAITED[1].swap(0, Relaxed) as f64 / frames / 1000.0,
        thread_count()
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Lets a host API record at the current position of the title's open list.
/// The caller is the sole writer of this list until its API call returns.
/// Only preceding chunks of this recording have to finish translation.
pub(crate) fn for_external(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    if super::host_list(this).is_some() {
        return Some(this);
    }
    let front = front(this);
    if front.closed {
        return None;
    }
    // (What the caller records goes into the list: more than syncs.)
    front.did_more();
    front.hand_over();
    let recording = front.recording.as_ref()?;
    let mut inner = held(&recording.inner);
    if inner.scheduled {
        inner.waiting_for_back = true;
        inner = recording.moved.wait_while(inner, |i| i.scheduled).unwrap_or_else(|e| e.into_inner());
        inner.waiting_for_back = false;
    }
    (inner.back != 0).then_some(inner.back as This)
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    // From Voidopcode/Vilocity eb0ccf088e: a root shader resource view's size
    // (`crate::rootsize`) recorded beside its bind.
    COMPUTE_SRV compute_srv_sized = state::compute_srv_sized, (slot: u32, address: u64, size: u64);
    GRAPHICS_SRV graphics_srv_sized = state::graphics_srv_sized, (slot: u32, address: u64, size: u64);
    SET_PIPELINE put_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
    // From trustno1-coder/VIctory-NVIDIA 0938dd9b0.
    SAMPLE_MASK sample_mask = super::sample_mask_x, (mask: u64);
    BEGIN_QUERY record_begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY record_end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES record_resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
}

fn hold_query_objects(this: This, heap: This, kind: u32, buffer: This) {
    if kind > 1 || !crate::query::enabled() {
        return;
    }
    if let Some(recording) = &front(this).recording {
        let mut inner = held(&recording.inner);
        if !heap.is_null() {
            inner.query_objects.entry(heap as usize).or_insert_with(|| crate::query::Reference::heap(heap));
        }
        if !buffer.is_null() {
            inner.query_objects.entry(buffer as usize).or_insert_with(|| crate::query::Reference::buffer(buffer));
        }
    }
}

extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    hold_query_objects(this, heap, kind, std::ptr::null());
    record_begin_query(this, heap, kind, index);
}

extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    hold_query_objects(this, heap, kind, std::ptr::null());
    record_end_query(this, heap, kind, index);
}

extern "system" fn resolve_queries(this: This, heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64) {
    hold_query_objects(this, heap, kind, buffer);
    record_resolve_queries(this, heap, kind, first, count, buffer, offset);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);

/// Whether a call written down as `op` leaves [`Recording::only_syncs`] as it
/// is: the reset that begins the recording, a pipeline sync (the title's
/// `FlushGpuCacheRangeX` / `FlushShaderCacheRangeX`-style cache operations,
/// a UAV barrier at most, `super::sync`), the close.
const fn syncs_only_op(op: u64) -> bool {
    op == RESET || op == CLOSE || op == Plain::SYNC as u64
}
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
/// Work of ours at a place of the list ([`super::External`]): a boxed
/// closure, named once, run where the stream is translated.
const EXTERNAL: u64 = after(17);

/// Puts `work` into the stream of title list `this`, if its calls are
/// written down; else hands it back to be run at once.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !wanted() || !on() {
        return Err(work);
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn set_pipeline(this: This, pipeline: This) {
    // Before it is written down: the bind is the first call translated at
    // the call, or the first written down again ([`in_order`]).
    front(this).bound(bakes(pipeline));
    put_pipeline(this, pipeline);
}
extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    // The groups are read now (the title's memory is not kept): what they
    // need goes into the stream (`super::barrier_filter`). From
    // ITzNomadic/VIctory ce8f46eb6.
    #[cfg(windows)]
    let need = if count > 0 && super::barrier_filter() {
        super::barrier_groups_need(count, groups)
    } else {
        super::BarrierNeed::Global
    };
    #[cfg(not(windows))]
    let (need, _) = (super::BarrierNeed::Global, groups);
    // (And the scope they declare, `crate::title_waits`: 1 + the lead's
    // width in the second byte, 0 for none.)
    #[cfg(windows)]
    let declared = if count > 0 && crate::title_waits::reads_declared() { super::barrier_groups_declared(count, groups) } else { None };
    #[cfg(not(windows))]
    let declared = None;
    front(this).put(BARRIER_GROUPS, &[u64::from(count), need.word() | (declared_word(declared) << 8)]);
}
/// A barrier group's declared scope as a byte of its stream word.
fn declared_word(declared: Option<crate::indirect::Lead>) -> u64 {
    use crate::indirect::Lead;
    match declared {
        None => 0,
        Some(Lead::Compute) => 1,
        Some(Lead::Shading) => 2,
        Some(_) => 3,
    }
}

/// [`declared_word`] back.
fn declared_of_word(word: u64) -> Option<crate::indirect::Lead> {
    use crate::indirect::Lead;
    match word {
        1 => Some(Lead::Compute),
        2 => Some(Lead::Shading),
        3 => Some(Lead::Everything),
        _ => None,
    }
}

extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
#[cfg_attr(test, allow(dead_code))] // (the tests translate with `tests::translate`)
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            continue;
        }
        if op == EXTERNAL {
            // SAFETY: made by `put_external`, named once.
            let work = *unsafe { Box::from_raw(w[0] as *mut super::External) };
            // (A recording let go of drops it unrun.)
            if !skip {
                super::run_external(list, work);
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let word = w.get(1).copied().unwrap_or(0);
                super::barrier_groups_with_need(
                    list,
                    n as u32,
                    super::BarrierNeed::from_word(Some(&(word & 0xff))),
                    declared_of_word((word >> 8) & 0xff),
                );
            }
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    (calls, closed)
}

/// Root shader resource views: the size the title's setter stored on this
/// thread is taken now, with the bind (`crate::rootsize`), and recorded
/// beside it. From Voidopcode/Vilocity eb0ccf088e (`VILOCITY_ROOT_EXACT`).
extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
    compute_srv_sized(this, slot, address, crate::rootsize::bound(true, address));
}
extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
    graphics_srv_sized(this, slot, address, crate::rootsize::bound(false, address));
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[142] = sample_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 52] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_srv as *const ()),
    (44, graphics_srv as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// The pipeline the tests take for one of the bake's.
    pub(super) const BAKE: This = 0x1000 as This;

    /// What the tests' translation saw: the value of each `TOPOLOGY` call,
    /// and whether the title's thread translated it.
    static LOG: Mutex<Vec<(u64, bool)>> = Mutex::new(Vec::new());
    thread_local! { static TITLE: Cell<bool> = const { Cell::new(false) }; }
    thread_local! {
        /// [`super::on_slow_core`] in the tests.
        pub(super) static SLOW: Cell<bool> = const { Cell::new(false) };
    }
    /// [`super::line_helps`] in the tests (0 but in the help test).
    pub(super) static HELPS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    /// What the tests' translation saw of `STENCIL_REF` calls (the line's
    /// help test): each value, in the order translated; and the recordings
    /// (the value's high word) being translated now, to catch two threads
    /// on one.
    static HELP_LOG: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static HELP_IN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static HELP_OVERLAPS: AtomicU64 = AtomicU64::new(0);

    /// [`super::translate`] in the tests: no list is made, the calls are
    /// written into [`LOG`].
    pub(super) fn translate(_list: This, stream: &[u64]) -> (u64, bool) {
        let (mut i, mut calls, mut closed) = (0, 0, false);
        // (A piece of the help test's: its recording is in `HELP_IN` while
        // it is translated, slowly enough for others to come in between.)
        let mine = (stream.len() >= 2 && stream[0] & 0xffff == Plain::STENCIL_REF as u64).then(|| stream[1] >> 32);
        if let Some(id) = mine {
            let mut inn = held(&HELP_IN);
            if inn.contains(&id) {
                HELP_OVERLAPS.fetch_add(1, Relaxed);
            }
            inn.push(id);
        }
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            let w = &stream[i + 1..i + 1 + len];
            i += 1 + len;
            calls += 1;
            if op == CLOSE {
                closed = true;
            } else if op == Plain::TOPOLOGY as u64 {
                held(&LOG).push((w[0], TITLE.get()));
            } else if op == Plain::STENCIL_REF as u64 {
                held(&HELP_LOG).push(w[0]);
                std::hint::spin_loop();
            }
        }
        if let Some(id) = mine {
            std::thread::sleep(std::time::Duration::from_micros(50));
            let mut inn = held(&HELP_IN);
            if let Some(at) = inn.iter().position(|&x| x == id) {
                inn.swap_remove(at);
            }
        }
        (calls, closed)
    }

    /// `VICTORY_LINE_HELPS`: with threads of ours running recordings (also
    /// from entries left among the ready ones) and the line's thread taking
    /// them between pieces, handing them back at its budget, and slow cores
    /// giving them up to it, every piece is translated once, each
    /// recording's in order, never by two threads at once, and each
    /// recording ends translated.
    #[test]
    fn the_line_helping_translates_each_piece_once_in_order() {
        HELPS.store(2, Relaxed);
        const RECORDINGS: u64 = 6;
        const PIECES: u64 = 40;
        const CALLS: u64 = 5;
        let make = |id: u64| {
            let r = Arc::new(Recording::new(0));
            {
                let mut inner = held(&r.inner);
                for p in 0..PIECES {
                    let mut words = Vec::new();
                    for c in 0..CALLS {
                        words.push(Plain::STENCIL_REF as u64 | 1 << 16);
                        words.push(id << 32 | (p * CALLS + c));
                    }
                    if p == PIECES - 1 {
                        words.push(CLOSE);
                    }
                    inner.chunks.push_back(words);
                    inner.handed += 1;
                }
                inner.scheduled = true;
            }
            r
        };
        // (Ids apart from anything else's.)
        let recordings: Vec<Arc<Recording>> = (0..RECORDINGS).map(|i| make(0x4c00 + i)).collect();
        let stop = Arc::new(AtomicBool::new(false));
        // Threads of ours, half of them on "slow cores", each taking the
        // recordings over and over (as entries left among the ready ones).
        let workers: Vec<_> = (0..4)
            .map(|t| {
                let (rs, stop) = (recordings.clone(), stop.clone());
                std::thread::spawn(move || {
                    SLOW.set(t % 2 == 1);
                    while !stop.load(Acquire) {
                        for r in &rs {
                            r.run();
                        }
                        std::thread::yield_now();
                    }
                })
            })
            .collect();
        // The line's thread: helps with a budget that hands back after
        // each piece; it says it stands between its helps.
        let line = {
            let rs = recordings.clone();
            std::thread::spawn(move || {
                let mut took = 0u64;
                while !rs.iter().all(|r| r.done()) {
                    let refs: Vec<&Arc<Recording>> = rs.iter().collect();
                    if help_for(&refs, std::time::Duration::ZERO) {
                        took += 1;
                    } else {
                        LINE_STANDS.store(true, Relaxed);
                        std::thread::sleep(std::time::Duration::from_micros(200));
                        LINE_STANDS.store(false, Relaxed);
                    }
                }
                took
            })
        };
        let took = line.join().unwrap();
        stop.store(true, Release);
        for w in workers {
            w.join().unwrap();
        }
        let log: Vec<u64> = held(&HELP_LOG).iter().copied().filter(|v| (0x4c00..0x4c00 + RECORDINGS).contains(&(v >> 32))).collect();
        for i in 0..RECORDINGS {
            let id = 0x4c00 + i;
            let mine: Vec<u64> = log.iter().filter(|v| *v >> 32 == id).map(|v| v & 0xffff_ffff).collect();
            assert_eq!(mine, (0..PIECES * CALLS).collect::<Vec<_>>(), "recording {i}: once each, in order");
            let r = &recordings[i as usize];
            assert!(r.done());
            let inner = held(&r.inner);
            assert_eq!((inner.translated, inner.handed), (PIECES, PIECES));
            assert!(inner.chunks.is_empty() && !inner.running && !inner.scheduled);
        }
        assert_eq!(HELP_OVERLAPS.load(Relaxed), 0, "never two threads on one recording");
        // (How much the line took depends on the threads' timing.)
        eprintln!("the line took {took} times, {} pieces; slow cores gave up {}", HELP[H_PIECES].load(Relaxed), HELP[H_GIVEN].load(Relaxed));
        HELPS.store(0, Relaxed);
        // Off: the line takes nothing.
        let r = make(0x4c00 + RECORDINGS);
        assert!(!help_for(&[&r], std::time::Duration::from_millis(1)));
        assert_eq!(held(&r.inner).translated, 0);
    }

    /// A list that binds a pipeline of the bake is translated at the
    /// title's calls from there on, after what it and other lists handed
    /// over before, and written down again once it binds another; the
    /// other lists are not.
    #[test]
    fn a_bake_is_translated_at_the_call_after_what_came_before() {
        TITLE.set(true);
        let stop = Arc::new(AtomicBool::new(false));
        // A slow thread of ours.
        let worker = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                loop {
                    let next = {
                        let ready = held(&READY);
                        let (mut ready, _) = WORK
                            .wait_timeout_while(ready, std::time::Duration::from_millis(10), |r| r.is_empty())
                            .unwrap_or_else(|e| e.into_inner());
                        ready.pop_front()
                    };
                    match next {
                        Some(r) => {
                            std::thread::sleep(std::time::Duration::from_millis(20));
                            r.run();
                        }
                        None if stop.load(Acquire) => break,
                        None => {}
                    }
                }
            })
        };
        let topology = Plain::TOPOLOGY as u64;
        let (mut a, mut b) = (Front::default(), Front::default());
        a.begin(0, std::ptr::null());
        b.begin(0, std::ptr::null());
        b.put(topology, &[1]);
        b.hand_over();
        a.put(topology, &[2]);
        assert!(held(&LOG).is_empty());
        a.bound(bakes(BAKE));
        {
            let mut log = held(&LOG).clone();
            log.sort();
            assert_eq!(log, [(1, false), (2, false)]);
        }
        a.put(topology, &[3]);
        assert_eq!(held(&LOG).last(), Some(&(3, true)));
        b.put(topology, &[4]);
        a.bound(bakes(std::ptr::null()));
        a.put(topology, &[5]);
        assert_eq!(held(&LOG).len(), 3);
        a.close();
        b.close();
        a.recording.as_ref().unwrap().wait();
        b.recording.as_ref().unwrap().wait();
        let log = held(&LOG).clone();
        assert_eq!(log.len(), 5);
        assert!(log[3..].contains(&(4, false)) && log[3..].contains(&(5, false)));
        stop.store(true, Release);
        worker.join().unwrap();
    }

    /// A submitted recording waiting among the rest goes ahead of them
    /// (`VICTORY_THIN_ORDER`); the rest keep their order.
    #[test]
    fn a_submitted_recording_goes_ahead_of_the_rest() {
        let mut ready = Ready::new();
        let (a, b, c) = (Arc::new(Recording::new(0)), Arc::new(Recording::new(0)), Arc::new(Recording::new(0)));
        ready.push_back(a.clone());
        ready.push_back(b.clone());
        ready.push_back(c.clone());
        ready.hurry(&c);
        ready.hurry(&Arc::new(Recording::new(0)));
        let order: Vec<Arc<Recording>> = std::iter::from_fn(|| ready.pop_front()).collect();
        assert_eq!(order.len(), 3);
        assert!(Arc::ptr_eq(&order[0], &c) && Arc::ptr_eq(&order[1], &a) && Arc::ptr_eq(&order[2], &b));
        assert!(ready.is_empty());
    }

    /// Counts kept back on a thread (`VICTORY_THIN_LEAN`) are all added
    /// when the piece ends, and at once otherwise.
    #[test]
    fn counts_kept_back_are_all_added() {
        static A: AtomicU64 = AtomicU64::new(0);
        static B: AtomicU64 = AtomicU64::new(0);
        super::super::bump(&A);
        assert_eq!(A.load(Relaxed), 1);
        super::super::batch_counts(true);
        for _ in 0..5 {
            super::super::bump(&A);
            super::super::bump(&B);
        }
        assert_eq!((A.load(Relaxed), B.load(Relaxed)), (1, 0));
        super::super::batch_counts(false);
        assert_eq!((A.load(Relaxed), B.load(Relaxed)), (6, 5));
        super::super::bump(&B);
        assert_eq!(B.load(Relaxed), 6);
    }

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 14] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// A recording only syncs from its reset until a call written down that
    /// is not a sync or its close; the next reset begins again, and the
    /// recording before keeps what it did (`VICTORY_FLUSH_SUBMIT_SKIP`).
    #[test]
    fn a_recording_only_syncs_until_another_call() {
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        let first = f.recording.clone().unwrap();
        assert!(first.only_syncs(), "a reset alone");
        // The title's cache-flush list: a sync that waits, a cache operation.
        f.put(Plain::SYNC as u64, &[0x70_0000, 0xc3c0, 0, 0]);
        f.put(Plain::SYNC as u64, &[0, 0xc380, 0x1000, 0x100]);
        assert!(first.only_syncs());
        f.put(Plain::TOPOLOGY as u64, &[4]);
        assert!(!first.only_syncs(), "a state call");
        f.put(Plain::SYNC as u64, &[0, 0, 0, 0]);
        assert!(!first.only_syncs(), "a sync after it does not undo it");
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        for op in [Plain::DRAW, Plain::DISPATCH, Plain::COPY_MEMORY, Plain::WRITE32, Plain::WAIT_VALUE, Plain::BEGIN_QUERY] {
            let op = op as u64;
            f.begin(0, std::ptr::null());
            let r = f.recording.clone().unwrap();
            f.put(Plain::SYNC as u64, &[0, 0, 0, 0]);
            assert!(r.only_syncs());
            f.put(op, &[0, 0, 0, 0, 0]);
            assert!(!r.only_syncs(), "op {op}");
        }
        f.begin(0, std::ptr::null());
        let r = f.recording.clone().unwrap();
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        assert!(!r.only_syncs(), "a call with bytes");
        assert!(!first.only_syncs(), "the recording before keeps what it did");
        f.begin(0, std::ptr::null());
        let r = f.recording.clone().unwrap();
        f.did_more();
        assert!(!r.only_syncs(), "work of ours put in the list");
        for op in [RESET, CLOSE, Plain::SYNC as u64] {
            assert!(syncs_only_op(op));
        }
        for op in [UPLOAD, BARRIER, BARRIER_GROUPS, EXTERNAL, HEAPS, TARGETS, Plain::SET_PIPELINE as u64] {
            assert!(!syncs_only_op(op), "op {op}");
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }
}
