//! Kernel askings of the write watch made together: other threads' `writes`
//! (`VICTORY_WRITES_COMBINE=1`), and a submission's ranges that lie alone
//! (`VICTORY_ASK_REST_ONE=1`). Both off by default.
//!
//! What it was (walking run t41-all-3): threads other than the submitting
//! one made 755 kernel askings a frame, 26.2 ms of their time, 35 us each.
//! Measured apart from the game (`wwbench`, i7-14700F): an asking costs
//! 0.2-0.3 us a call and 0.7 us a MiB walked, but one that resets a written
//! page sends the processors of every other running thread of the process a
//! flush of what they hold of its page tables (some 4 us a call more, and
//! the submitting thread is interrupted too), and askings of one process
//! wait for each other in the kernel (eight threads asking make no more
//! askings a millisecond than one). So many small askings on many threads
//! at once cost each its flush and a place in the kernel's queue, for what
//! one asking walking a little more would answer.
//!
//! `VICTORY_WRITES_COMBINE=1`: a `writes` that would ask the kernel on a
//! thread other than the submitting one puts its range in a queue; the
//! first such thread to find no batch under way asks about everything
//! queued then (its own and the others'), while those wait; ranges less
//! than `VICTORY_WRITES_COMBINE_BRIDGE_KB` apart (1024 by default; 0:
//! touching only) are one kernel asking, if every 64 KiB block between is
//! memory the kernel watches. Each asking holds its whole range
//! ([`super::Asking`]) from before the kernel is asked until every page it
//! found is noted under one number ([`super::note_landed`]) and each
//! request's notes are read: what `writes` holds and does for one range,
//! for the run. A request is answered with that number and the notes of its
//! range, as `writes` answers. A run the kernel refuses is asked range by
//! range (those that overlap or touch together); a range it refuses alone
//! is answered "refused", and its `writes` goes on as before (its own
//! asking, then the guards).
//!
//! `VICTORY_ASK_REST_ONE=1`: a submission's ranges that its asking's first
//! part leaves alone (more than `VICTORY_ASK_NEAR`'s gap from any other)
//! were each one kernel asking, spread over the landing threads with
//! `VICTORY_ASK_SPREAD`. They are asked on the asking's own thread, those
//! less than `VICTORY_ASK_REST_BRIDGE_KB` apart (4096 by default) as one
//! asking, and only where the pages between are held by the asking too
//! (the hold is widened over those gaps before anything is asked,
//! [`rest_bridges`]); a run the kernel refuses is asked by halves.
//!
//! Exactness: every request is queued before the batch that answers it is
//! taken, and that batch's kernel askings begin after it is taken, so each
//! page written before a request was made is either found by its asking or
//! was found earlier and noted under a lower number. Pages found between
//! requested ranges are noted as any asking's finds are; none is reset
//! without being noted. `VICTORY_WRITES_COMBINE_CHECK=1` (on in tests):
//! each answer is checked to come from an asking begun after the request
//! was queued and numbered after it; a breach is logged and the request
//! answered "refused" (its `writes` asks for itself, as before).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex};

use super::{AHEAD_MAX, ASKED, Asking, PAGE, journal, kernel_written, note_landed, title_watched};

/// Whether other threads' `writes` ask the kernel together
/// (`VICTORY_WRITES_COMBINE=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_WRITES_COMBINE"))
}

/// Blocks up to this many apart are asked about together, with those
/// between (`VICTORY_WRITES_COMBINE_BRIDGE_KB`, KiB; 1024 when unset).
fn bridge() -> usize {
    static BLOCKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BLOCKS.get_or_init(|| blocks_from_kb(std::env::var("VICTORY_WRITES_COMBINE_BRIDGE_KB").ok().as_deref(), 1024))
}

fn blocks_from_kb(value: Option<&str>, default_kb: usize) -> usize {
    value.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default_kb).min(64 << 10) / (PAGE >> 10)
}

fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(test) || crate::switch::on("VICTORY_WRITES_COMBINE_CHECK"))
}

/// Since the last line: requests, batches, kernel askings made for them,
/// blocks walked between requested ones, runs refused, ranges answered
/// refused, nanoseconds requesters waited for another's batch, check
/// breaches; then for `VICTORY_ASK_REST_ONE`: ranges alone, kernel askings,
/// blocks walked between, runs refused.
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const REQUESTS: usize = 0;
const BATCHES: usize = 1;
const ASKINGS: usize = 2;
const BRIDGED: usize = 3;
const REFUSED_RUNS: usize = 4;
const REFUSED: usize = 5;
const WAIT_NS: usize = 6;
const BREACHES: usize = 7;
const R_ALONE: usize = 8;
const R_ASKINGS: usize = 9;
const R_BRIDGED: usize = 10;
const R_REFUSED: usize = 11;

/// What a request is answered: the asking's number and the notes of its
/// range, as `writes` gives them; `None`: refused (its `writes` goes on).
type Answer = Option<(u64, Vec<(usize, u64)>)>;

struct Request {
    id: u64,
    first: usize,
    last: usize,
    /// [`ASKED`] when it was queued: every answer is above it.
    asked_at: u64,
    /// [`QUEUED`] when it was queued: the batch's askings begin after.
    queued: u64,
}

struct State {
    queue: Vec<Request>,
    done: Vec<(u64, Answer)>,
    combining: bool,
    next_id: u64,
}

static STATE: Mutex<State> = Mutex::new(State { queue: Vec::new(), done: Vec::new(), combining: false, next_id: 0 });
static TOLD: Condvar = Condvar::new();
/// Requests ever queued (under [`STATE`]'s lock).
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// The most batches one combining thread makes after its own answer is in.
const ROUNDS_AFTER_OWN: u32 = 1;

/// `writes`' kernel asking of pages `[first, last)` (memory the kernel may
/// watch: not owned, not a known view, not refused on this thread), made
/// with other threads' (see the module). The caller holds no asking.
pub(super) fn writes(first: usize, last: usize) -> Answer {
    debug_assert!(first < last);
    COUNTS[REQUESTS].fetch_add(1, Relaxed);
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let id = st.next_id;
    st.next_id += 1;
    let queued = QUEUED.fetch_add(1, SeqCst) + 1;
    let asked_at = ASKED.load(SeqCst);
    st.queue.push(Request { id, first, last, asked_at, queued });
    let mut waited: Option<std::time::Instant> = None;
    loop {
        if let Some(i) = st.done.iter().position(|d| d.0 == id) {
            let answer = st.done.swap_remove(i).1;
            drop(st);
            if let Some(began) = waited {
                COUNTS[WAIT_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
            }
            return answer;
        }
        if !st.combining {
            st.combining = true;
            let mut after_own = 0;
            loop {
                let batch = std::mem::take(&mut st.queue);
                if batch.is_empty() {
                    break;
                }
                drop(st);
                let answers = {
                    let mut letgo = LetGo(Some(&batch));
                    let answers = answer(&batch);
                    letgo.0 = None;
                    answers
                };
                st = STATE.lock().unwrap_or_else(|e| e.into_inner());
                st.done.extend(answers);
                TOLD.notify_all();
                if st.done.iter().any(|d| d.0 == id) {
                    if after_own >= ROUNDS_AFTER_OWN {
                        break;
                    }
                    after_own += 1;
                }
            }
            st.combining = false;
            TOLD.notify_all();
            continue;
        }
        waited.get_or_insert_with(std::time::Instant::now);
        st = TOLD.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

/// While a batch is answered: if that panics, every request of it is
/// answered refused (its `writes` asks for itself) and the combining let go.
struct LetGo<'a>(Option<&'a [Request]>);

impl Drop for LetGo<'_> {
    fn drop(&mut self) {
        let Some(batch) = self.0 else {
            return;
        };
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        for r in batch {
            st.done.push((r.id, None));
        }
        st.combining = false;
        drop(st);
        TOLD.notify_all();
    }
}

/// The answers of a batch (taken after every request of it was queued).
fn answer(batch: &[Request]) -> Vec<(u64, Answer)> {
    COUNTS[BATCHES].fetch_add(1, Relaxed);
    let _who = crate::host::clock::Who::now(crate::host::clock::who::COMBINED);
    let mut order: Vec<usize> = (0..batch.len()).collect();
    order.sort_unstable_by_key(|&i| (batch[i].first, batch[i].last));
    let mut out: Vec<(u64, Answer)> = Vec::with_capacity(batch.len());
    let bridge = bridge();
    let mut i = 0;
    while i < order.len() {
        let first = batch[order[i]].first;
        let mut last = batch[order[i]].last;
        let mut k = i + 1;
        while k < order.len() {
            let r = &batch[order[k]];
            let joins = if r.first <= last {
                r.last.max(last) - first <= AHEAD_MAX
            } else {
                r.first - last <= bridge && r.last - first <= AHEAD_MAX && (last..r.first).all(title_watched)
            };
            if !joins {
                break;
            }
            last = last.max(r.last);
            k += 1;
        }
        let run: Vec<&Request> = order[i..k].iter().map(|&o| &batch[o]).collect();
        ask_run(first, last, &run, true, &mut out);
        i = k;
    }
    out
}

/// One kernel asking of `[first, last)` for `run` (requests in it, by
/// start), each answered into `out`; refused: those that overlap or touch
/// asked together, each such group once (`split`), else answered refused.
fn ask_run(first: usize, last: usize, run: &[&Request], split: bool, out: &mut Vec<(u64, Answer)>) {
    COUNTS[ASKINGS].fetch_add(1, Relaxed);
    let check = check();
    let answered = {
        let _range = Asking::hold(first, last);
        let seen = QUEUED.load(SeqCst);
        kernel_written(first, last).map(|pages| {
            let now = note_landed(first, last, &pages);
            let j = journal();
            run.iter()
                .map(|r| {
                    if check && (r.queued > seen || now <= r.asked_at) {
                        COUNTS[BREACHES].fetch_add(1, Relaxed);
                        tracing::warn!(first = r.first, last = r.last, now, asked_at = r.asked_at, "a writes asking combined was answered by an asking begun before it was queued");
                        return (r.id, None);
                    }
                    (r.id, Some((now, j.notes.range(r.first, r.last))))
                })
                .collect::<Vec<_>>()
        })
    };
    if let Some(answers) = answered {
        let covered: usize = merged_len(run);
        COUNTS[BRIDGED].fetch_add((last - first).saturating_sub(covered) as u64, Relaxed);
        out.extend(answers);
        return;
    }
    COUNTS[REFUSED_RUNS].fetch_add(1, Relaxed);
    // Groups of requests that overlap or touch, each asked once more.
    let mut groups: Vec<(usize, usize, Vec<&Request>)> = Vec::new();
    for &r in run {
        match groups.last_mut() {
            Some(g) if r.first <= g.1 => {
                g.1 = g.1.max(r.last);
                g.2.push(r);
            }
            _ => groups.push((r.first, r.last, vec![r])),
        }
    }
    if !split || (groups.len() == 1 && groups[0].0 == first && groups[0].1 == last) {
        COUNTS[REFUSED].fetch_add(run.len() as u64, Relaxed);
        out.extend(run.iter().map(|r| (r.id, None)));
        return;
    }
    for (a, b, rs) in groups {
        ask_run(a, b, &rs, false, out);
    }
}

/// The blocks requests of `run` (by start) cover, those they share once.
fn merged_len(run: &[&Request]) -> usize {
    let mut n = 0;
    let mut end = 0;
    for r in run {
        let from = r.first.max(end);
        if r.last > from {
            n += r.last - from;
        }
        end = end.max(r.last);
    }
    n
}

/// Whether a submission's ranges that lie alone are asked on its asking's
/// thread, those close together as one asking (`VICTORY_ASK_REST_ONE=1`).
pub(crate) fn rest_one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ASK_REST_ONE"))
}

/// Ranges alone up to this many blocks apart are one asking
/// (`VICTORY_ASK_REST_BRIDGE_KB`, KiB; 4096 when unset).
pub(super) fn rest_bridge() -> usize {
    static BLOCKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BLOCKS.get_or_init(|| blocks_from_kb(std::env::var("VICTORY_ASK_REST_BRIDGE_KB").ok().as_deref(), 4096))
}

/// The gaps (page ranges) [`ask_alone`] will walk between `pieces` (page
/// ranges in order, as a submission's asking's first part sorts them) that
/// its first part leaves alone (runs of one piece, `gap` its join): for the
/// asking to hold before it asks.
pub(super) fn rest_bridges(pieces: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    // Runs as the first part makes them; the alone ones.
    let mut alone: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len() && pieces[k].0 <= last + gap && last.max(pieces[k].1) - first <= AHEAD_MAX {
            last = last.max(pieces[k].1);
            k += 1;
        }
        if k - i == 1 || pieces.len() < 2 {
            alone.push((first, last));
        }
        i = k;
    }
    let bridge = rest_bridge();
    let mut out = Vec::new();
    let mut start = 0;
    for w in 0..alone.len().saturating_sub(1) {
        let (a, b) = (alone[w], alone[w + 1]);
        if b.0 > a.1 && b.0 - a.1 <= bridge && b.1 - alone[start].0 <= AHEAD_MAX {
            out.push((a.1, b.0));
        } else {
            start = w + 1;
        }
    }
    out
}

/// A submission's ranges alone (`ranges`: page ranges in order, none in
/// another), asked: those up to [`rest_bridge`] apart whose span lies in
/// one of `held` (page ranges in order; `None`: everything is held) as one
/// asking, by halves where refused. For each range, what the kernel found
/// (`None`: refused alone).
pub(super) fn ask_alone(ranges: &[(usize, usize)], held: Option<&[(usize, usize)]>) -> Vec<Option<Vec<(usize, u16)>>> {
    let _who = crate::host::clock::Who::of(crate::host::clock::who::SUB_ALONE);
    COUNTS[R_ALONE].fetch_add(ranges.len() as u64, Relaxed);
    let inside = |a: usize, b: usize| match held {
        None => true,
        Some(held) => {
            let i = held.partition_point(|&(_, end)| end <= a);
            held.get(i).is_some_and(|&(start, end)| start <= a && b <= end)
        }
    };
    let bridge = rest_bridge();
    let mut out: Vec<Option<Vec<(usize, u16)>>> = vec![None; ranges.len()];
    let mut i = 0;
    while i < ranges.len() {
        let mut k = i + 1;
        while k < ranges.len()
            && ranges[k].0 >= ranges[k - 1].1
            && ranges[k].0 - ranges[k - 1].1 <= bridge
            && ranges[k].1 - ranges[i].0 <= AHEAD_MAX
            && inside(ranges[i].0, ranges[k].1)
        {
            k += 1;
        }
        ask_group(&ranges[i..k], &mut out[i..k]);
        i = k;
    }
    out
}

/// One asking of `ranges` (in order) and what lies between; by halves if
/// refused. Each range's answer is what the asking found in it; the pages
/// found between go with the first range (they are noted all the same).
fn ask_group(ranges: &[(usize, usize)], out: &mut [Option<Vec<(usize, u16)>>]) {
    COUNTS[R_ASKINGS].fetch_add(1, Relaxed);
    let (first, last) = (ranges[0].0, ranges[ranges.len() - 1].1);
    match kernel_written(first, last) {
        Some(pages) => {
            let between: usize = (last - first) - ranges.iter().map(|r| r.1 - r.0).sum::<usize>();
            COUNTS[R_BRIDGED].fetch_add(between as u64, Relaxed);
            if ranges.len() == 1 {
                out[0] = Some(pages);
                return;
            }
            // Every range is answered (asked); the pages go with the first.
            for o in out.iter_mut() {
                *o = Some(Vec::new());
            }
            out[0] = Some(pages);
        }
        None if ranges.len() > 1 => {
            COUNTS[R_REFUSED].fetch_add(1, Relaxed);
            let half = ranges.len() / 2;
            let (a, b) = out.split_at_mut(half);
            ask_group(&ranges[..half], a);
            ask_group(&ranges[half..], b);
        }
        None => {}
    }
}

/// For the frame lines, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let n: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    if on() && n[REQUESTS] > 0.0 {
        tracing::info!(
            "writes asked together per frame (VICTORY_WRITES_COMBINE=1, bridge {} KiB): {:.1} requests in {:.1} batches, \
             {:.1} kernel askings ({:.0} blocks walked between, {:.1} runs refused, {:.1} requests answered refused), \
             {:.2} ms waited for another thread's batch, {:.0} check breaches",
            bridge() * (PAGE >> 10),
            n[REQUESTS],
            n[BATCHES],
            n[ASKINGS],
            n[BRIDGED],
            n[REFUSED_RUNS],
            n[REFUSED],
            n[WAIT_NS] / 1e6,
            n[BREACHES],
        );
    }
    if rest_one() && n[R_ALONE] > 0.0 {
        tracing::info!(
            "submissions' ranges alone per frame (VICTORY_ASK_REST_ONE=1, bridge {} KiB): {:.1} ranges in {:.1} kernel askings \
             ({:.0} blocks walked between, {:.1} runs refused)",
            rest_bridge() * (PAGE >> 10),
            n[R_ALONE],
            n[R_ASKINGS],
            n[R_BRIDGED],
            n[R_REFUSED],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::PAGE;
    use super::{BREACHES, COUNTS, ask_alone, blocks_from_kb, writes};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn the_bridge_knobs_read_kib() {
        assert_eq!(blocks_from_kb(None, 1024), 16);
        assert_eq!(blocks_from_kb(Some("0"), 1024), 0);
        assert_eq!(blocks_from_kb(Some(" 256 "), 1024), 4);
        assert_eq!(blocks_from_kb(Some("x"), 4096), 64);
    }

    /// Several threads' `writes` asked together, between the title's writes:
    /// every page written before a request is found by it or noted before
    /// under a lower number, and every answer comes after the request.
    #[test]
    fn no_write_is_lost_with_writes_combined() {
        const PAGES: usize = 64;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        let base = at / PAGE;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 15485863 + 11;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..3000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(6) + 1);
                        let to = page + 1 + next((PAGES - page).min(6));
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(base + from, base + to).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == base + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        assert!(written.iter().all(|w| (base + from..base + to).contains(&w.0)), "{written:?}");
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert_eq!(COUNTS[BREACHES].load(std::sync::atomic::Ordering::Relaxed), 0);
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Ranges alone bridged: one asking finds the writes in each and those
    /// between (noted by the caller with the first range's); a run refused
    /// (into memory not watched) is asked by halves.
    #[test]
    fn ranges_alone_asked_together_find_every_write() {
        // SAFETY (all): reservations of our own, freed at the end.
        let free = unsafe { VirtualAlloc(std::ptr::null(), 40 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(free, 0);
        unsafe { VirtualFree(free as *mut _, 0, MEM_RELEASE) };
        let p = unsafe { VirtualAlloc(free as *const _, 32 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        let plain = unsafe { VirtualAlloc((free + 32 * PAGE) as *const _, 8 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_eq!(p, free, "the place was taken meanwhile");
        let b = p / PAGE;
        unsafe {
            for block in [1, 5, 9, 20] {
                ((p + block * PAGE + 8) as *mut u8).write_volatile(1);
            }
        }
        let ranges = [(b + 1, b + 2), (b + 9, b + 10), (b + 20, b + 21)];
        let found = ask_alone(&ranges, None);
        let all: Vec<usize> = found.iter().flatten().flatten().map(|p| p.0).collect();
        assert!(found.iter().all(Option::is_some), "{found:?}");
        for block in [1, 5, 9, 20] {
            assert!(all.contains(&(b + block)), "block {block} lost: {all:?}");
        }
        // Held only around the first two: the third asked alone, nothing lost.
        unsafe {
            for block in [1, 9, 20] {
                ((p + block * PAGE + 8) as *mut u8).write_volatile(2);
            }
        }
        let found = ask_alone(&ranges, Some(&[(b, b + 12), (b + 20, b + 21)]));
        let all: Vec<usize> = found.iter().flatten().flatten().map(|p| p.0).collect();
        for block in [1, 9, 20] {
            assert!(all.contains(&(b + block)), "block {block} lost: {all:?}");
        }
        if plain == free + 32 * PAGE {
            // A run into memory the kernel does not watch: by halves.
            unsafe { ((p + 30 * PAGE) as *mut u8).write_volatile(3) };
            let found = ask_alone(&[(b + 30, b + 31), (b + 33, b + 34)], None);
            assert!(found[0].as_ref().is_some_and(|f| f.iter().any(|p| p.0 == b + 30)), "{found:?}");
            assert!(found[1].is_none(), "{found:?}");
        }
        unsafe {
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
            if plain != 0 {
                VirtualFree(plain as *mut _, 0, MEM_RELEASE);
            }
        }
    }
}
