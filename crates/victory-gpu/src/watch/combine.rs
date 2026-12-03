//! The landings' kernel askings of the blocks they put through the title's
//! own address, made together across landing threads
//! (`VICTORY_LAND_ASK_COMBINE=1`; off by default).
//!
//! What it was: every landing job asks the kernel about each block it landed
//! in, once its bytes are in ([`super::landed_title`]), on six landing
//! threads at once: 487 askings a frame, 12.7 ms of those threads (walking
//! run t38-base-2), 26 microseconds each for 64 KiB the kernel walks in
//! 0.2. Measured apart from the game (`wwbench`, i7-14700F): a write-watch
//! asking costs 0.2-0.3 us a call and 0.7 us a MiB walked (1.4 with fifteen
//! threads busy); the kernel's askings of one process wait for each other
//! (eight threads asking the same reservation make no more askings a
//! millisecond than one); and an asking that resets a written page while
//! other threads of the process run elsewhere sends their processors a
//! flush of what they hold of its page tables, some 4 us a call more (256
//! askings of 1 MiB with four written pages each: 1.36 ms beside seven busy
//! threads, 0.30 ms alone; one asking of the 256 MiB, 0.57). Every landing
//! asking resets pages (ours, just written): its flush interrupts the
//! submitting thread too, and the call queues behind the submissions' own.
//!
//! What this does: a landing job's blocks are put in a queue, and the
//! first job to find no asking under way makes the askings of everything
//! queued then (its own and the other jobs'), while those wait; neighbours
//! and blocks less than `VICTORY_LAND_ASK_BRIDGE_KB` apart (1024 by default;
//! 0: neighbours only) are one kernel asking.
//!
//! What is the same: every block is asked about after its bytes are in
//! (it is queued after them, and the batch is taken after it is queued),
//! under its range held ([`super::Asking`]); every page any asking found
//! written is noted under that asking's number ([`super::note_landed`]), the
//! blocks between those landed in too (as any asking notes what it finds,
//! [`super::ask_ahead`]'s between its ranges). A block is bridged over only if
//! the kernel watches it ([`super::title_watched`]); a run the kernel refuses
//! anyway (across two reservations) is asked about by neighbours, and
//! those it refuses block by block, as before. Blocks the kernel does not
//! watch are answered `None`, as before.
//!
//! `VICTORY_LAND_ASK_COMBINE_CHECK=1`: each answer is checked to come from an
//! asking numbered after the block was queued (the asking began after the
//! bytes were in); a breach is logged, and the block answered `None` (its
//! copy's next refresh takes it again, as for a block not noted).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};

use super::{AHEAD_MAX, ASKED, Asking, PAGE, kernel_written, landed_title, note_landed, title_watched};

/// Whether landings' askings are combined (`VICTORY_LAND_ASK_COMBINE=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_ASK_COMBINE"))
}

/// Blocks up to this many apart are asked about together, with those
/// between (`VICTORY_LAND_ASK_BRIDGE_KB`, KiB; 1024 when unset).
fn bridge() -> usize {
    static BLOCKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BLOCKS.get_or_init(|| bridge_from_kb(std::env::var("VICTORY_LAND_ASK_BRIDGE_KB").ok().as_deref()))
}

fn bridge_from_kb(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1024).min(64 << 10) / (PAGE >> 10)
}

fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(test) || crate::switch::on("VICTORY_LAND_ASK_COMBINE_CHECK"))
}

/// Since the last line: requests, their blocks, batches, kernel askings made
/// for them, blocks walked between landed ones, runs the kernel refused,
/// nanoseconds requesters waited for another's batch, check breaches.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const REQUESTS: usize = 0;
const BLOCKS: usize = 1;
const BATCHES: usize = 2;
const ASKINGS: usize = 3;
const BRIDGED: usize = 4;
const REFUSED: usize = 5;
const WAIT_NS: usize = 6;
const BREACHES: usize = 7;

struct Request {
    id: u64,
    blocks: Vec<usize>,
    /// [`ASKED`] when it was queued: every answer is above it.
    queued_at: u64,
}

struct State {
    queue: Vec<Request>,
    /// Answers not yet taken by their requesters: (id, answer).
    done: Vec<(u64, Vec<Option<u64>>)>,
    combining: bool,
    next_id: u64,
}

static STATE: Mutex<State> = Mutex::new(State { queue: Vec::new(), done: Vec::new(), combining: false, next_id: 0 });
/// Told when answers are in or the combining thread let go.
static TOLD: Condvar = Condvar::new();

/// The most batches one combining thread makes after its own answer is in,
/// before it leaves the rest to a thread that waits.
const ROUNDS_AFTER_OWN: u32 = 1;

/// [`super::landed_title_runs`] of `blocks` (in order, each once) made
/// together with other landing threads' (see the module): for each block
/// the number of the asking that took it, or `None` where
/// [`super::landed_title`] answers `None`.
pub(crate) fn landed_title_combined(blocks: &[usize]) -> Vec<Option<u64>> {
    debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
    if blocks.is_empty() {
        return Vec::new();
    }
    COUNTS[REQUESTS].fetch_add(1, Relaxed);
    COUNTS[BLOCKS].fetch_add(blocks.len() as u64, Relaxed);
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let id = st.next_id;
    st.next_id += 1;
    // (Under the lock: the batch that takes it is taken after this.)
    let queued_at = ASKED.load(std::sync::atomic::Ordering::SeqCst);
    st.queue.push(Request { id, blocks: blocks.to_vec(), queued_at });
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

/// While a batch is being answered: if that panics, every request of it is
/// answered `None` (not noted: the copies take the blocks again) and the
/// combining let go, so no requester waits for ever.
struct LetGo<'a>(Option<&'a [Request]>);

impl Drop for LetGo<'_> {
    fn drop(&mut self) {
        let Some(batch) = self.0 else {
            return;
        };
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        for r in batch {
            st.done.push((r.id, vec![None; r.blocks.len()]));
        }
        st.combining = false;
        drop(st);
        TOLD.notify_all();
    }
}

/// The answers of a batch: each request's blocks asked about together with
/// the others'.
fn answer(batch: &[Request]) -> Vec<(u64, Vec<Option<u64>>)> {
    COUNTS[BATCHES].fetch_add(1, Relaxed);
    let mut all: Vec<usize> = batch.iter().flat_map(|r| r.blocks.iter().copied()).collect();
    all.sort_unstable();
    all.dedup();
    let nows = ask_blocks(&all, bridge());
    let check = check();
    batch
        .iter()
        .map(|r| {
            let out = r
                .blocks
                .iter()
                .map(|b| {
                    let now = all.binary_search(b).ok().and_then(|i| nows[i]);
                    if check && now.is_some_and(|n| n <= r.queued_at) {
                        COUNTS[BREACHES].fetch_add(1, Relaxed);
                        tracing::warn!(block = b, ?now, queued_at = r.queued_at, "landing asking answered by an asking made before it was queued");
                        return None;
                    }
                    now
                })
                .collect();
            (r.id, out)
        })
        .collect()
}

/// For each of `blocks` (in order, each once) the number of the asking that
/// took it: runs of watched blocks at most `bridge` apart, those between
/// watched too, one asking each.
fn ask_blocks(blocks: &[usize], bridge: usize) -> Vec<Option<u64>> {
    let watched: Vec<bool> = blocks.iter().map(|&b| title_watched(b)).collect();
    let mut out: Vec<Option<u64>> = vec![None; blocks.len()];
    let mut i = 0;
    while i < blocks.len() {
        if !watched[i] {
            i += 1;
            continue;
        }
        let mut k = i + 1;
        while k < blocks.len()
            && watched[k]
            && blocks[k] - blocks[k - 1] - 1 <= bridge
            && blocks[k] + 1 - blocks[i] <= AHEAD_MAX
            && (blocks[k - 1] + 1..blocks[k]).all(title_watched)
        {
            k += 1;
        }
        ask_run(&blocks[i..k], &mut out[i..k]);
        i = k;
    }
    out
}

/// One asking of `blocks` (watched, in order) and what lies between; if
/// refused, by neighbours, and those refused block by block.
fn ask_run(blocks: &[usize], out: &mut [Option<u64>]) {
    let _who = crate::host::clock::Who::of(crate::host::clock::who::LANDING);
    let (first, last) = (blocks[0], blocks[blocks.len() - 1] + 1);
    if blocks.len() == 1 {
        COUNTS[ASKINGS].fetch_add(1, Relaxed);
        out[0] = landed_title(first);
        return;
    }
    COUNTS[ASKINGS].fetch_add(1, Relaxed);
    let asked = {
        let _range = Asking::hold(first, last);
        kernel_written(first, last).map(|pages| note_landed(first, last, &pages))
    };
    if let Some(now) = asked {
        COUNTS[BRIDGED].fetch_add((last - first - blocks.len()) as u64, Relaxed);
        out.iter_mut().for_each(|o| *o = Some(now));
        return;
    }
    COUNTS[REFUSED].fetch_add(1, Relaxed);
    if blocks.windows(2).all(|w| w[1] == w[0] + 1) {
        // Neighbours all: block by block.
        for (o, &block) in out.iter_mut().zip(blocks) {
            COUNTS[ASKINGS].fetch_add(1, Relaxed);
            *o = landed_title(block);
        }
        return;
    }
    let mut i = 0;
    while i < blocks.len() {
        let mut k = i + 1;
        while k < blocks.len() && blocks[k] == blocks[k - 1] + 1 {
            k += 1;
        }
        ask_run(&blocks[i..k], &mut out[i..k]);
        i = k;
    }
}

/// For the frame-rate line, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let n: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    if !on() || n[REQUESTS] == 0.0 {
        return;
    }
    tracing::info!(
        "landings' askings combined per frame (VICTORY_LAND_ASK_COMBINE=1, bridge {} KiB): {:.1} requests of {:.0} blocks \
         in {:.1} batches, {:.1} kernel askings ({:.0} blocks walked between, {:.1} runs refused), {:.2} ms waited for another \
         thread's batch, {:.0} check breaches",
        bridge() * (PAGE >> 10),
        n[REQUESTS],
        n[BLOCKS],
        n[BATCHES],
        n[ASKINGS],
        n[BRIDGED],
        n[REFUSED],
        n[WAIT_NS] / 1e6,
        n[BREACHES],
    );
}

#[cfg(test)]
mod tests {
    use super::super::{PAGE, journal, writes};
    use super::{ask_blocks, bridge_from_kb, landed_title_combined};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn the_bridge_knob_reads_kib() {
        assert_eq!(bridge_from_kb(None), 16);
        assert_eq!(bridge_from_kb(Some("0")), 0);
        assert_eq!(bridge_from_kb(Some(" 256 ")), 4);
        assert_eq!(bridge_from_kb(Some("x")), 16);
    }

    /// Blocks bridged over a gap are one asking: the landed blocks and a
    /// written block between them are noted under its number; memory the
    /// kernel does not watch is answered `None`; a write after it is told
    /// under a later number.
    #[test]
    fn bridged_blocks_lose_no_write() {
        // Two reservations of ours side by side: 16 blocks write-watched,
        // then 8 not (placed where 24 blocks were just free).
        // SAFETY (all): reservations of our own, freed at the end.
        let free = unsafe { VirtualAlloc(std::ptr::null(), 24 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(free, 0);
        unsafe { VirtualFree(free as *mut _, 0, MEM_RELEASE) };
        let p = unsafe { VirtualAlloc(free as *const _, 16 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        let plain = unsafe { VirtualAlloc((free + 16 * PAGE) as *const _, 8 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_eq!(p, free, "the place was taken meanwhile");
        let b = p / PAGE;
        let note = |block: usize| journal().notes.range(block, block + 1).first().map(|n| n.1);
        // SAFETY (all): committed pages of ours.
        unsafe {
            for block in [1, 4, 5, 9] {
                ((p + block * PAGE + 8) as *mut u8).write_volatile(1);
            }
        }
        let nows = ask_blocks(&[b + 1, b + 3, b + 9], 5);
        let run = nows[0].expect("watched");
        assert_eq!(nows, vec![Some(run); 3], "bridged over at most 5 blocks");
        // Blocks 4 and 5 lay between: found written, noted under the run.
        assert_eq!((note(b + 1), note(b + 4), note(b + 5), note(b + 9)), (Some(run), Some(run), Some(run), Some(run)));
        // A gap past the bridge: two askings.
        unsafe { ((p + 14 * PAGE) as *mut u8).write_volatile(3) };
        let nows = ask_blocks(&[b + 2, b + 14], 5);
        assert!(nows[0].is_some() && nows[1].is_some() && nows[0] != nows[1], "{nows:?}");
        assert_eq!(note(b + 14), nows[1]);
        // Written after: told under a later number.
        unsafe { ((p + 2 * PAGE) as *mut u8).write_volatile(2) };
        let (_, written) = writes(p, p + 16 * PAGE, false).expect("watched");
        assert!(written.iter().any(|&(page, n)| page == b + 2 && n > run), "{written:?}");
        if plain == free + 16 * PAGE {
            // A run into memory the kernel does not watch: refused, then
            // asked by neighbours; the watched block noted, the other `None`.
            unsafe { ((p + 15 * PAGE) as *mut u8).write_volatile(4) };
            let nows = ask_blocks(&[b + 15, b + 18], 5);
            assert!(nows[0].is_some() && nows[1].is_none(), "{nows:?}");
            assert_eq!(note(b + 15), nows[0]);
        }
        unsafe {
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
            if plain != 0 {
                VirtualFree(plain as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Landings on several threads, their askings combined, between a
    /// title's writes and the askings after them: no write is lost, and
    /// every landed block is answered by an asking after it was written.
    #[test]
    fn no_write_is_lost_with_landings_combined() {
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 15485863 + 7;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..3000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        if next(2) == 0 {
                            // A landing: its bytes in, then its blocks asked.
                            let a = next(PAGES - 8);
                            let blocks: Vec<usize> = [a, a + 1, a + 4, a + 7].iter().map(|b| at / PAGE + b).collect();
                            let before = super::ASKED.load(std::sync::atomic::Ordering::SeqCst);
                            // SAFETY: as above.
                            unsafe { ((at + (a + 4) * PAGE + 64 + t * 8) as *mut u64).write_volatile(2) };
                            let nows = landed_title_combined(&blocks);
                            assert!(nows.iter().all(|n| n.is_some_and(|n| n > before)), "{nows:?} not after {before}");
                            let noted = journal().notes.range(at / PAGE + a + 4, at / PAGE + a + 5);
                            assert!(noted.first().is_some_and(|n| n.1 > before), "{noted:?}");
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert_eq!(super::COUNTS[super::BREACHES].load(std::sync::atomic::Ordering::Relaxed), 0);
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
