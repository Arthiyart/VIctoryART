//! Memory its owner tells the writes of (`VICTORY_MEMORY_OWNED=1`,
//! [`super::own`]): what leaving it out of the kernel's askings saves, and a
//! check that no write of it goes untold (`VICTORY_MEMORY_OWNED_CHECK=1`; off
//! by default).
//!
//! Why: the submissions' askings walk 5 to 7 GB of page tables a frame
//! (walking run t42-check: "submissions' ranges alone" 241 kernel askings
//! over 3074 MB, "submissions' runs" 189 over 2232 MB, 21.6 ms of the asking
//! threads' time, and the submitting thread waits 5.4 ms a frame for the
//! asking begun ahead). The same gigabyte is asked again by every submission
//! that reaches title memory by address: [`crate::memory`]'s
//! `Memory::bring_up` refreshes each of its 64 MiB arenas (17 of them, 1002
//! MB, in that run) whole for every list that reaches them, each arena a
//! reservation of its own (so a range alone), and some three submissions a
//! frame do (the "ranges alone" are 2.7 to 3.8 times the arenas' size in
//! every t42 run). Only `memory.rs` writes the arenas and their directory,
//! and it tells every write (`owner_wrote`, `owner_told`): with
//! `VICTORY_MEMORY_OWNED=1` (trustno1-coder/VIctory-NVIDIA 59e7a0133, never
//! measured on this tree) the journal alone answers for them and the kernel
//! is not asked. Measured apart (`runs-bench`, i7-14700F): asking 17 arenas
//! of 64 MiB three times, 150 pages written, takes 2.26 ms on one thread
//! (0.69 us a MiB), 0.67 ms of wall time spread over six.
//!
//! `VICTORY_MEMORY_OWNED_CHECK=1` without `VICTORY_MEMORY_OWNED`: nothing is
//! answered differently. The ranges that would be owned are remembered, and
//! every kernel asking of them is counted (by submissions and by others):
//! the line tells what the owned memory would leave out, in the run itself.
//!
//! `VICTORY_MEMORY_OWNED_CHECK=1` with `VICTORY_MEMORY_OWNED=1`: at each
//! frame line every owned range is asked of the kernel anyway (nobody else
//! asks it then, so the reset takes nothing from anyone). A 4 KiB page the
//! kernel finds written was written after the previous check's asking of
//! its range began, so after the asking number read just before it; its
//! owner tells a write after the bytes are in, with a number taken then,
//! which is higher. So by the next frame line the journal must hold a note
//! of its 64 KiB page newer than that number; one that does not is a write
//! nobody told: logged, and noted written then, so the refreshes copy it
//! from there on. A range's first check only sets where the next one starts.
//!
//! **The kernel counts a read as a write** of a 4 KiB page of committed
//! memory that was never touched: its first touch, a read, gives it a page of
//! zeros, and `GetWriteWatch` names that page written (measured on this PC,
//! Windows 11 26300: 16 MiB committed with `MEM_WRITE_WATCH`, its first half
//! read a byte a page, 2048 of 2048 pages found written; nothing written, and
//! reads of pages trimmed and taken back, none). `memory.rs` reads memory of
//! its own it never wrote: the directory's empty entries for every page it
//! looks up (`Memory::copy_of`; 4 KiB of entries is 32 MiB of title address
//! space), an arena's page before it compares (`Memory::take`). So the check
//! keeps, per 4 KiB page of owned memory, whether it may hold other than the
//! zeros it was committed with: once a write of it is told, or the check
//! finds it holding other than zeros, it may. A page found written that still
//! may not, and holds zeros, held zeros before and holds zeros now: nothing
//! was written that a copy could lack (an untold write of zeros over zeros
//! changes no byte). It is counted apart ("read untouched") and not noted.
//! Any other untold page is warned of with what `memory.rs` has there
//! ([`crate::memory::describe_owned`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release, Ordering::SeqCst};
use std::sync::{Mutex, RwLock};

use super::{ASKED, KERNEL_PAGE, OWNED, PAGE, WHOLE, last_write, note_found, owned_on};

/// Whether the check (or, without `VICTORY_MEMORY_OWNED`, the measure) is on.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_MEMORY_OWNED_CHECK"))
}

/// Without `VICTORY_MEMORY_OWNED`: the page ranges that would be owned.
static WOULD: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
static WOULD_ANY: AtomicBool = AtomicBool::new(false);

/// [`super::own`] of `[start, start + len)` refused for the switch being off:
/// remembered with the measure on.
pub(super) fn would(start: usize, len: usize) {
    if owned_on() || !on() || len == 0 || !start.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
        return;
    }
    WOULD.write().unwrap_or_else(|e| e.into_inner()).push((start / PAGE, (start + len) / PAGE));
    WOULD_ANY.store(true, Release);
}

/// [`super::disown`]: forgotten.
pub(super) fn would_forget(start: usize) {
    if !WOULD_ANY.load(Acquire) {
        return;
    }
    WOULD.write().unwrap_or_else(|e| e.into_inner()).retain(|r| r.0 != start / PAGE);
}

// The measure's counts since the last line: kernel askings wholly in memory
// that would be owned (all, by submissions), their bytes, nanoseconds, pages
// found, refusals; askings that only overlap it.
const M_CALLS: usize = 0;
const M_SUB_CALLS: usize = 1;
const M_BYTES: usize = 2;
const M_SUB_BYTES: usize = 3;
const M_NS: usize = 4;
const M_SUB_NS: usize = 5;
const M_PAGES: usize = 6;
const M_REFUSED: usize = 7;
const M_PARTLY: usize = 8;
static MEASURED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// A kernel asking of the pages `[first, last)` took `ns` and found `pages`
/// (4 KiB), or was refused: counted if it lies in memory that would be owned.
pub(super) fn asked(first: usize, last: usize, refused: bool, pages: usize, ns: u64) {
    if !WOULD_ANY.load(Acquire) {
        return;
    }
    let (inside, partly) = {
        let would = WOULD.read().unwrap_or_else(|e| e.into_inner());
        let inside = would.iter().any(|&(a, b)| a <= first && last <= b);
        (inside, !inside && would.iter().any(|&(a, b)| a < last && first < b))
    };
    if partly {
        MEASURED[M_PARTLY].fetch_add(1, Relaxed);
    }
    if !inside {
        return;
    }
    use crate::host::clock::who;
    let sub = matches!(crate::host::clock::who_now(), who::SUB_RUNS | who::SUB_ALONE);
    let bytes = ((last - first) * PAGE) as u64;
    MEASURED[M_CALLS].fetch_add(1, Relaxed);
    MEASURED[M_BYTES].fetch_add(bytes, Relaxed);
    MEASURED[M_NS].fetch_add(ns, Relaxed);
    MEASURED[M_PAGES].fetch_add(pages as u64, Relaxed);
    MEASURED[M_REFUSED].fetch_add(u64::from(refused), Relaxed);
    if sub {
        MEASURED[M_SUB_CALLS].fetch_add(1, Relaxed);
        MEASURED[M_SUB_BYTES].fetch_add(bytes, Relaxed);
        MEASURED[M_SUB_NS].fetch_add(ns, Relaxed);
    }
}

// With `VICTORY_MEMORY_OWNED=1`, since the last line: submissions' ranges
// left out of their askings and their bytes; other `writes` answered from
// the journal and their bytes.
const S_SUB: usize = 0;
const S_SUB_BYTES: usize = 1;
const S_WRITES: usize = 2;
const S_WRITES_BYTES: usize = 3;
static SKIPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A submission's asking left the owned pages `[first, last)` out.
pub(super) fn skipped(first: usize, last: usize) {
    SKIPPED[S_SUB].fetch_add(1, Relaxed);
    SKIPPED[S_SUB_BYTES].fetch_add(((last - first) * PAGE) as u64, Relaxed);
}

/// A `writes` of the owned pages `[first, last)` was answered from the journal.
pub(super) fn answered(first: usize, last: usize) {
    SKIPPED[S_WRITES].fetch_add(1, Relaxed);
    SKIPPED[S_WRITES_BYTES].fetch_add(((last - first) * PAGE) as u64, Relaxed);
}

/// The check's state: per owned range (by its first page), the asking
/// number read before its last check; the pages found then, each with the
/// number its note must pass (that of the check before), judged at the next.
struct Check {
    since: std::collections::HashMap<usize, u64>,
    /// The 4 KiB pages found (by address), the number their 64 KiB page's
    /// note must pass, and whether they held zeros found and may not hold
    /// other ([`MAY_HOLD`]): a read of untouched memory if nothing is told.
    pending: Vec<(usize, u64, bool)>,
}

/// The 4 KiB pages of owned memory (address / 4096) that may hold other than
/// the zeros they were committed with: a write of them was told, or the check
/// found them holding other. With the check on.
static MAY_HOLD: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// [`super::owner_note`]: the owner wrote `[at, at + len)` of owned memory.
pub(super) fn told(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let mut may = MAY_HOLD.lock().unwrap_or_else(|e| e.into_inner());
    let may = may.get_or_insert_with(Default::default);
    may.extend(at / KERNEL_PAGE..(at + len).div_ceil(KERNEL_PAGE));
}

/// Whether the 4 KiB page at `at` (owned memory, committed) holds zeros alone.
fn zeros(at: usize) -> bool {
    // SAFETY: owned memory is ours and committed while owned; the page was
    // just found written, so it is in memory. Only read.
    let words = unsafe { std::slice::from_raw_parts(at as *const u64, KERNEL_PAGE / 8) };
    words.iter().all(|&w| w == 0)
}

static CHECK: Mutex<Option<Check>> = Mutex::new(None);

// The check's counts since the last line: checks, bytes asked, nanoseconds,
// 4 KiB pages found, 64 KiB pages found untold.
const C_CHECKS: usize = 0;
const C_BYTES: usize = 1;
const C_NS: usize = 2;
const C_PAGES: usize = 3;
const C_UNTOLD: usize = 4;
/// 4 KiB pages found written untold that held zeros never written: reads.
const C_READ: usize = 5;
static CHECKED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static READ_ALL: AtomicU64 = AtomicU64::new(0);
static UNTOLD_ALL: AtomicU64 = AtomicU64::new(0);

/// The kernel's written 4 KiB pages of `[first, last)` (64 KiB pages), reset;
/// `None` if it refuses.
fn kernel_found(first: usize, last: usize, found: &mut Vec<usize>) -> Option<usize> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    if found.len() < count {
        found.resize(count, 0);
    }
    let mut granularity = 0;
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    (!failed).then_some(count)
}

/// One check of every owned range (see the module's words); what it found
/// untold is noted written now.
pub(super) fn check_now() {
    let ranges: Vec<(usize, usize)> = OWNED.read().unwrap_or_else(|e| e.into_inner()).clone();
    let mut held = CHECK.lock().unwrap_or_else(|e| e.into_inner());
    let c = held.get_or_insert_with(Check::new);
    let began = std::time::Instant::now();
    check_with(c, &ranges);
    CHECKED[C_CHECKS].fetch_add(1, Relaxed);
    CHECKED[C_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

impl Check {
    fn new() -> Check {
        Check { since: Default::default(), pending: Vec::new() }
    }
}

/// [`check_now`] of `ranges` (64 KiB pages) with the state `c`: the 64 KiB
/// pages found untold (noted written now).
fn check_with(c: &mut Check, ranges: &[(usize, usize)]) -> usize {
    // The pages found by the check before, judged now.
    let mut untold: Vec<(usize, u16)> = Vec::new();
    let mut first_untold: Vec<(usize, u64, u64)> = Vec::new();
    let mut reads = 0u64;
    for (at, since, untouched) in std::mem::take(&mut c.pending) {
        let page = at / PAGE;
        let last = last_write(page);
        if last > since {
            continue;
        }
        if untouched {
            reads += 1;
            continue;
        }
        untold.push((page, WHOLE));
        if first_untold.len() < 4 {
            first_untold.push((at, since, last));
        }
    }
    if reads != 0 {
        CHECKED[C_READ].fetch_add(reads, Relaxed);
        READ_ALL.fetch_add(reads, Relaxed);
    }
    untold.sort_unstable();
    untold.dedup();
    if !untold.is_empty() {
        note_found(&untold);
        CHECKED[C_UNTOLD].fetch_add(untold.len() as u64, Relaxed);
        let n = UNTOLD_ALL.fetch_add(untold.len() as u64, Relaxed) + untold.len() as u64;
        // What each of the first is: its owned range, what its bytes hold,
        // what `memory.rs` keeps there.
        let what: Vec<String> = first_untold
            .iter()
            .map(|&(at, since, last)| {
                let range = ranges.iter().position(|&(a, b)| a <= at / PAGE && at / PAGE < b);
                let words = {
                    // SAFETY: as in `zeros`.
                    let w = unsafe { std::slice::from_raw_parts(at as *const u32, KERNEL_PAGE / 4) };
                    let nonzero = w.iter().filter(|&&x| x != 0).count();
                    let first = w.iter().position(|&x| x != 0);
                    format!(
                        "{nonzero} of 1024 dwords not zero{}",
                        first.map_or(String::new(), |k| format!(", first +{:#x} = {:#010x}", k * 4, w[k]))
                    )
                };
                format!(
                    "{at:#x} (owned range {}, +{:#x}): {words}; its 64 KiB page last noted at asking {last}, found after {since}; {}",
                    range.map_or("?".into(), |r| r.to_string()),
                    range.map_or(0, |r| at - ranges[r].0 * PAGE),
                    crate::memory::describe_owned(at)
                )
            })
            .collect();
        tracing::warn!(
            pages = untold.len(),
            first = format_args!("{:#x}", untold[0].0 * PAGE),
            n,
            what = %what.join(" | "),
            "memory its owner tells was written untold (VICTORY_MEMORY_OWNED_CHECK): noted written now"
        );
    }
    let mut since = std::collections::HashMap::with_capacity(ranges.len());
    let mut found = Vec::new();
    for &(first, last) in ranges {
        if first >= last {
            continue;
        }
        // Read before the kernel is asked: what it finds was written after
        // the check before this one read its own.
        let now = ASKED.load(SeqCst);
        let Some(count) = kernel_found(first, last, &mut found) else {
            continue;
        };
        CHECKED[C_BYTES].fetch_add(((last - first) * PAGE) as u64, Relaxed);
        CHECKED[C_PAGES].fetch_add(count as u64, Relaxed);
        // Each 4 KiB page found: whether it held zeros never written (a
        // read of untouched memory, if nothing is told of it).
        let before = c.since.get(&first).copied();
        if count != 0 {
            let mut may = MAY_HOLD.lock().unwrap_or_else(|e| e.into_inner());
            let may = may.get_or_insert_with(Default::default);
            for &at in &found[..count] {
                let untouched = zeros(at) && !may.contains(&(at / KERNEL_PAGE));
                if !untouched {
                    may.insert(at / KERNEL_PAGE);
                }
                if let Some(before) = before {
                    c.pending.push((at, before, untouched));
                }
            }
        }
        since.insert(first, now);
    }
    c.since = since;
    untold.len()
}

/// The frame line's: with `VICTORY_MEMORY_OWNED=1` what was left out (and the
/// check, made here); with the measure alone what would be.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let mb = |b: f64| b / 1e6;
    if owned_on() {
        let (n, bytes) = {
            let owned = OWNED.read().unwrap_or_else(|e| e.into_inner());
            (owned.len(), owned.iter().map(|r| (r.1 - r.0) * PAGE).sum::<usize>())
        };
        if n == 0 {
            return;
        }
        let s: Vec<f64> = SKIPPED.iter().map(per).collect();
        let mut text = format!(
            "memory its owner tells (VICTORY_MEMORY_OWNED=1): {n} ranges, {:.0} MB; per frame {:.1} of the submissions' ranges \
             ({:.0} MB) left out of their kernel askings, {:.1} other askings ({:.0} MB) answered from the journal",
            mb(bytes as f64),
            s[S_SUB],
            mb(s[S_SUB_BYTES]),
            s[S_WRITES],
            mb(s[S_WRITES_BYTES]),
        );
        if on() {
            check_now();
            let checks = CHECKED[C_CHECKS].swap(0, Relaxed).max(1) as f64;
            let c: Vec<f64> = CHECKED.iter().map(|v| v.swap(0, Relaxed) as f64).collect();
            text += &format!(
                "; checked (VICTORY_MEMORY_OWNED_CHECK=1): {:.0} MB asked of the kernel in {:.2} ms, {:.0} pages of 4 KiB found \
                 written, {:.0} of 64 KiB untold ({} in all), {:.0} of 4 KiB read untouched ({} in all: reads of zeros never \
                 written, which the kernel counts as writes; nothing changed)",
                mb(c[C_BYTES] / checks),
                c[C_NS] / 1e6 / checks,
                c[C_PAGES] / checks,
                c[C_UNTOLD],
                UNTOLD_ALL.load(Relaxed),
                c[C_READ],
                READ_ALL.load(Relaxed),
            );
        }
        tracing::info!("{text}");
        return;
    }
    if !on() || !WOULD_ANY.load(Acquire) {
        return;
    }
    let (n, bytes) = {
        let would = WOULD.read().unwrap_or_else(|e| e.into_inner());
        (would.len(), would.iter().map(|r| (r.1 - r.0) * PAGE).sum::<usize>())
    };
    let m: Vec<f64> = MEASURED.iter().map(per).collect();
    tracing::info!(
        "memory its owner would tell, measured (VICTORY_MEMORY_OWNED_CHECK=1, VICTORY_MEMORY_OWNED unset): {n} ranges, {:.0} MB; \
         per frame {:.1} kernel askings of it ({:.1} by submissions) over {:.0} MB ({:.0} by submissions) in {:.2} ms ({:.2} by \
         submissions), {:.0} pages of 4 KiB found written, {:.1} refused; {:.1} askings partly in it: what VICTORY_MEMORY_OWNED=1 \
         leaves out",
        mb(bytes as f64),
        m[M_CALLS],
        m[M_SUB_CALLS],
        mb(m[M_BYTES]),
        mb(m[M_SUB_BYTES]),
        m[M_NS] / 1e6,
        m[M_SUB_NS] / 1e6,
        m[M_PAGES],
        m[M_REFUSED],
        m[M_PARTLY],
    );
}

#[cfg(test)]
mod tests {
    use super::super::{PAGE, disown, journal_mut, next_asking, own_always, owner_wrote, writes};
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn watched(len: usize) -> usize {
        // SAFETY: a fresh allocation.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        at
    }

    /// Owned memory written and told passes the check; written untold, the
    /// check finds it at the next one and notes it, so a copy taken before
    /// sees it as newer; told late (between two checks), it passes.
    #[test]
    fn the_check_finds_writes_not_told() {
        let len = 4 * PAGE;
        let at = watched(len);
        assert!(own_always(at, len));
        let ranges = [(at / PAGE, (at + len) / PAGE)];
        let mut c = Check::new();
        // The first check sets where the next starts.
        assert_eq!(check_with(&mut c, &ranges), 0);
        // Told: the owner's note comes after the bytes.
        // SAFETY: our allocation.
        unsafe { (at as *mut u8).write_volatile(1) };
        owner_wrote(at, 1);
        assert_eq!(check_with(&mut c, &ranges), 0);
        assert_eq!(check_with(&mut c, &ranges), 0);
        // Untold: a write the owner keeps to itself, in the third page.
        let (taken, _) = writes(at, at + len, false).expect("owned memory is answered from the journal");
        // SAFETY: our allocation.
        unsafe { ((at + 2 * PAGE + 8) as *mut u8).write_volatile(2) };
        // (Found now, judged at the next.)
        assert_eq!(check_with(&mut c, &ranges), 0);
        assert_eq!(check_with(&mut c, &ranges), 1);
        let (_, notes) = writes(at, at + len, false).expect("answered");
        assert!(notes.iter().any(|&(page, write)| page == at / PAGE + 2 && write > taken), "{notes:?}");
        // Told late: noted after the check that found it.
        // SAFETY: our allocation.
        unsafe { ((at + PAGE) as *mut u8).write_volatile(3) };
        assert_eq!(check_with(&mut c, &ranges), 0);
        {
            let mut j = journal_mut();
            let now = next_asking();
            j.notes.note(at / PAGE + 1, WHOLE, now);
        }
        assert_eq!(check_with(&mut c, &ranges), 0);
        disown(at);
        // SAFETY: ours, released whole.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The kernel names a page written whose first touch is a read (a page
    /// of zeros given): the check counts it apart, not untold, and notes
    /// nothing. Zeros written untold over a page that held other are untold.
    #[test]
    fn a_read_of_untouched_memory_is_no_untold_write() {
        let len = 4 * PAGE;
        let at = watched(len);
        assert!(own_always(at, len));
        let ranges = [(at / PAGE, (at + len) / PAGE)];
        let mut c = Check::new();
        assert_eq!(check_with(&mut c, &ranges), 0);
        // A read of a page never touched: the kernel finds it written.
        // SAFETY: our allocation.
        let read = unsafe { ((at + PAGE + 3 * KERNEL_PAGE) as *const u8).read_volatile() };
        assert_eq!(read, 0);
        let reads = READ_ALL.load(Relaxed);
        let (taken, _) = writes(at, at + len, false).expect("owned memory is answered from the journal");
        assert_eq!(check_with(&mut c, &ranges), 0);
        assert_eq!(check_with(&mut c, &ranges), 0);
        assert!(READ_ALL.load(Relaxed) > reads, "the read was counted apart");
        let (_, notes) = writes(at, at + len, false).expect("answered");
        assert!(!notes.iter().any(|&(page, write)| page == at / PAGE + 1 && write > taken), "{notes:?}");
        // Told written with other than zeros, then zeros written untold: untold.
        // SAFETY: our allocation.
        unsafe { ((at + 3 * PAGE) as *mut u8).write_volatile(5) };
        owner_wrote(at + 3 * PAGE, 1);
        assert_eq!(check_with(&mut c, &ranges), 0);
        assert_eq!(check_with(&mut c, &ranges), 0);
        // SAFETY: our allocation.
        unsafe { ((at + 3 * PAGE) as *mut u8).write_volatile(0) };
        assert_eq!(check_with(&mut c, &ranges), 0);
        assert_eq!(check_with(&mut c, &ranges), 1);
        // Other than zeros written untold over a page never touched: untold.
        // SAFETY: our allocation.
        unsafe { ((at + 2 * PAGE + 7 * KERNEL_PAGE) as *mut u8).write_volatile(9) };
        assert_eq!(check_with(&mut c, &ranges), 0);
        assert_eq!(check_with(&mut c, &ranges), 1);
        disown(at);
        // SAFETY: ours, released whole.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
