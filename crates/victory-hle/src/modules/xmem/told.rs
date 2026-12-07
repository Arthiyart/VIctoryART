//! What the title is told it uses (`XMemGetWorkingSetStatistics`'s
//! `title_used`), by `VICTORY_TITLE_MEMORY=<mode>`:
//!
//! - `process` (or unset, the default, as before): all the process has
//!   committed. That is mostly the layer's (host copies of title buffers,
//!   lists, translated shaders, the driver's copies of the card's memory):
//!   27 GB in run 60's gameplay against a limit of 13.5 GB. A console never
//!   tells a title it is past its limit; a title that budgets its streaming
//!   from these two figures believes it is ever further over, and can drop
//!   what it keeps or refuse to stream in (fits the long-play slowdown and
//!   the late failures).
//! - `title`: the title's own memory, as a console counts it: what it
//!   committed of its `XMemVirtualAlloc` reservations (not placeholders: the
//!   pages mapped there are its physical pages), its `XMemAllocDefault`
//!   blocks, its physical pages, and its graphics heap made private memory
//!   (`VICTORY_HEAP_TWIN`), held to its limit (a console's never passes it;
//!   the alias pool's pages count once per page though mapped twice, so
//!   without the hold it could). The most faithful to the console.
//!   From gamingwithhomie/larp de9b9cd86e (smacket, `LARP_TITLE_MEMORY=title`).
//!   Changed from there: walked again at most every 500 ms (larp: 250); the
//!   figure is held to the limit; the title's `VirtualFree` was ours already
//!   (`title_virtual_free`), so no hook is added; the private graphics heap
//!   counts.
//!   shortcut: memory the title gets from the host directly (its imports of
//!   `VirtualAlloc` and the heap functions) is not in it, so the figure is
//!   low by that much; `cap` is the answer that does not depend on it.
//! - `cap`: the process's commit, held to 85 % of the limit.
//!   From Voidopcode/Vilocity 38f33ead87 (Voidopcode, `native/`,
//!   `VILOCITY_TITLE_USED_CAP`, on by default there).
//!
//! Another value is taken as `process`, with a warning.
//!
//! What shows it: the line `title memory told (VICTORY_TITLE_MEMORY)`, once a
//! minute while the title asks: the mode, the askings since the last line,
//! the limit, what it was told, its own figure (`title` mode), the process's
//! commit, and the physical pages and default-allocator blocks it holds.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION};

/// What the title is told it uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Process,
    Title,
    Cap,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Process => "process",
            Mode::Title => "title",
            Mode::Cap => "cap",
        }
    }
}

/// What a value of `VICTORY_TITLE_MEMORY` asks; `None` for a value that is
/// none of the modes.
pub(crate) fn mode_of(value: Option<&str>) -> Option<Mode> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "process" | "0") => Some(Mode::Process),
        Some("title") => Some(Mode::Title),
        Some("cap" | "85") => Some(Mode::Cap),
        Some(_) => None,
    }
}

/// `VICTORY_TITLE_MEMORY`, read once.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("VICTORY_TITLE_MEMORY").ok();
        let mode = mode_of(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = ?value, "VICTORY_TITLE_MEMORY is none of process, title, cap: taken as process");
            Mode::Process
        });
        tracing::info!(mode = mode.name(), "what the title is told it uses (VICTORY_TITLE_MEMORY=process|title|cap)");
        mode
    })
}

/// Whether the title's reservations are recorded and their releases watched:
/// only when it is told its own memory, so the default path takes no lock.
/// Always in this crate's tests.
pub(crate) fn tracking() -> bool {
    cfg!(test) || mode() == Mode::Title
}

/// A reservation of the title's: its size, and a number of its own, so the
/// one at a base can be told from one made there later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reservation {
    size: usize,
    id: u64,
}

static RESERVATIONS: Mutex<BTreeMap<usize, Reservation>> = Mutex::new(BTreeMap::new());
static NEXT_RESERVATION: AtomicU64 = AtomicU64::new(0);

fn reservations() -> MutexGuard<'static, BTreeMap<usize, Reservation>> {
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of `XMemAllocDefault` blocks not freed yet (not the 32-bit ones,
/// which are reservations).
pub(crate) static HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Bytes of physical pages allocated and not freed yet.
pub(crate) static PHYSICAL_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Whether an `XMemVirtualAlloc` of `kind` (as made on the host) is a new
/// reservation to record: not a placeholder, not a commit inside one.
pub(crate) fn records(kind: u32) -> bool {
    kind & MEM_RESERVE != 0 && kind & MEM_RESERVE_PLACEHOLDER == 0
}

/// Records a reservation of the title's at `base` (with [`tracking`]).
pub(crate) fn reserved(base: usize, size: usize, kind: u32) {
    if tracking() && records(kind) {
        let id = NEXT_RESERVATION.fetch_add(1, Ordering::Relaxed);
        reservations().insert(base, Reservation { size, id });
    }
}

/// Releases the reservation at `base` with `free`, and if it was released
/// forgets it (only the entry read before: one recorded at the same base by
/// another thread meanwhile stays). Without [`tracking`], `free` alone.
pub(crate) fn release(base: usize, free: impl FnOnce() -> bool) -> bool {
    if !tracking() {
        return free();
    }
    let before = reservations().get(&base).copied();
    let freed = free();
    if freed && let Some(entry) = before {
        let mut map = reservations();
        if map.get(&base) == Some(&entry) {
            map.remove(&base);
        }
    }
    freed
}

/// The committed private bytes of `reservations` (base, size); a
/// reservation found released (a region of its span free, or of another
/// allocation) is dropped and counts nothing. `None` when a query failed
/// partway: a partial total would under-count; the reservation stays.
fn committed_private_with(
    reservations: &mut BTreeMap<usize, usize>,
    mut query: impl FnMut(usize) -> Option<MEMORY_BASIC_INFORMATION>,
) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_PRIVATE};
    let mut total = 0;
    let mut complete = true;
    reservations.retain(|&base, &mut size| {
        let end = base.saturating_add(size);
        let mut at = base;
        let mut committed = 0;
        while at < end {
            let Some(info) = query(at).filter(|info| info.RegionSize != 0) else {
                complete = false;
                break;
            };
            if info.State == MEM_FREE || info.AllocationBase as usize != base {
                return false;
            }
            let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
            if info.State == MEM_COMMIT && info.Type == MEM_PRIVATE {
                committed += next - at;
            }
            at = next;
        }
        total += committed;
        true
    });
    complete.then_some(total)
}

/// [`committed_private_with`] asking the host.
fn committed_private(reservations: &mut BTreeMap<usize, usize>) -> Option<usize> {
    committed_private_with(reservations, |at| {
        use windows_sys::Win32::System::Memory::VirtualQuery;
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries our own address space into `info`.
        let known = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
        known.then_some(info)
    })
}

/// How often the reservations are walked again (the title asks often).
const WALK_EVERY: Duration = Duration::from_millis(500);

/// The committed private bytes of the title's reservations, walked again at
/// most every [`WALK_EVERY`]; a walk that is not complete keeps the last
/// figure. `None` before there is one.
fn reservations_committed() -> Option<usize> {
    static LAST: Mutex<Option<(Instant, usize)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, used)) = *last
        && at.elapsed() < WALK_EVERY
    {
        return Some(used);
    }
    // A copy is walked: recording a reservation never waits for the walk.
    let recorded: Vec<(usize, Reservation)> = reservations().iter().map(|(&b, &r)| (b, r)).collect();
    let mut walked: BTreeMap<usize, usize> = recorded.iter().map(|&(b, r)| (b, r.size)).collect();
    let private = committed_private(&mut walked);
    if walked.len() < recorded.len() {
        let mut live = reservations();
        for (base, entry) in &recorded {
            if !walked.contains_key(base) && live.get(base) == Some(entry) {
                live.remove(base);
            }
        }
    }
    let Some(private) = private else {
        return last.map(|(_, used)| used);
    };
    *last = Some((Instant::now(), private));
    Some(private)
}

/// The title's own memory in use (see the module's comment); `private_heap`
/// is the size of its graphics heap made private memory (0 if not).
fn title_own(private_heap: usize) -> Option<usize> {
    let reserved = reservations_committed()?;
    Some(reserved + HEAP_BYTES.load(Ordering::Relaxed) + PHYSICAL_BYTES.load(Ordering::Relaxed) + private_heap)
}

/// What the title is told it uses in `mode`, of `limit`, with the process's
/// commit `process` and its own figure `own` (`title` mode; `None` if not
/// known: then the process's, held to the limit).
pub(crate) fn told_in(mode: Mode, process: usize, limit: usize, own: Option<usize>) -> usize {
    match mode {
        Mode::Process => process,
        Mode::Title => own.unwrap_or(process).min(limit),
        Mode::Cap => process.min(limit / 100 * 85),
    }
}

/// What the title is told it uses now, and its own figure if counted.
pub(crate) fn told(process: usize, limit: usize, private_heap: usize) -> (usize, Option<usize>) {
    let mode = mode();
    let own = (mode == Mode::Title).then(|| title_own(private_heap)).flatten();
    (told_in(mode, process, limit, own), own)
}

/// The line once a minute: what the title was told at this asking.
pub(crate) fn say(which: u32, limit: usize, told: usize, own: Option<usize>, process: usize) {
    static START: OnceLock<Instant> = OnceLock::new();
    static NEXT_S: AtomicU64 = AtomicU64::new(0);
    static ASKED: AtomicU64 = AtomicU64::new(0);
    ASKED.fetch_add(1, Ordering::Relaxed);
    let now = START.get_or_init(Instant::now).elapsed().as_secs();
    let next = NEXT_S.load(Ordering::Relaxed);
    if now < next || NEXT_S.compare_exchange(next, now + 60, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    // (Askings since the last line, this one included.)
    let since = ASKED.swap(0, Ordering::Relaxed);
    let mb = |b: usize| b >> 20;
    tracing::info!(
        mode = mode().name(),
        asked = since,
        which,
        limit_mb = mb(limit),
        told_mb = mb(told),
        title_mb = ?own.map(mb),
        process_mb = mb(process),
        physical_mb = mb(PHYSICAL_BYTES.load(Ordering::Relaxed)),
        heap_mb = mb(HEAP_BYTES.load(Ordering::Relaxed)),
        "title memory told (VICTORY_TITLE_MEMORY), once a minute"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_PRIVATE, MEM_RELEASE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    const MIB: usize = 1 << 20;

    #[test]
    fn the_switch_names_three_modes() {
        assert_eq!(mode_of(None), Some(Mode::Process));
        assert_eq!(mode_of(Some("process")), Some(Mode::Process));
        assert_eq!(mode_of(Some(" Title ")), Some(Mode::Title));
        assert_eq!(mode_of(Some("cap")), Some(Mode::Cap));
        assert_eq!(mode_of(Some("titel")), None);
    }

    /// `process` as before; `title` its own, held to the limit (the
    /// process's, held, before there is a figure); `cap` 85 % at most.
    #[test]
    fn what_each_mode_tells() {
        let limit = 13_500 * MIB;
        let process = 27_000 * MIB;
        assert_eq!(told_in(Mode::Process, process, limit, Some(5 * MIB)), process);
        assert_eq!(told_in(Mode::Title, process, limit, Some(9_000 * MIB)), 9_000 * MIB);
        assert_eq!(told_in(Mode::Title, process, limit, Some(14_000 * MIB)), limit);
        assert_eq!(told_in(Mode::Title, process, limit, None), limit);
        assert_eq!(told_in(Mode::Cap, process, limit, None), limit / 100 * 85);
        assert_eq!(told_in(Mode::Cap, 4_000 * MIB, limit, None), 4_000 * MIB);
    }

    /// A query that fails partway gives no total, and the reservation stays.
    #[test]
    fn a_failed_query_gives_no_total() {
        const BASE: usize = 0x10_0000_0000;
        let region = |at: usize, size: usize| MEMORY_BASIC_INFORMATION {
            BaseAddress: at as *mut c_void,
            AllocationBase: BASE as *mut c_void,
            RegionSize: size,
            State: MEM_COMMIT,
            Type: MEM_PRIVATE,
            ..Default::default()
        };
        let mut r = BTreeMap::from([(BASE, 4 * MIB)]);
        assert_eq!(committed_private_with(&mut r, |at| (at == BASE).then(|| region(at, MIB))), None);
        assert!(r.contains_key(&BASE));
        assert_eq!(committed_private_with(&mut r, |at| Some(region(at, MIB))), Some(4 * MIB));
    }

    /// A reservation whose base another, smaller allocation took is dropped:
    /// nothing of another allocation is counted.
    #[test]
    fn a_reused_base_is_forgotten() {
        const BASE: usize = 0x11_0000_0000;
        const SMALL: usize = 64 << 10;
        let mut r = BTreeMap::from([(BASE, 4 * MIB)]);
        let total = committed_private_with(&mut r, |at| {
            Some(MEMORY_BASIC_INFORMATION {
                BaseAddress: at as *mut c_void,
                AllocationBase: (if at < BASE + SMALL { BASE } else { BASE + SMALL }) as *mut c_void,
                RegionSize: SMALL,
                State: MEM_COMMIT,
                Type: MEM_PRIVATE,
                ..Default::default()
            })
        });
        assert_eq!(total, Some(0));
        assert!(r.is_empty());
    }

    /// A real reservation counts what is committed of it, and is forgotten
    /// at its release.
    #[test]
    fn committed_pages_count_until_the_release() {
        const SIZE: usize = 4 * MIB;
        // SAFETY: a fresh reservation of our own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let mut r = BTreeMap::from([(base, SIZE)]);
        assert_eq!(committed_private(&mut r), Some(0));
        for (at, len) in [(base, 64 << 10), (base + 2 * MIB, MIB)] {
            // SAFETY: inside the reservation.
            assert!(!unsafe { VirtualAlloc(at as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        }
        assert_eq!(committed_private(&mut r), Some((64 << 10) + MIB));
        reserved(base, SIZE, MEM_RESERVE);
        assert!(reservations().contains_key(&base));
        // SAFETY: our reservation, released whole.
        assert!(release(base, || unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) } != 0));
        assert!(!reservations().contains_key(&base));
    }

    /// A release forgets only the entry it found; a failed one nothing.
    #[test]
    fn a_release_forgets_only_what_it_released() {
        const SIZE: usize = 4 * MIB;
        let (raced, failed) = (0x7d_0000_0000, 0x7d_2000_0000);
        reserved(raced, SIZE, MEM_RESERVE);
        let first = reservations()[&raced];
        assert!(release(raced, || {
            reserved(raced, SIZE, MEM_RESERVE);
            true
        }));
        assert!(reservations().get(&raced).is_some_and(|r| *r != first), "the new one stays");
        reserved(failed, SIZE, MEM_RESERVE);
        assert!(!release(failed, || false));
        assert!(reservations().contains_key(&failed));
        reservations().retain(|&at, _| at != raced && at != failed);
    }

    #[test]
    fn placeholders_and_commits_are_not_reservations() {
        assert!(records(MEM_RESERVE) && records(MEM_RESERVE | MEM_COMMIT));
        assert!(!records(MEM_COMMIT) && !records(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER));
    }
}
