//! Offline microbenchmark of a guarded block's write fault (ignored; run with
//! `cargo test --release -p victory-gpu fault_bench -- --ignored --nocapture
//! --test-threads=1`).
//!
//! What a title's write into a guarded block costs the title's thread, and
//! what the submitting thread's closes cost beside it, with `BENCH_BUSY`
//! other threads of the process busy (a walking frame keeps some 27 busy):
//!
//! - `raw`: a vectored handler of its own, no state of ours: the kernel's
//!   part alone (a guard page's fault, the handler returning at once), a
//!   4 KiB protection change alone, and both (a write to a read-only page,
//!   the handler making the page writable), with 1, 4 and 8 writing threads
//!   at once, and with a closing thread making 64 KiB blocks read-only again
//!   beside them, as the submitting thread does.
//! - `ours`: the guards' own handler (fine faults, renderer port #6) on view
//!   memory, the blocks guarded again by [`super::guard_parts`] on another
//!   thread as a submission does, the handler's time per fault as its counts
//!   ([`super::faults`]) tell it.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

const KPAGE: usize = 4096;
const BLOCK: usize = super::BLOCK;

fn knob(name: &str, or: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or)
}

/// `n` threads of the process kept busy until dropped.
struct Busy(Arc<AtomicBool>, Vec<std::thread::JoinHandle<()>>);

impl Busy {
    fn new(n: usize) -> Busy {
        let stop = Arc::new(AtomicBool::new(false));
        let threads = (0..n)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut v = vec![0u64; 1 << 16];
                    let mut i = 0usize;
                    while !stop.load(Ordering::Relaxed) {
                        v[i & 0xffff] = v[i & 0xffff].wrapping_add(1);
                        i = i.wrapping_add(4099);
                    }
                    std::hint::black_box(&v);
                })
            })
            .collect();
        Busy(stop, threads)
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
        self.1.drain(..).for_each(|t| t.join().unwrap());
    }
}

/// The region `raw`'s handler answers for, and how.
static RAW_AT: AtomicUsize = AtomicUsize::new(0);
static RAW_LEN: AtomicUsize = AtomicUsize::new(0);
/// Nanoseconds spent in `raw`'s handler, and its calls.
static RAW_NS: AtomicU64 = AtomicU64::new(0);
static RAW_CALLS: AtomicU64 = AtomicU64::new(0);

fn raw_install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS, STATUS_GUARD_PAGE_VIOLATION};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    unsafe extern "system" fn on(info: *mut EXCEPTION_POINTERS) -> i32 {
        let t = Instant::now();
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        let base = RAW_AT.load(Ordering::Relaxed);
        if at < base || at >= base + RAW_LEN.load(Ordering::Relaxed) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if r.ExceptionCode == STATUS_GUARD_PAGE_VIOLATION {
            // (The kernel cleared the guard: made again.)
        } else if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS {
            let mut old = 0;
            // SAFETY: a page of the bench's own region.
            unsafe { VirtualProtect((at / KPAGE * KPAGE) as *const _, KPAGE, PAGE_READWRITE, &mut old) };
        } else {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        RAW_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        RAW_CALLS.fetch_add(1, Ordering::Relaxed);
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only answers for the bench's region.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on));
    });
}

fn protect(at: usize, len: usize, how: u32) {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut old = 0;
    // SAFETY: the bench's own memory.
    assert_ne!(unsafe { VirtualProtect(at as *const _, len, how, &mut old) }, 0);
}

/// Microseconds per write of `writers` threads at once, each writing a byte
/// into each of its share of the region's 4 KiB pages (`len` bytes at `at`);
/// with `closer`, another thread makes 64 KiB blocks of `closing` read-only
/// meanwhile, and its microseconds per change are given too.
fn writes(at: usize, len: usize, writers: usize, closing: Option<(usize, usize)>) -> (f64, f64) {
    let pages = len / KPAGE;
    let each = pages / writers;
    let start = Arc::new(std::sync::Barrier::new(writers + 1 + usize::from(closing.is_some())));
    let done = Arc::new(AtomicBool::new(false));
    let closer = closing.map(|(cat, clen)| {
        let (start, done) = (start.clone(), done.clone());
        std::thread::spawn(move || {
            use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
            start.wait();
            let (mut n, mut ns) = (0u64, 0u128);
            let blocks = clen / BLOCK;
            while !done.load(Ordering::Relaxed) {
                let b = (n as usize * 7) % blocks;
                // (Open in a page, written, as a fine fault leaves it.)
                protect(cat + b * BLOCK + 3 * KPAGE, KPAGE, PAGE_READWRITE);
                // SAFETY: just made writable.
                unsafe { ((cat + b * BLOCK + 3 * KPAGE) as *mut u8).write_volatile(1) };
                let t = Instant::now();
                protect(cat + b * BLOCK, BLOCK, PAGE_READONLY);
                ns += t.elapsed().as_nanos();
                n += 1;
            }
            ns as f64 / 1e3 / n.max(1) as f64
        })
    });
    let threads: Vec<_> = (0..writers)
        .map(|w| {
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                let t = Instant::now();
                for p in w * each..(w + 1) * each {
                    // SAFETY: the bench's own region, opened by the handler.
                    unsafe { ((at + p * KPAGE + 8) as *mut u8).write_volatile(1) };
                }
                t.elapsed().as_nanos() as f64 / 1e3 / each as f64
            })
        })
        .collect();
    start.wait();
    let us = threads.into_iter().map(|t| t.join().unwrap()).sum::<f64>() / writers as f64;
    done.store(true, Ordering::Relaxed);
    let closed = closer.map_or(0.0, |c| c.join().unwrap());
    (us, closed)
}

#[test]
#[ignore]
fn fault_bench_raw() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc};
    raw_install();
    const PAGES: usize = 4096;
    let len = PAGES * KPAGE;
    // SAFETY: fresh allocations of our own, kept (a bench).
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    let other = unsafe { VirtualAlloc(std::ptr::null(), 256 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert!(at != 0 && other != 0);
    // SAFETY: the allocations.
    unsafe {
        std::ptr::write_bytes(at as *mut u8, 1, len);
        std::ptr::write_bytes(other as *mut u8, 1, 256 * BLOCK);
    }
    RAW_AT.store(at, Ordering::Relaxed);
    RAW_LEN.store(len, Ordering::Relaxed);
    let handler = |f: &dyn Fn() -> (f64, f64)| {
        RAW_NS.store(0, Ordering::Relaxed);
        RAW_CALLS.store(0, Ordering::Relaxed);
        let r = f();
        let calls = RAW_CALLS.load(Ordering::Relaxed).max(1);
        (r.0, r.1, RAW_NS.load(Ordering::Relaxed) as f64 / 1e3 / calls as f64)
    };
    for busy in [0usize, 6, 12, 20, 26] {
        let _busy = Busy::new(busy);
        std::thread::sleep(std::time::Duration::from_millis(20));
        // The kernel's part alone: a guard page's fault.
        protect(at, len, PAGE_READWRITE | PAGE_GUARD);
        let (guard, _, guard_in) = handler(&|| writes(at, len, 1, None));
        // A 4 KiB protection change alone (read-only to read-write).
        protect(at, len, PAGE_READONLY);
        let t = Instant::now();
        for p in 0..PAGES {
            protect(at + p * KPAGE, KPAGE, PAGE_READWRITE);
        }
        let open = t.elapsed().as_nanos() as f64 / 1e3 / PAGES as f64;
        // 64 KiB made read-only again alone.
        let t = Instant::now();
        for b in 0..len / BLOCK {
            protect(at + b * BLOCK, BLOCK, PAGE_READONLY);
        }
        let close = t.elapsed().as_nanos() as f64 / 1e3 / (len / BLOCK) as f64;
        let mut line = format!(
            "fault_bench_raw {busy:2} busy: guard page fault {guard:.2} us ({guard_in:.2} in the handler); 4 KiB opened {open:.2} us; 64 KiB closed {close:.2} us; write faults opening a page:"
        );
        for writers in [1usize, 4, 8] {
            protect(at, len, PAGE_READONLY);
            let (full, _, full_in) = handler(&|| writes(at, len, writers, None));
            protect(at, len, PAGE_READONLY);
            protect(other, 256 * BLOCK, PAGE_READWRITE);
            let (beside, closed, beside_in) = handler(&|| writes(at, len, writers, Some((other, 256 * BLOCK))));
            line += &format!(
                " {writers} writers {full:.2} us ({full_in:.2} in the handler), with a closer {beside:.2} us ({beside_in:.2}; the closer {closed:.2} us a change);"
            );
        }
        println!("{line}");
    }
    protect(at, len, PAGE_READWRITE);
    RAW_LEN.store(0, Ordering::Relaxed);
}

/// View memory of a section of our own, `len` bytes, noted as the runtime
/// notes the title's, the guards' handler installed.
fn view(len: usize) -> (usize, usize) {
    use windows_sys::Win32::System::Memory as mem;
    super::install();
    // SAFETY: plain allocations of our own, kept (a bench).
    unsafe {
        let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
        let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
        assert_ne!(at, 0);
        crate::inplace::title_memory_view(at, len, section as usize, 0);
        std::ptr::write_bytes(at as *mut u8, 1, len);
        (section as usize, at)
    }
}

/// Another view of `section`'s `len` bytes, noted as the runtime notes the
/// title's.
fn view_again(section: usize, len: usize) -> usize {
    use windows_sys::Win32::System::Memory as mem;
    // SAFETY: a view of the bench's own section, kept (a bench).
    unsafe {
        let at = mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
        assert_ne!(at, 0);
        crate::inplace::title_memory_view(at, len, section, 0);
        at
    }
}

/// Sets this thread's guards as a walking frame has them (fine faults,
/// renderer port #6, no rest, closes over gaps of 2), `guess`
/// ([`super::faults::guess`]).
fn as_walking(guess: bool) {
    super::FINE_IN_TEST.set(Some(true));
    super::PORT_GUARD_IN_TEST.set(true);
    super::REST_IN_TEST.set(std::time::Duration::ZERO);
    super::CLOSE_GAPS_IN_TEST.set(Some(2));
    super::faults::GUESS_IN_TEST.set(Some(guess));
    // (`BENCH_SHARDS=1`: `VICTORY_GUARD_FINE_SHARDS`; `BENCH_PREDICT=<n>`:
    // `VICTORY_GUARD_FINE_PREDICT`.)
    super::FINE_SHARDS_IN_TEST.set(Some(knob("BENCH_SHARDS", 0) == 1));
    super::PREDICT_IN_TEST.set(Some(knob("BENCH_PREDICT", 0) as u8));
}

/// The guards' own handler: `BENCH_WRITERS` threads (4) write `BENCH_PARTS`
/// (2) parts of each block of their share of a 32 MiB view (neighbours;
/// `BENCH_SPREAD=1`, five apart), the same parts round after round
/// (`BENCH_MOVING=1`: others each round); this thread guards it again as a
/// submission does ([`super::guard_parts`], a range at a time) after the
/// writes, then beside them. With `VICTORY_GUARD_FINE_GUESS` off and on.
/// `BENCH_ALIAS=1`: the writers write through another view of the same
/// pages, guarded with the view asked about ([`super::cover`]), never clean.
#[test]
#[ignore]
fn fault_bench_ours() {
    use super::faults;
    const BLOCKS: usize = 512;
    const ROUNDS: usize = 8;
    let len = BLOCKS * BLOCK;
    let (writers, parts) = (knob("BENCH_WRITERS", 4), knob("BENCH_PARTS", 2).clamp(1, 6));
    let moving = knob("BENCH_MOVING", 0) == 1;
    let spread = knob("BENCH_SPREAD", 0) == 1;
    let alias = knob("BENCH_ALIAS", 0) == 1;
    let (section, at) = view(len);
    let write_at = if alias { view_again(section, len) } else { at };
    for busy in [0usize, 12, 20] {
        let _busy = Busy::new(busy);
        for guess in [false, true] {
            as_walking(guess);
            // (Ranges of 8 blocks, as many short ranges a submission guards.)
            let guard_all = || {
                let t = Instant::now();
                let mut told = 0usize;
                for r in 0..BLOCKS / 8 {
                    told += super::guard_parts(at + r * 8 * BLOCK, at + (r + 1) * 8 * BLOCK).map_or(0, |w| w.len());
                }
                (t.elapsed().as_nanos() as f64 / 1e3, told)
            };
            guard_all();
            guard_all();
            for beside in [false, true] {
                faults::CLOCK.iter().for_each(|c| {
                    c.swap(0, Ordering::Relaxed);
                });
                let mut us_writes = 0.0;
                let (mut guard_us, mut guarded) = (0.0, 0usize);
                let mut written = 0usize;
                for round in 0..ROUNDS {
                    let start = Arc::new(std::sync::Barrier::new(writers + 1));
                    let threads: Vec<_> = (0..writers)
                        .map(|w| {
                            let start = start.clone();
                            std::thread::spawn(move || {
                                as_walking(guess);
                                start.wait();
                                let each = BLOCKS / writers;
                                let t = Instant::now();
                                for b in w * each..(w + 1) * each {
                                    for p in 0..parts {
                                        let part = (p * if spread { 5 } else { 1 } + if moving { round } else { 0 }) % 16;
                                        // SAFETY: the bench's view, opened by the handler.
                                        unsafe { ((write_at + b * BLOCK + part * KPAGE + 8) as *mut u8).write_volatile(round as u8) };
                                    }
                                }
                                (t.elapsed().as_nanos() as f64 / 1e3, each * parts)
                            })
                        })
                        .collect();
                    start.wait();
                    if beside {
                        // Guarding while they write.
                        while !threads.iter().all(|t| t.is_finished()) {
                            let (us, n) = guard_all();
                            guard_us += us;
                            guarded += n;
                        }
                    }
                    for t in threads {
                        let (us, n) = t.join().unwrap();
                        us_writes += us;
                        written += n;
                    }
                    let (us, n) = guard_all();
                    guard_us += us;
                    guarded += n;
                }
                let c: Vec<u64> = faults::CLOCK.iter().map(|c| c.load(Ordering::Relaxed)).collect();
                let title = c[faults::TITLE].max(1) as f64;
                let per = |i: usize| c[i] as f64 / 1e3 / title;
                let [predicted, early, later_views, later_noted] = super::predict_counts(1.0);
                println!(
                    "fault_bench_ours {busy:2} busy, {writers} writers, {parts} parts a block, guarding {}, VICTORY_GUARD_FINE_GUESS={}: \
                     a write {:.2} us on the writer ({} faults of {} writes, {} parts guessed), our handler {:.2} us a fault (guards' lock {:.2}, claims {:.2}, \
                     fine faults' lock {:.2}, protection changes {:.2}; longest {:.0} us); guarding {:.2} us a block told ({guarded} told), \
                     the fine faults' lock waited there {:.2} us a block; first {} later {} (in pages with views {later_views}, at parts noted {later_noted}),                      predicted parts {predicted} (VICTORY_GUARD_FINE_PREDICT={}), whole early {early}, shards {}",
                    if beside { "beside the writes" } else { "after them" },
                    u8::from(guess),
                    us_writes / written.max(1) as f64,
                    c[faults::TITLE],
                    written,
                    c[faults::GUESSED],
                    per(faults::TITLE_NS),
                    per(faults::LOCK_NS),
                    per(faults::CLAIM_NS),
                    per(faults::FINE_NS),
                    per(faults::PROTECT_NS),
                    c[faults::MOST_NS] as f64 / 1e3,
                    guard_us / guarded.max(1) as f64,
                    c[faults::OTHER_FINE_NS] as f64 / 1e3 / guarded.max(1) as f64,
                    c[faults::FIRST],
                    c[faults::LATER],
                    super::fine_predict(),
                    u8::from(super::fine_shards()),
                );
            }
        }
    }
}
