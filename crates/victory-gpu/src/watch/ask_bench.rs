//! Offline microbenchmark of the write watch's asking beside copies (ignored;
//! run with `cargo test --release -p victory-gpu ask_bench -- --ignored
//! --nocapture --test-threads=1`).
//!
//! The question (`VICTORY_ASK_LEAD`): does a submission's asking, made on the
//! asking thread while the refreshes copy on other threads, slow those copies
//! (the kernel's memory manager serializes; a reset flushes the processors'
//! page caches), or slow itself? And what does an asking cost against the
//! memory it walks and the pages it finds written?
//!
//! - `copy`: `ASK_BENCH_COPIERS` threads (4) copy from write-watched memory
//!   (as title memory is) into plain memory, 64 KiB at a time, alone; then
//!   with one thread asking about other write-watched memory (with reset, as
//!   a submission's asking does) in 24 MiB pieces over and over, a writer
//!   dirtying 256 pages of it a round; then with the asker not resetting.
//! - the same with copies into freshly committed memory (each piece's first
//!   touch a fault), the case where the kernel's lock could be shared.
//! - `ask`: the asking's cost per MiB walked and per page found written,
//!   alone and beside the copies.
//!
//! Measured (3 Dec, i7-14700F, nothing else running): a clean walk 3.4 ns
//! per 4 KiB page (in game: 2.27 ms over ~400 MB, ~22 ns a page), 88 ns more
//! per page found written and reset. An asker running throughout beside 4
//! copying threads: copies -14.9% with 23 pages found per asking, -4.5% with
//! none, -0.6% without the reset (the reset's flushes of the processors'
//! page caches); the askings themselves 2.3x slower (22 -> 50 us) beside the
//! copies; beside 8 copiers with 1.5 pages found per asking (the game's
//! rate): copies -7.3%, askings 2.4x slower (19 -> 46 us). So an asking made
//! beside the refresh copies costs both: the copies a few percent, itself
//! more than double, the page walk sharing the memory bandwidth.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const KPAGE: usize = 4096;
const MIB: usize = 1 << 20;

fn knob(name: &str, or: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or)
}

fn reserve(len: usize, watch: bool) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    // SAFETY: a fresh allocation of our own.
    let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | if watch { MEM_WRITE_WATCH } else { 0 }, PAGE_READWRITE) };
    assert!(!p.is_null(), "VirtualAlloc of {len} bytes");
    // Touched once, so the copies do not fault.
    for off in (0..len).step_by(KPAGE) {
        // SAFETY: inside the allocation.
        unsafe { ((p as usize + off) as *mut u8).write_volatile(1) };
    }
    p as usize
}

fn release(at: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: an allocation of `reserve`.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
}

/// One asking of `[at, at + len)`; (pages found, ns).
fn ask(at: usize, len: usize, reset: bool, buf: &mut Vec<usize>) -> (usize, u64) {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let mut count = len / KPAGE;
    if buf.len() < count {
        buf.resize(count, 0);
    }
    let mut gran = 0;
    let t = Instant::now();
    // SAFETY: the buffer holds `count` entries.
    let r = unsafe { GetWriteWatch(u32::from(reset), at as *const _, len, buf.as_mut_ptr().cast(), &mut count, &mut gran) };
    assert_eq!(r, 0, "GetWriteWatch");
    (count, t.elapsed().as_nanos() as u64)
}

/// What `copiers` threads copied for `dur` (GB/s all together), with `fresh`
/// destinations decommitted and committed again each round.
fn copies(src: usize, dst: usize, len: usize, copiers: usize, dur: Duration, fresh: bool) -> f64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let bytes = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let share = len / copiers;
    let threads: Vec<_> = (0..copiers)
        .map(|t| {
            let (bytes, stop) = (bytes.clone(), stop.clone());
            std::thread::spawn(move || {
                const CHUNK: usize = 64 << 10;
                let (s, d) = (src + t * share, dst + t * share);
                let mut moved = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    if fresh {
                        // SAFETY: this thread's part of `dst`.
                        unsafe {
                            VirtualFree(d as *mut _, share, MEM_DECOMMIT);
                            VirtualAlloc(d as *const _, share, MEM_COMMIT, PAGE_READWRITE);
                        }
                    }
                    let mut off = 0;
                    while off + CHUNK <= share && !stop.load(Ordering::Relaxed) {
                        // SAFETY: inside both allocations, apart.
                        unsafe { std::ptr::copy_nonoverlapping((s + off) as *const u8, (d + off) as *mut u8, CHUNK) };
                        moved += CHUNK as u64;
                        off += CHUNK;
                    }
                }
                bytes.fetch_add(moved, Ordering::Relaxed);
            })
        })
        .collect();
    let t = Instant::now();
    std::thread::sleep(dur);
    stop.store(true, Ordering::Relaxed);
    threads.into_iter().for_each(|t| t.join().unwrap());
    bytes.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64() / 1e9
}

/// An asker over `[at, at + len)` in `piece` pieces with a writer dirtying
/// `dirty` pages a round, until dropped: (askings, ns in them, pages found).
struct Asker(Arc<AtomicBool>, Option<std::thread::JoinHandle<(u64, u64, u64)>>);

impl Asker {
    fn new(at: usize, len: usize, piece: usize, dirty: usize, reset: bool) -> Asker {
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        let t = std::thread::spawn(move || {
            let (mut n, mut ns, mut found) = (0u64, 0u64, 0u64);
            let mut buf = Vec::new();
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            while !s.load(Ordering::Relaxed) {
                for _ in 0..dirty {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let page = (seed as usize) % (len / KPAGE);
                    // SAFETY: inside the allocation.
                    unsafe { ((at + page * KPAGE) as *mut u8).write_volatile(seed as u8) };
                }
                let mut off = 0;
                while off < len {
                    let l = piece.min(len - off);
                    let (f, t) = ask(at + off, l, reset, &mut buf);
                    n += 1;
                    ns += t;
                    found += f as u64;
                    off += l;
                }
            }
            (n, ns, found)
        });
        Asker(stop, Some(t))
    }

    fn end(mut self) -> (u64, u64, u64) {
        self.0.store(true, Ordering::Relaxed);
        self.1.take().unwrap().join().unwrap()
    }
}

#[test]
#[ignore]
fn ask_bench_beside_copies() {
    let copiers = knob("ASK_BENCH_COPIERS", 4);
    let watched = knob("ASK_BENCH_MB", 256) * MIB;
    let piece = knob("ASK_BENCH_PIECE_MB", 24) * MIB;
    let dirty = knob("ASK_BENCH_DIRTY", 256);
    let copy_len = 64 * MIB;
    let dur = Duration::from_millis(knob("ASK_BENCH_MS", 1500) as u64);
    let w = reserve(watched, true);
    let src = reserve(copy_len, true);
    let dst = reserve(copy_len, false);

    // The asking alone: cost per MiB walked, clean and dirty.
    let mut buf = Vec::new();
    ask(w, watched, true, &mut buf);
    let (_, clean) = ask(w, watched, true, &mut buf);
    for off in (0..watched).step_by(KPAGE * 16) {
        // SAFETY: inside the allocation.
        unsafe { ((w + off) as *mut u8).write_volatile(2) };
    }
    let (found, dirty_ns) = ask(w, watched, true, &mut buf);
    println!(
        "ask alone: {} MiB clean {:.3} ms ({:.1} ns/page walked); {} pages found written {:.3} ms ({:.0} ns more per page found)",
        watched / MIB,
        clean as f64 / 1e6,
        clean as f64 / (watched / KPAGE) as f64,
        found,
        dirty_ns as f64 / 1e6,
        (dirty_ns as f64 - clean as f64) / found.max(1) as f64
    );
    let a = Asker::new(w, watched, piece, dirty, true);
    std::thread::sleep(dur);
    let (n, ns, f) = a.end();
    println!("asker alone (reset): {n} askings, {:.1} us each, {:.1} found each", ns as f64 / n as f64 / 1e3, f as f64 / n as f64);

    for fresh in [false, true] {
        let alone = copies(src, dst, copy_len, copiers, dur, fresh);
        let a = Asker::new(w, watched, piece, dirty, true);
        let beside = copies(src, dst, copy_len, copiers, dur, fresh);
        let (n, ns, f) = a.end();
        let a2 = Asker::new(w, watched, piece, dirty, false);
        let beside_nr = copies(src, dst, copy_len, copiers, dur, fresh);
        let (n2, ns2, _) = a2.end();
        println!(
            "copies{} {copiers} threads: alone {alone:.2} GB/s; beside an asker (reset) {beside:.2} GB/s ({:+.1}%), its askings {:.1} us each ({n} askings, {:.1} found each); beside an asker (no reset) {beside_nr:.2} GB/s ({:+.1}%), {:.1} us each",
            if fresh { " into fresh memory" } else { "" },
            (beside / alone - 1.0) * 100.0,
            ns as f64 / n as f64 / 1e3,
            f as f64 / n.max(1) as f64,
            (beside_nr / alone - 1.0) * 100.0,
            ns2 as f64 / n2.max(1) as f64 / 1e3,
        );
    }
    release(w);
    release(src);
    release(dst);
}
