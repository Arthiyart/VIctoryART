//! Offline microbenchmark of the refreshes' bookkeeping (ignored; run with
//! `cargo test --release -p victory-gpu shadow_bench -- --ignored --nocapture`).
//!
//! The shape of a walking frame's refreshes in front: some 8,000 spans over
//! some 1,000 copies of write-watched title memory, one in eight of the
//! copies written each frame. Per frame: the copies written, the
//! submission's standing asking, each span sifted (stamp, then the journal)
//! and the rest refreshed, the asking let go. Prints the time of each part
//! per frame and of the refreshes the share that is moving bytes.

use super::{PAGE, Shadow};
use std::sync::Arc;
use std::time::Instant;

/// Frames.
const FRAMES: usize = 40;

/// A number from the environment (`name`), or `or`.
fn knob(name: &str, or: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or)
}
/// One copy in this many written per frame (`BENCH_WRITTEN_EVERY`).
const WRITTEN_EVERY: usize = 8;

fn watched(len: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    // SAFETY: a fresh allocation of our own, kept.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
    assert_ne!(at, 0);
    // SAFETY: the allocation.
    unsafe { std::ptr::write_bytes(at as *mut u8, 1, len) };
    at
}

/// View memory of a section of our own, noted as the runtime notes the
/// title's (guarded, not write-watched), the fault handler installed.
fn view(len: usize) -> usize {
    use windows_sys::Win32::System::Memory as mem;
    crate::watch::install();
    // SAFETY: plain allocations of our own, kept.
    unsafe {
        let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
        let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
        assert_ne!(at, 0);
        crate::inplace::title_memory_section(section as usize, len as u64, true);
        crate::title_memory_remapped(at, len);
        crate::inplace::title_memory_view(at, len, section as usize, 0);
        std::ptr::write_bytes(at as *mut u8, 1, len);
        at
    }
}

#[test]
#[ignore]
#[allow(non_snake_case)]
fn shadow_bench() {
    let _stamps = crate::watch::ForcedStamps::new();
    // Copies, spans per copy, pages (64 KiB) per copy.
    let (COPIES, SPANS, COPY_PAGES) = (knob("BENCH_COPIES", 1000), knob("BENCH_SPANS", 8), knob("BENCH_COPY_PAGES", 2));
    // One copy in `every` written per frame; with `touch` a byte of each of
    // its blocks, else all of it.
    let (every, touch) = (knob("BENCH_WRITTEN_EVERY", WRITTEN_EVERY), knob("BENCH_TOUCH", 0) != 0);
    let copy_len = COPY_PAGES * PAGE;
    let title = if knob("BENCH_VIEW", 0) != 0 { view(COPIES * copy_len) } else { watched(COPIES * copy_len) };
    let copies: Vec<Arc<Shadow>> = (0..COPIES)
        .map(|i| {
            let data = Box::leak(vec![0u8; copy_len].into_boxed_slice()).as_mut_ptr();
            Shadow::unbacked((title + i * copy_len) as u64, data, copy_len as u64, false)
        })
        .collect();
    let span_len = copy_len / SPANS;
    let spans: Vec<(Arc<Shadow>, usize, usize)> = copies
        .iter()
        .enumerate()
        .flat_map(|(i, c)| (0..SPANS).map(move |s| (c.clone(), title + i * copy_len + s * span_len, title + i * copy_len + (s + 1) * span_len)))
        .collect();
    let ranges: Vec<(usize, usize)> = spans.iter().map(|s| (s.1, s.2)).collect();
    let (mut t_write, mut t_ask, mut t_fresh, mut t_nothing, mut t_update, mut t_done) = (0u128, 0u128, 0u128, 0u128, 0u128, 0u128);
    let (mut n_fresh, mut n_nothing, mut n_update, mut bytes) = (0usize, 0usize, 0usize, 0usize);
    let measured = FRAMES / 2;
    let (mut calls, mut protect_ns) = (0usize, 0u64);
    for frame in 0..FRAMES {
        let count = frame >= FRAMES - measured;
        let t = Instant::now();
        for (i, _) in copies.iter().enumerate().filter(|(i, _)| (i + frame) % every == 0) {
            if touch {
                // A byte in one 4 KiB part of each block (a fine fault each).
                for block in 0..COPY_PAGES {
                    // SAFETY: inside the allocation.
                    unsafe { ((title + i * copy_len + block * PAGE + (frame % 16) * 4096) as *mut u8).write_volatile(frame as u8) };
                }
                continue;
            }
            // SAFETY: inside the allocation.
            unsafe { std::ptr::write_bytes((title + i * copy_len) as *mut u8, frame as u8, copy_len) };
        }
        let a = t.elapsed().as_nanos();
        let p = crate::host::clock::PROTECTED_IN_TEST.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
        let t = Instant::now();
        crate::watch::ask_once(&ranges);
        // (As a submission guards the view memory it refreshes, in one go.)
        crate::watch::guard_ahead(&ranges);
        let standing = crate::watch::standing();
        let b = t.elapsed().as_nanos();
        let (mut f, mut nn, mut u) = (0u128, 0u128, 0u128);
        let (mut cf, mut cn, mut cu, mut by) = (0, 0, 0, 0);
        for (shadow, from, to) in &spans {
            let t = Instant::now();
            if shadow.fresh(*from, *to - *from, &standing) {
                f += t.elapsed().as_nanos();
                cf += 1;
                continue;
            }
            f += t.elapsed().as_nanos();
            let t = Instant::now();
            if shadow.nothing_new(*from, *to - *from) {
                nn += t.elapsed().as_nanos();
                cn += 1;
                continue;
            }
            nn += t.elapsed().as_nanos();
            let t = Instant::now();
            by += shadow.update(*from, *to - *from);
            u += t.elapsed().as_nanos();
            cu += 1;
        }
        let t = Instant::now();
        crate::watch::ask_once_done();
        let d = t.elapsed().as_nanos();
        if count {
            let q = crate::host::clock::PROTECTED_IN_TEST.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
            calls += (q[0] - p[0]) as usize;
            protect_ns += q[1] - p[1];
            t_write += a;
            t_ask += b;
            t_fresh += f;
            t_nothing += nn;
            t_update += u;
            t_done += d;
            n_fresh += cf;
            n_nothing += cn;
            n_update += cu;
            bytes += by;
        }
    }
    // The bytes moved alone, as a plain copy would.
    let mut from = vec![3u8; bytes / measured];
    let mut to = vec![0u8; bytes / measured];
    let t = Instant::now();
    for i in 0..measured {
        from[0] = i as u8;
        to.copy_from_slice(&from);
    }
    let t_copy = t.elapsed().as_nanos();
    std::hint::black_box(&to);
    let m = |ns: u128| ns as f64 / 1e6 / measured as f64;
    let n = |c: usize| c as f64 / measured as f64;
    println!(
        "shadow_bench per frame: protection changes on this thread {:.1} ({:.2} ms); titles written {:.2} ms; asking {:.2} ms; stamps {:.2} ms ({:.0} fresh); journal {:.2} ms ({:.0} nothing new); \
         refreshes {:.2} ms ({:.0}, {:.1} MB; a plain copy of the bytes {:.2} ms); asking let go {:.3} ms",
        n(calls),
        m(protect_ns as u128),
        m(t_write),
        m(t_ask),
        m(t_fresh),
        n(n_fresh),
        m(t_nothing),
        n(n_nothing),
        m(t_update),
        n(n_update),
        bytes as f64 / measured as f64 / 1e6,
        m(t_copy),
        m(t_done),
    );
}

/// The cost of making blocks read-only again ([`crate::watch`]'s fine
/// closes): two blocks each open in one 4 KiB page, `gap` read-only blocks
/// between them, closed by a call each or by one call over all of it; six
/// threads of the process busy meanwhile (the processors told to forget the
/// old protection are the process's; `BENCH_BUSY` sets how many).
#[test]
#[ignore]
fn protect_bench() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    const BLOCK: usize = PAGE;
    const KPAGE: usize = 4096;
    const BLOCKS: usize = 1024;
    let at = view(BLOCKS * BLOCK);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let busy: Vec<_> = (0..knob("BENCH_BUSY", 6))
        .map(|_| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut v = vec![0u64; 1 << 16];
                let mut i = 0usize;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    v[i & 0xffff] = v[i & 0xffff].wrapping_add(1);
                    i = i.wrapping_add(4099);
                }
                std::hint::black_box(&v);
            })
        })
        .collect();
    let protect = |from: usize, len: usize, how: u32| {
        let mut old = 0;
        // SAFETY: our own view.
        assert_ne!(unsafe { VirtualProtect(from as *const _, len, how, &mut old) }, 0);
    };
    protect(at, BLOCKS * BLOCK, PAGE_READONLY);
    const ROUNDS: usize = 200;
    let mut line = String::new();
    for gap in [0usize, 1, 2, 4, 8, 16, 64, 256] {
        let (mut apart, mut one) = (0u128, 0u128);
        for r in 0..ROUNDS {
            let a = (r * (gap + 2)) % (BLOCKS - gap - 2);
            let b = a + gap + 1;
            for (k, sum) in [(0, &mut apart), (1, &mut one)] {
                protect(at + a * BLOCK + 3 * KPAGE, KPAGE, PAGE_READWRITE);
                protect(at + b * BLOCK + 7 * KPAGE, KPAGE, PAGE_READWRITE);
                // SAFETY: just made writable.
                unsafe {
                    ((at + a * BLOCK + 3 * KPAGE) as *mut u8).write_volatile(1);
                    ((at + b * BLOCK + 7 * KPAGE) as *mut u8).write_volatile(1);
                }
                let t = Instant::now();
                if k == 0 {
                    protect(at + a * BLOCK, BLOCK, PAGE_READONLY);
                    protect(at + b * BLOCK, BLOCK, PAGE_READONLY);
                } else {
                    protect(at + a * BLOCK, (gap + 2) * BLOCK, PAGE_READONLY);
                }
                *sum += t.elapsed().as_nanos();
            }
        }
        line += &format!(
            "gap {gap}: a call each {:.1} us, one call {:.1} us; ",
            apart as f64 / 1e3 / ROUNDS as f64,
            one as f64 / 1e3 / ROUNDS as f64
        );
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    busy.into_iter().for_each(|t| t.join().unwrap());
    println!("protect_bench ({} busy threads; two blocks open in a page each): {line}", knob("BENCH_BUSY", 6));
}

/// Bench region of [`keep_bench`]'s own fault handler: `(start, end)`.
static KEEP_BENCH_AT: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

/// [`keep_bench`]'s fault handler: a write to its region opens the 4 KiB
/// written, as a fine fault does ([`crate::watch`]), and goes on.
unsafe extern "system" fn keep_bench_fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    // SAFETY: the pointers Windows hands a vectored handler.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return 0;
    }
    let at = record.ExceptionInformation[1];
    if at < KEEP_BENCH_AT[0].load(Relaxed) || at >= KEEP_BENCH_AT[1].load(Relaxed) {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    let mut old = 0;
    // SAFETY: a page of the bench's own region.
    unsafe { VirtualProtect((at & !4095) as *const _, 4096, PAGE_READWRITE, &mut old) };
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

/// What a block the title writes in the same 4 KiB every frame costs us
/// guarded ([`crate::watch`]'s fine guards: made read-only whole at each
/// asking, then a write fault opens the part again) against kept open in
/// that part and told written at each asking (`VICTORY_GUARD_KEEP`: the part
/// compared and copied by the refresh instead). Also what a protection change
/// costs by run length and by threads of the process busy (their processors
/// are told to forget the old protection), and with other threads changing
/// protections at the same time (the kernel's address-space lock).
/// `cargo test --release -p victory-gpu keep_bench -- --ignored --nocapture`.
#[test]
#[ignore]
fn keep_bench() {
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualProtect};
    const BLOCK: usize = 64 * 1024;
    const KPAGE: usize = 4096;
    const BLOCKS: usize = 1024;
    const ROUNDS: usize = 400;
    // A plain allocation (not the runtime's views: the crate's handler leaves it).
    // SAFETY: a fresh allocation of our own, kept.
    let at = unsafe { VirtualAlloc(std::ptr::null(), BLOCKS * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(at, 0);
    // SAFETY: the allocation.
    unsafe { std::ptr::write_bytes(at as *mut u8, 1, BLOCKS * BLOCK) };
    KEEP_BENCH_AT[0].store(at, Relaxed);
    KEEP_BENCH_AT[1].store(at + BLOCKS * BLOCK, Relaxed);
    // SAFETY: a handler of ours, first in line; never removed (the test ends).
    assert!(!unsafe { AddVectoredExceptionHandler(1, Some(keep_bench_fault)) }.is_null());
    let protect = |from: usize, len: usize, how: u32| {
        let mut old = 0;
        // SAFETY: our own allocation.
        assert_ne!(unsafe { VirtualProtect(from as *const _, len, how, &mut old) }, 0);
    };
    let us = |ns: u128, n: usize| ns as f64 / 1e3 / n as f64;
    // Busy threads touching their own memory, and `changers` threads changing
    // the protection of memory of their own in a loop.
    let with_busy = |busy: usize, changers: usize, f: &mut dyn FnMut()| {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut threads = Vec::new();
        for k in 0..busy + changers {
            let stop = stop.clone();
            threads.push(std::thread::spawn(move || {
                if k < busy {
                    let mut v = vec![0u64; 1 << 16];
                    let mut i = 0usize;
                    while !stop.load(Relaxed) {
                        v[i & 0xffff] = v[i & 0xffff].wrapping_add(1);
                        i = i.wrapping_add(4099);
                    }
                    std::hint::black_box(&v);
                } else {
                    // SAFETY: a fresh allocation of this thread's own.
                    let mine = unsafe { VirtualAlloc(std::ptr::null(), 16 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
                    let mut flip = false;
                    while !stop.load(Relaxed) {
                        let mut old = 0;
                        // SAFETY: its own allocation.
                        unsafe { VirtualProtect(mine as *const _, BLOCK, if flip { PAGE_READWRITE } else { PAGE_READONLY }, &mut old) };
                        flip = !flip;
                    }
                }
            }));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        f();
        stop.store(true, Relaxed);
        threads.into_iter().for_each(|t| t.join().unwrap());
    };
    let mut shadow = vec![0u8; KPAGE];
    for (busy, changers) in [(0usize, 0usize), (6, 0), (20, 0), (6, 2)] {
        let mut line = String::new();
        with_busy(busy, changers, &mut || {
            // The guarded cycle of one block a frame, one part written.
            protect(at, BLOCKS * BLOCK, PAGE_READONLY);
            let (mut close, mut fault) = (0u128, 0u128);
            for r in 0..ROUNDS {
                let b = at + (r % BLOCKS) * BLOCK;
                let t = Instant::now();
                // SAFETY: our allocation; read-only: faults, opened by the handler.
                unsafe { ((b + 5 * KPAGE) as *mut u8).write_volatile(r as u8) };
                fault += t.elapsed().as_nanos();
                let t = Instant::now();
                protect(b, BLOCK, PAGE_READONLY);
                close += t.elapsed().as_nanos();
            }
            // Kept open: the part compared and copied at each asking.
            protect(at, BLOCKS * BLOCK, PAGE_READWRITE);
            let mut take = 0u128;
            for r in 0..ROUNDS {
                let b = at + (r % BLOCKS) * BLOCK + 5 * KPAGE;
                // SAFETY: our allocation, writable.
                unsafe { ((b + (r % KPAGE)) as *mut u8).write_volatile(r as u8) };
                let t = Instant::now();
                // SAFETY: a 4 KiB part of our allocation.
                let part = unsafe { std::slice::from_raw_parts(b as *const u8, KPAGE) };
                if part != &shadow[..] {
                    shadow.copy_from_slice(part);
                }
                take += t.elapsed().as_nanos();
            }
            std::hint::black_box(&shadow);
            line += &format!(
                "guarded: fault {:.1} us + close {:.1} us; kept: compare+copy 4 KiB {:.2} us; ",
                us(fault, ROUNDS),
                us(close, ROUNDS),
                us(take, ROUNDS)
            );
            // A change by run length (all writable -> read-only).
            for run in [1usize, 2, 4, 16, 64] {
                protect(at, BLOCKS * BLOCK, PAGE_READWRITE);
                let n = ROUNDS.min(BLOCKS / run);
                let t = Instant::now();
                for r in 0..n {
                    protect(at + r * run * BLOCK, run * BLOCK, PAGE_READONLY);
                }
                line += &format!("run {run}: {:.1} us; ", us(t.elapsed().as_nanos(), n));
            }
            // Many single-block changes (as a frame's ~275) vs one per run of 16.
            protect(at, BLOCKS * BLOCK, PAGE_READWRITE);
            let t = Instant::now();
            for r in 0..256 {
                protect(at + r * 2 * BLOCK, BLOCK, PAGE_READONLY);
            }
            line += &format!("256 scattered changes {:.2} ms", t.elapsed().as_nanos() as f64 / 1e6);
        });
        println!("keep_bench ({busy} busy threads, {changers} changing protections): {line}");
    }
}
