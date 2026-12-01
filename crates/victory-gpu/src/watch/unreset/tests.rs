use super::super::{PAGE, writes};
use super::*;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The switch forced on (or off) for a test, and everything hot dropped
/// after.
struct Forced;

impl Forced {
    fn set(on: bool) -> Forced {
        drop_all();
        force(Some(on));
        Forced
    }
}

impl Drop for Forced {
    fn drop(&mut self) {
        force(None);
        drop_all();
    }
}

fn watched(pages: usize) -> usize {
    // SAFETY: a reservation of our own, freed by the caller.
    let at = unsafe { VirtualAlloc(std::ptr::null(), pages * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
    assert!(at != 0 && at.is_multiple_of(PAGE));
    at
}

fn free(at: usize) {
    // SAFETY: a reservation made by `watched`.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
}

/// This asking's number, and that of `page` (64 KiB) in what `writes` says
/// of the range (0 if never written).
fn noted(at: usize, len: usize, page: usize) -> (u64, u64) {
    let (now, written) = writes(at, at + len, false).expect("write-watched");
    (now, written.iter().find(|w| w.0 == page).map_or(0, |w| w.1))
}

/// A page landed in is made hot, then told only when its bytes change: by a
/// landing (kept hot), by the title (back to the kernel's reset, and not
/// made hot again for a while), and not at all when nothing was written.
#[test]
fn a_landed_page_is_told_only_when_its_bytes_change() {
    let _on = Forced::set(true);
    let at = watched(1);
    let page = at / PAGE;
    let p = at as *mut u32;
    // A landing: noted, then written through the title's address.
    super::super::landing(at, 64);
    // SAFETY: our memory, throughout.
    unsafe { p.write_volatile(1) };
    let (_, first) = noted(at, PAGE, page);
    assert!(first > 0, "the landing is told");
    assert!(is_hot(at), "a page landed in is made hot");
    // Nothing written: not told, though the kernel reports it, unreset.
    let (now, again) = noted(at, PAGE, page);
    assert_eq!(again, first, "nothing written, nothing told");
    // Another landing: told, still hot.
    super::super::landing(at, 64);
    unsafe { p.write_volatile(2) };
    let (_, landed) = noted(at, PAGE, page);
    assert!(landed > now, "a landing's change is told");
    assert!(is_hot(at), "kept hot after a landing");
    // The title writes, no landing noted: told, back to the reset.
    unsafe { p.add(100).write_volatile(7) };
    let (now, title) = noted(at, PAGE, page);
    assert!(title > landed, "the title's write is told");
    assert!(!is_hot(at), "a page the title wrote goes back to the reset");
    // Reset now: nothing written, nothing found.
    let (_, after) = noted(at, PAGE, page);
    assert_eq!(after, title);
    // Landed in again: not made hot while banned, and told as before.
    super::super::landing(at, 64);
    unsafe { p.write_volatile(3) };
    let (_, banned) = noted(at, PAGE, page);
    assert!(banned > now);
    assert!(!is_hot(at), "banned for a while");
    free(at);
}

/// A hot page that no landing wrote for a few frames goes back to the reset
/// at the next asking, told once more; after that, reset, nothing is found.
#[test]
fn a_page_no_landing_wrote_lately_goes_back_to_the_reset() {
    let _on = Forced::set(true);
    let at = watched(1);
    let page = at / PAGE;
    super::super::landing(at + 8192, 64);
    // SAFETY: our memory.
    unsafe { ((at + 8192) as *mut u32).write_volatile(5) };
    let (_, first) = noted(at, PAGE, page);
    assert!(first > 0 && is_hot(at + 8192));
    // (Made hot after the kernel reset it: the next landing faults once
    // more, and from then on the page is not reset.)
    super::super::landing(at + 8192, 64);
    unsafe { ((at + 8192) as *mut u32).write_volatile(6) };
    let (now, landed) = noted(at, PAGE, page);
    assert!(landed > first && is_hot(at + 8192));
    for _ in 0..=AGE_FRAMES {
        crate::frame::test_advance();
    }
    let (_, aged) = noted(at, PAGE, page);
    assert!(aged > now, "told once more on going back to the reset");
    assert!(!is_hot(at + 8192));
    let (_, after) = noted(at, PAGE, page);
    assert_eq!(after, aged, "reset: nothing found");
    free(at);
}

/// With the switch off nothing is made hot, and pages made hot before go
/// back to the reset at the frame line.
#[test]
fn off_nothing_is_made_hot() {
    let _off = Forced::set(false);
    let at = watched(1);
    super::super::landing(at, 64);
    // SAFETY: our memory.
    unsafe { (at as *mut u32).write_volatile(9) };
    let _ = noted(at, PAGE, at / PAGE);
    assert!(!is_hot(at));
    free(at);
}

/// Title threads that write pages and ask about them, a thread that lands
/// in half of them as the landing's threads do, a copy refreshed from what
/// the askings tell, and frames moving on (pages going back to the reset and
/// made hot again), all at once: whoever wrote a page before asking is told
/// of that write, and once all stop a last refresh leaves the copy as title
/// memory is.
#[test]
fn no_write_is_lost_with_landed_pages_kept_off_reset() {
    const PAGES: usize = 16;
    const THREADS: usize = 4;
    let _on = Forced::set(true);
    let before = counts();
    let at = watched(PAGES);
    let len = PAGES * PAGE;
    let stop = std::sync::atomic::AtomicBool::new(false);
    // The copy: its bytes and, per 64 KiB, the asking it was taken after.
    let copy = Mutex::new((vec![0u8; len], vec![0u64; PAGES]));
    let refresh = || {
        let mut copy = copy.lock().unwrap();
        let (now, written) = writes(at, at + len, false).expect("write-watched");
        for (page, number) in written {
            let i = page - at / PAGE;
            if number > copy.1[i] {
                // SAFETY: our memory; what racing writers change meanwhile is
                // told by a later asking.
                unsafe { std::ptr::copy_nonoverlapping((page * PAGE) as *const u8, copy.0.as_mut_ptr().add(i * PAGE), PAGE) };
                copy.1[i] = now;
            }
        }
    };
    std::thread::scope(|s| {
        // The landing: every 4 KiB of the first half's pages, again and
        // again, each page left alone for a while now and then (it goes back
        // to the reset, and is made hot again).
        s.spawn(|| {
            let mut n = 1u32;
            while !stop.load(Relaxed) {
                for page in 0..PAGES / 2 {
                    if (n as usize / 64 + page) % 4 == 0 {
                        continue;
                    }
                    let base = at + page * PAGE;
                    super::super::landing(base, PAGE);
                    for part in 0..PARTS {
                        // SAFETY: our memory; the last dword of each 4 KiB.
                        unsafe { ((base + part * KERNEL_PAGE + KERNEL_PAGE - 4) as *mut u32).write_volatile(n) };
                    }
                }
                n = n.wrapping_add(1);
                std::thread::yield_now();
            }
        });
        // Frames move on now and then, and the frame line sweeps.
        s.spawn(|| {
            while !stop.load(Relaxed) {
                std::thread::sleep(std::time::Duration::from_micros(200));
                crate::frame::test_advance();
                sweep();
            }
        });
        // A refresher.
        s.spawn(|| {
            while !stop.load(Relaxed) {
                refresh();
                std::thread::yield_now();
            }
        });
        let writers: Vec<_> = (0..THREADS)
            .map(|t| {
                let refresh = &refresh;
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for round in 1..=20000u64 {
                        // Now and then a page landed in, mostly the others.
                        let page = if next(8) == 0 { next(PAGES / 2) } else { PAGES / 2 + next(PAGES / 2) };
                        let part = next(PARTS);
                        let from = page - next(page.min(4) + 1);
                        let to = page + 1 + next((PAGES - page).min(4));
                        // SAFETY: our memory; each thread its own qword of
                        // the 4 KiB, a value it never wrote there before.
                        unsafe { ((at + page * PAGE + part * KERNEL_PAGE + t * 8) as *mut u64).write_volatile(round) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                        if round % 64 == 0 {
                            refresh();
                        }
                    }
                })
            })
            .collect();
        // (The others stopped whatever the writers did, so that a failed
        // assertion fails the test instead of hanging it.)
        let failed = writers.into_iter().map(|w| w.join().is_err()).fold(false, |a, b| a | b);
        stop.store(true, Relaxed);
        assert!(!failed, "a writer's write was not told");
    });
    refresh();
    let copy = copy.lock().unwrap();
    // SAFETY: our memory, nobody writing it now.
    let title = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    if let Some(i) = (0..len).find(|&i| copy.0[i] != title[i]) {
        panic!("the copy differs at byte {i:#x} (page {}, 4 KiB part {})", i / PAGE, i % PAGE / KERNEL_PAGE);
    }
    let after = counts();
    let d = |what: usize| after[what] - before[what];
    println!(
        "kept {}, unchanged {}, spared {}, title {}, aged {}, promoted {}, swept {}",
        d(c::KEPT),
        d(c::UNCHANGED),
        d(c::SPARED),
        d(c::TITLE),
        d(c::AGED),
        d(c::PROMOTED),
        d(c::SWEPT)
    );
    assert!(d(c::PROMOTED) > 0, "no page was made hot");
    assert!(d(c::KEPT) > 0, "no page was kept off the reset");
    drop(copy);
    free(at);
}

/// What a landing's writes cost with the watch reset at each asking and with
/// the pages kept off it, and what the askings cost. Run alone:
/// `cargo test --release -p victory-gpu --lib landing_writes_cost -- --ignored --nocapture`.
#[test]
#[ignore]
fn landing_writes_cost_with_and_without_the_reset() {
    const PAGES: usize = 64; // 4 MiB: 1,024 pages of 4 KiB
    const FRAMES: usize = 200;
    let at = watched(PAGES);
    let len = PAGES * PAGE;
    for on in [false, true] {
        let _forced = Forced::set(on);
        let (mut land, mut ask) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for frame in 0..FRAMES {
            crate::frame::test_advance();
            let began = std::time::Instant::now();
            for page in 0..PAGES {
                let base = at + page * PAGE;
                super::super::landing(base, PAGE);
                for part in 0..PARTS {
                    // SAFETY: our memory.
                    unsafe { ((base + part * KERNEL_PAGE + 64) as *mut u32).write_volatile(frame as u32 + 1) };
                }
            }
            land += began.elapsed();
            let began = std::time::Instant::now();
            writes(at, at + len, false).expect("write-watched");
            ask += began.elapsed();
        }
        let pages = (FRAMES * PAGES * PARTS) as f64;
        println!(
            "{}: landing {:.3} us a 4 KiB page, asking {:.3} us a 4 KiB page",
            if on { "kept off the reset" } else { "reset at each asking" },
            land.as_secs_f64() * 1e6 / pages,
            ask.as_secs_f64() * 1e6 / pages,
        );
    }
    free(at);
}
