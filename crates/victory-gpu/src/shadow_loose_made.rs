//! Windows of title memory outside buffers (`shadow::LOOSE`) made beside
//! the table's writer lock (`VICTORY_LOOSE_MADE_ASIDE=1`; off by default),
//! and how long that lock is held for writing (with `VICTORY_LOCK_STATS=1`).
//!
//! Why: a window not in the table was made under `LOOSE`'s writer lock: a
//! buffer created in card memory the CPU maps (or a CPU side and a card
//! side), then made resident, and its mapping into the card's address space
//! waited for (`host::mapped`: a copy sent to a queue of ours and its fence
//! waited on, "a tenth of a millisecond to some"). Every thread that looks
//! up any window (the translating threads, for each buffer a draw names
//! outside the title's buffers) stood at the lock that long. Check run t78:
//! 32,283 lookups a frame, 14.7 of them waited, 13.3 ms waited in all
//! (0.9 ms each); 1 s of waits a frame while the world loads.
//!
//! With the switch, the thread that misses claims the window's key under
//! the writer lock, lets the lock go, makes the window, takes the lock again
//! and puts it in. Another thread that asks for the same key meanwhile
//! waits for that window alone (as it waited before); lookups of every
//! other window go on. What is made is exactly what was made before, from
//! the same key; title memory in place (`port::place_for`,
//! `inplace::place_for`) is still opened under the lock, as before, since
//! `shadow::in_place_let_go` takes such windows out under the same lock
//! when the title's memory is about to change its mapping. A window made
//! beside the lock and not wanted after all (its key in the table by then,
//! which a claim makes impossible unless the claim was let go by a panic)
//! is retired unused.
//!
//! Unlike `VICTORY_SHADOW_SHARDED` (lost: flight-wait blowups in t66/t68),
//! nothing about how readers take the lock changes: one `RwLock`, taken as
//! before; only the creation's wait leaves the writer's section.

use std::sync::atomic::{AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};

use super::{Card, Shadow, WINDOW_CARD_BYTES, card_joins, cpu_side, window_card_for, window_mapped_for};

/// `VICTORY_LOOSE_MADE_ASIDE=1`: windows made beside `LOOSE`'s writer lock
/// (off by default; read once).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_LOOSE_MADE_ASIDE");
        if on {
            tracing::info!("windows of title memory made beside the windows' writer lock (VICTORY_LOOSE_MADE_ASIDE=1)");
        }
        on
    })
}

/// Keys of windows being made beside the lock, and the thread's wake-up for
/// those waiting for one.
static MAKING: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static MADE: Condvar = Condvar::new();

/// A key claimed ([`claim`]): let go (and the waiters woken) when dropped.
pub(super) struct Claim((u64, u64));

impl Drop for Claim {
    fn drop(&mut self) {
        let mut making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = making.iter().position(|&k| k == self.0) {
            making.swap_remove(i);
        }
        drop(making);
        MADE.notify_all();
    }
}

/// Under `LOOSE`'s writer lock: `key` claimed for this thread to make, for
/// an ask of `[address, end)`; or the key of a window another thread is
/// making that is this one or holds the whole ask (once it is in, the
/// ask's lookup may well pick it, as it would have under the lock before:
/// no second window over the same bytes made for nothing).
pub(super) fn claim(key: (u64, u64), address: u64, end: u64) -> Result<Claim, (u64, u64)> {
    let mut making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&other) = making.iter().find(|&&k| k == key || (k.0 <= address && k.0.saturating_add(k.1) >= end)) {
        return Err(other);
    }
    making.push(key);
    Ok(Claim(key))
}

/// Waits (without `LOOSE`'s lock) until no thread makes `key` any more.
pub(super) fn wait_for(key: (u64, u64)) {
    let began = std::time::Instant::now();
    let mut making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    while making.contains(&key) {
        making = MADE.wait(making).unwrap_or_else(|e| e.into_inner());
    }
    drop(making);
    STATS[3].fetch_add(1, Relaxed);
    STATS[4].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

/// A new window of title memory `[start, start + len)` that is not title
/// memory in place: in card memory the CPU maps, or a card side and a CPU
/// side, or a CPU side alone; `None` if none can be made. Not in `LOOSE`
/// yet (the caller notes it and puts it in). Made as `shadow::loose` made
/// it under the writer lock before (moved here unchanged).
pub(super) fn make(start: u64, len: u64) -> Option<Arc<Shadow>> {
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        return Some(Arc::new(shadow));
    }
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the CPU's side is made beside it, after it, as in
    // `lookup` (`plain_sides`).
    let on_card = window_card_for(len);
    let Some((staging, plain, data)) = cpu_side(len, on_card.as_ref().is_some_and(|c| c.1)) else {
        // (`window_card_for` counted it.)
        if on_card.is_some() {
            WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
        }
        return None;
    };
    if let Some(staging) = &staging {
        crate::host::name(staging, || format!("title memory {start:#x}+{len:#x}"));
    }
    let (buffer, card) = match (on_card, staging) {
        (Some((on_card, _)), staging) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging,
                plain,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                next: Mutex::default(),
                touched: Default::default(),
                me: Default::default(),
                size: len,
                offset: 0,
            };
            (on_card, Some(card))
        }
        (None, Some(staging)) => (staging, None),
        // (`cpu_side` makes plain memory only beside a card side.)
        (None, None) => return None,
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        card_joins(&shadow);
    }
    Some(shadow)
}

/// Since the last line: windows made; nanoseconds making them; of those,
/// made beside the lock; claims waited for and their nanoseconds; makings
/// that gave nothing; windows made beside the lock and retired unused.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// A window was made in `ns` (`aside`: beside the lock), or not (`None`).
pub(super) fn made(ns: u64, aside: bool, ok: bool) {
    if ok {
        STATS[0].fetch_add(1, Relaxed);
        STATS[1].fetch_add(ns, Relaxed);
        if aside {
            STATS[2].fetch_add(1, Relaxed);
        }
    } else {
        STATS[5].fetch_add(1, Relaxed);
    }
}

/// A window made beside the lock was not wanted after all.
pub(super) fn unwanted(shadow: Arc<Shadow>) {
    STATS[6].fetch_add(1, Relaxed);
    crate::host::retire(shadow);
}

/// The sections that hold `LOOSE` for writing, for the holds' histogram.
#[derive(Clone, Copy)]
pub(super) enum Site {
    /// `shadow::loose`: a window looked for and made under the lock (with
    /// the switch: looked for, or one made beside put in).
    Made = 0,
    /// The sweep's letting go of idle windows (`let_go_idle`).
    Sweep = 1,
    /// Title memory in place taken out (`in_place_let_go`).
    InPlace = 2,
}

const SITES: usize = 3;
const SITE_NAMES: [&str; SITES] = ["lookups that missed", "sweep", "in place let go"];
/// Upper bounds of the histogram's buckets, in nanoseconds (the last is
/// everything longer).
const BUCKETS: [u64; 4] = [10_000, 100_000, 1_000_000, 10_000_000];

/// Per site: holds, nanoseconds held, the longest, then the buckets.
static HOLDS: [[AtomicU64; 3 + BUCKETS.len() + 1]; SITES] = [const { [const { AtomicU64::new(0) }; 3 + BUCKETS.len() + 1] }; SITES];

/// A hold of `LOOSE` for writing being timed (only with the lock stats on).
pub(super) struct Hold(Option<(Site, std::time::Instant)>);

impl Hold {
    /// Right after the writer lock was taken.
    pub(super) fn new(site: Site) -> Hold {
        Hold(crate::lockstat::on().then(|| (site, std::time::Instant::now())))
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        if let Some((site, began)) = self.0.take() {
            hold(site, began.elapsed().as_nanos() as u64);
        }
    }
}

fn hold(site: Site, ns: u64) {
    let h = &HOLDS[site as usize];
    h[0].fetch_add(1, Relaxed);
    h[1].fetch_add(ns, Relaxed);
    h[2].fetch_max(ns, Relaxed);
    let bucket = BUCKETS.iter().position(|&b| ns < b).unwrap_or(BUCKETS.len());
    h[3 + bucket].fetch_add(1, Relaxed);
}

/// The histogram's text for one site's counts, taken: `None` if no hold.
fn site_text(name: &str, c: &[u64], frames: f64) -> Option<String> {
    (c[0] > 0).then(|| {
        format!(
            "{name}: {:.1} holds, {:.0} us, longest {:.0} us [<10us {:.1}, <100us {:.1}, <1ms {:.1}, <10ms {:.1}, more {:.1}]",
            c[0] as f64 / frames,
            c[1] as f64 / 1000.0 / frames,
            c[2] as f64 / 1000.0,
            c[3] as f64 / frames,
            c[4] as f64 / frames,
            c[5] as f64 / frames,
            c[6] as f64 / frames,
            c[7] as f64 / frames
        )
    })
}

/// With the frame line (the switch or the lock stats on): windows made per
/// frame and how long, the waits for one another thread made, and with the
/// lock stats the writer's holds by site.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 || !(on() || crate::lockstat::on()) {
        return;
    }
    let s = STATS.each_ref().map(|n| n.swap(0, Relaxed));
    let holds: Vec<String> = HOLDS
        .iter()
        .zip(SITE_NAMES)
        .filter_map(|(h, name)| {
            let c: Vec<u64> = h.iter().map(|n| n.swap(0, Relaxed)).collect();
            site_text(name, &c, frames)
        })
        .collect();
    if s.iter().all(|&n| n == 0) && holds.is_empty() {
        return;
    }
    tracing::info!(
        "windows of title memory made per frame (VICTORY_LOOSE_MADE_ASIDE={}): {:.2} made, {:.2} ms making them ({:.2} of them beside the writer lock), {:.2} waits for one another thread was making ({:.2} ms), {:.2} makings gave none, {:.2} made beside and retired unused; LOOSE held for writing (VICTORY_LOCK_STATS): {}",
        u8::from(on()),
        s[0] as f64 / frames,
        s[1] as f64 / 1e6 / frames,
        s[2] as f64 / frames,
        s[3] as f64 / frames,
        s[4] as f64 / 1e6 / frames,
        s[5] as f64 / frames,
        s[6] as f64 / frames,
        if holds.is_empty() { "-".to_string() } else { holds.join("; ") }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_claimed_key_is_claimed_once_and_waited_for_until_let_go() {
        let key = (0x7777_0000_0000, 1 << 20);
        let first = claim(key, key.0, key.0 + 16).ok().expect("free");
        assert_eq!(claim(key, key.0, key.0 + 16).err(), Some(key));
        // Another key whose ask the window being made holds: waits for it.
        assert_eq!(claim((key.0 + 4096, 4096), key.0 + 4096, key.0 + 8192).err(), Some(key));
        // Another key, an ask the window does not hold: made beside.
        assert!(claim((key.0 + key.1, key.1), key.0 + key.1, key.0 + key.1 + 16).is_ok());
        assert!(claim((key.0 + 4096, key.1), key.0 + 4096, key.0 + key.1 + 1).is_ok());
        let waiter = std::thread::spawn(move || {
            wait_for(key);
            claim(key, key.0, key.0 + 16).is_ok()
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!waiter.is_finished());
        drop(first);
        assert!(waiter.join().unwrap());
        assert!(claim(key, key.0, key.0 + 16).is_ok());
    }

    #[test]
    fn holds_fall_in_their_buckets() {
        let c0: Vec<u64> = HOLDS[Site::InPlace as usize].iter().map(|n| n.swap(0, Relaxed)).collect();
        drop(c0);
        hold(Site::InPlace, 5_000);
        hold(Site::InPlace, 2_000_000);
        hold(Site::InPlace, 20_000_000);
        let c: Vec<u64> = HOLDS[Site::InPlace as usize].iter().map(|n| n.swap(0, Relaxed)).collect();
        assert_eq!(c[0], 3);
        assert_eq!(c[2], 20_000_000);
        assert_eq!(&c[3..], &[1, 0, 0, 1, 1]);
        assert!(site_text("x", &c, 1.0).unwrap().contains("longest 20000 us"));
    }
}
